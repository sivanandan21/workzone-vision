"""Low-latency fragmented-MP4 H.264 stream encoder and resolution scaling helpers."""

from __future__ import annotations

from collections import deque
from fractions import Fraction
import http.client
import logging
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import cv2
import numpy as np

logger = logging.getLogger("workzone.stream_encoder")


def compute_display_resolution(frame_w: int, frame_h: int, target_height: Optional[int] = None) -> Tuple[int, int]:
    """Return high-clarity even-aligned display resolution for live CCTV streams.

    Converts anamorphic 960x1080 (1080N DVR) streams to crisp 4:3 proportions
    (1440x1080 at native height, 1920x1440 at QHD+, 2880x2160 at 4K).
    """
    base_w = 1440 if (frame_w == 960 and frame_h == 1080) else max(2, int(frame_w))
    base_h = max(2, int(frame_h))
    if target_height is not None and target_height > base_h:
        scale = float(target_height) / float(base_h)
        dst_w = max(2, int(round(base_w * scale)) & ~1)
        dst_h = max(2, int(target_height) & ~1)
        return dst_w, dst_h
    return max(2, base_w & ~1), max(2, base_h & ~1)


def scale_boxes_for_display(
    boxes_labels: Sequence[Tuple[Tuple[float, ...], str]],
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> List[Tuple[Tuple[float, ...], str]]:
    """Scale detection boxes cleanly from capture coordinates to output display coordinates."""
    if (dst_w == src_w and dst_h == src_h) or src_w <= 0 or src_h <= 0:
        return list(boxes_labels)
    sx = float(dst_w) / float(src_w)
    sy = float(dst_h) / float(src_h)
    return [
        ((b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy), lbl)
        for b, lbl in boxes_labels
    ]


class _ByteChunkSink:
    """In-memory writable target capturing raw muxed MP4 boxes immediately."""

    def __init__(self) -> None:
        self.writes: List[bytes] = []

    def write(self, data: bytes) -> int:
        chunk = bytes(data)
        if chunk:
            self.writes.append(chunk)
        return len(chunk)


def _split_mp4_boxes(raw: bytes) -> Tuple[List[Tuple[bytes, bytes]], bytes]:
    pos = 0
    boxes: List[Tuple[bytes, bytes]] = []
    total = len(raw)
    while pos + 8 <= total:
        size = int.from_bytes(raw[pos : pos + 4], "big")
        tag = raw[pos + 4 : pos + 8]
        if size < 8 or pos + size > total:
            break
        boxes.append((tag, raw[pos : pos + size]))
        pos += size
    return boxes, raw[pos:]


class Fmp4H264Encoder:
    """Zero-lookahead H.264 fragmented-MP4 encoder emitting init + per-frame fragments."""

    def __init__(
        self,
        width: int,
        height: int,
        fps: int = 15,
        bitrate_kbps: int = 1500,
        gop_frames: int = 18,
    ) -> None:
        import av  # PyAV bundled FFmpeg + libx264

        self._av = av
        self.width = max(2, int(width) & ~1)
        self.height = max(2, int(height) & ~1)
        self.fps = max(1, int(fps))
        self.bitrate_kbps = max(200, int(bitrate_kbps))
        self.gop_frames = max(1, int(gop_frames))

        self._sink, self._container, self._stream, self.codec_name = self._create_encoder()
        self._start_wall: Optional[float] = None
        self._last_pts: int = -1
        self._raw_buf = bytearray()
        self._pending_keyframes: Deque[bool] = deque()
        self.init_segment: Optional[bytes] = None

    def _create_encoder(self) -> Tuple[_ByteChunkSink, Any, Any, str]:
        candidates = (
            (
                "h264_nvenc",
                {
                    "preset": "p2",
                    "tune": "ull",
                    "zerolatency": "1",
                    "profile": "high",
                    "rc": "vbr",
                    "cq": "22",
                    "spatial_aq": "1",
                    "aq-strength": "8",
                    "maxrate": f"{self.bitrate_kbps}k",
                    "bufsize": f"{self.bitrate_kbps}k",
                    "g": str(self.gop_frames),
                    "bf": "0",
                    "delay": "0",
                },
            ),
            (
                "libx264",
                {
                    "preset": "superfast",
                    "tune": "zerolatency",
                    "profile": "baseline",
                    "g": str(self.gop_frames),
                    "keyint_min": str(self.gop_frames),
                    "sc_threshold": "0",
                    "maxrate": f"{self.bitrate_kbps}k",
                    "bufsize": f"{self.bitrate_kbps * 2}k",
                },
            ),
        )
        last_exc: Optional[Exception] = None
        for codec_name, opts in candidates:
            sink = _ByteChunkSink()
            mux = None
            try:
                mux = self._av.open(
                    sink,
                    mode="w",
                    format="mp4",
                    options={
                        "movflags": "frag_keyframe+frag_every_frame+empty_moov+default_base_moof",
                        "flush_packets": "1",
                    },
                )
                stream = mux.add_stream(codec_name, rate=self.fps, options=opts)
                stream.bit_rate = self.bitrate_kbps * 1000
                stream.width = self.width
                stream.height = self.height
                stream.pix_fmt = "yuv420p"
                stream.time_base = Fraction(1, 90000)
                # Eagerly open codec context to confirm NVENC hardware availability before first frame
                stream.codec_context.open()
                logger.info(
                    "Fmp4H264Encoder ready: %s %dx%d @ %dfps (%dkbps)",
                    codec_name,
                    self.width,
                    self.height,
                    self.fps,
                    self.bitrate_kbps,
                )
                return sink, mux, stream, codec_name
            except Exception as exc:
                last_exc = exc
                if mux is not None:
                    try:
                        mux.close()
                    except Exception:
                        pass
        raise RuntimeError(f"Unable to initialize H.264 fMP4 encoder: {last_exc}")

    def encode_frame(self, frame_bgr: np.ndarray, timestamp: Optional[float] = None) -> Tuple[Optional[bytes], List[Tuple[bool, bytes]]]:
        """Encode one BGR frame and return (new_init_segment, [(is_keyframe, moof+mdat), ...])."""
        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            frame_bgr = cv2.resize(frame_bgr, (self.width, self.height), interpolation=cv2.INTER_LINEAR)

        now = time.monotonic() if timestamp is None else float(timestamp)
        if self._start_wall is None:
            self._start_wall = now
            pts = 0
        else:
            pts = max(self._last_pts + 1, int(round((now - self._start_wall) * 90000.0)))
        self._last_pts = pts

        if (frame_bgr.shape[1] & 1) == 0 and (frame_bgr.shape[0] & 1) == 0:
            yuv_i420 = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YUV_I420)
            video_frame = self._av.VideoFrame.from_ndarray(yuv_i420, format="yuv420p")
        else:
            video_frame = self._av.VideoFrame.from_ndarray(frame_bgr, format="bgr24")
        video_frame.pts = pts
        video_frame.time_base = Fraction(1, 90000)

        write_idx_before = len(self._sink.writes)
        for pkt in self._stream.encode(video_frame):
            self._pending_keyframes.append(bool(pkt.is_keyframe))
            self._container.mux(pkt)

        for w in self._sink.writes[write_idx_before:]:
            self._raw_buf.extend(w)
        del self._sink.writes[write_idx_before:]

        boxes, remainder = _split_mp4_boxes(bytes(self._raw_buf))
        new_init: Optional[bytes] = None
        fragments: List[Tuple[bool, bytes]] = []

        idx = 0
        consumed = True
        while idx < len(boxes):
            tag, chunk = boxes[idx]
            if tag == b"ftyp" and idx + 1 < len(boxes) and boxes[idx + 1][0] == b"moov":
                init_bytes = chunk + boxes[idx + 1][1]
                self.init_segment = init_bytes
                new_init = init_bytes
                idx += 2
            elif tag == b"moof" and idx + 1 < len(boxes) and boxes[idx + 1][0] == b"mdat":
                frag_bytes = chunk + boxes[idx + 1][1]
                is_kf = self._pending_keyframes.popleft() if self._pending_keyframes else False
                fragments.append((is_kf, frag_bytes))
                idx += 2
            else:
                leftover = b"".join(b for _, b in boxes[idx:]) + remainder
                self._raw_buf = bytearray(leftover)
                consumed = False
                break

        if consumed:
            self._raw_buf = bytearray(remainder)

        return new_init, fragments

    def close(self) -> None:
        try:
            for pkt in self._stream.encode(None):
                self._container.mux(pkt)
            self._container.close()
        except Exception:
            pass


def _ws_connect_fn() -> Any:
    try:
        from websockets.sync.client import connect
        return connect
    except ImportError:
        return None


class AsyncLiveStreamPusher:
    """Non-blocking uploader preferring ordered H.264 fMP4 over WebSocket with HTTP JPEG fallback."""

    def __init__(self, api_endpoint: str, api_key: str) -> None:
        parsed = urlparse(api_endpoint.rstrip("/"))
        self._scheme = parsed.scheme.lower()
        self._host = parsed.hostname or "localhost"
        self._port = parsed.port or (443 if self._scheme == "https" else 80)
        self._base_path = parsed.path.rstrip("/")
        self._api_key = api_key

        self._lock = threading.Lock()
        self._stopped = False

        # Fallback per-camera HTTP latest-frame JPEG queue & persistent Keep-Alive connections
        self._conns: Dict[str, Optional[http.client.HTTPConnection]] = {}
        self._pending_jpeg: Dict[str, bytes] = {}
        self._http_events: Dict[str, threading.Event] = {}
        self._http_threads: Dict[str, threading.Thread] = {}

        # Primary ordered WebSocket fMP4 state per camera
        self._ws_connect = _ws_connect_fn()
        self._ws_queues: Dict[str, Deque[bytes]] = {}
        self._ws_init_cache: Dict[str, bytes] = {}
        self._ws_gop_cache: Dict[str, List[bytes]] = {}
        self._ws_threads: Dict[str, threading.Thread] = {}
        self._ws_events: Dict[str, threading.Event] = {}
        self._ws_disabled_until: Dict[str, float] = {}
        self._ws_connected: Dict[str, bool] = {}
        self._encoder_reset_needed: Dict[str, bool] = {}
        self._ws_drop_until_keyframe: Dict[str, bool] = {}

    def ws_streaming_active(self, cam_id: str) -> bool:
        """Return True when PyAV + websockets H.264 WS upload should be used for this camera."""
        if self._ws_connect is None:
            return False
        with self._lock:
            return time.monotonic() >= self._ws_disabled_until.get(cam_id, 0.0)

    def consume_encoder_reset(self, cam_id: str) -> bool:
        with self._lock:
            needed = self._encoder_reset_needed.get(cam_id, False)
            self._encoder_reset_needed[cam_id] = False
            return needed

    def _ensure_ws_worker(self, cam_id: str) -> None:
        if self._ws_connect is None or cam_id in self._ws_threads:
            return
        evt = threading.Event()
        self._ws_queues[cam_id] = deque()
        self._ws_events[cam_id] = evt
        t = threading.Thread(target=self._run_ws_camera, args=(cam_id,), name=f"ws-video-{cam_id}", daemon=True)
        self._ws_threads[cam_id] = t
        t.start()

    def _ensure_http_worker(self, cam_id: str) -> None:
        if cam_id in self._http_threads:
            return
        evt = threading.Event()
        self._http_events[cam_id] = evt
        t = threading.Thread(target=self._run_http_camera, args=(cam_id,), name=f"http-video-{cam_id}", daemon=True)
        self._http_threads[cam_id] = t
        t.start()

    def submit(self, cam_id: str, jpeg_bytes: bytes) -> None:
        """Queue latest JPEG either over HTTP fallback or inline via WebSocket snapshot packet."""
        if self.ws_streaming_active(cam_id):
            with self._lock:
                self._ensure_ws_worker(cam_id)
                if self._ws_connected.get(cam_id, False):
                    q = self._ws_queues[cam_id]
                    if len(q) <= 3:
                        q.append(b"\x04" + jpeg_bytes)
                        self._ws_events[cam_id].set()
                    return
        with self._lock:
            self._ensure_http_worker(cam_id)
            self._pending_jpeg[cam_id] = jpeg_bytes
            self._http_events[cam_id].set()

    def submit_fmp4(
        self,
        cam_id: str,
        init_bytes: Optional[bytes],
        fragments: Sequence[Tuple[bool, bytes]],
    ) -> None:
        """Queue ordered fMP4 init + fragments for WebSocket broadcast."""
        if self._ws_connect is None:
            return
        with self._lock:
            self._ensure_ws_worker(cam_id)
            q = self._ws_queues[cam_id]
            if init_bytes:
                pkt_init = b"\x01" + init_bytes
                self._ws_init_cache[cam_id] = pkt_init
                self._ws_gop_cache[cam_id] = []
                self._ws_drop_until_keyframe[cam_id] = False
                q.append(pkt_init)
            for is_kf, frag_bytes in fragments:
                pkt = (b"\x02" if is_kf else b"\x03") + frag_bytes
                if is_kf:
                    self._ws_gop_cache[cam_id] = [pkt]
                    self._ws_drop_until_keyframe[cam_id] = False
                else:
                    if self._ws_drop_until_keyframe.get(cam_id, False):
                        continue
                    if cam_id in self._ws_gop_cache and len(self._ws_gop_cache[cam_id]) < 30:
                        self._ws_gop_cache[cam_id].append(pkt)
                q.append(pkt)

            # Bound lag under Wi-Fi / WAN stalls by skipping deltas until next natural keyframe without MediaSource reset
            if len(q) > 16:
                q.clear()
                self._ws_drop_until_keyframe[cam_id] = True
            self._ws_events[cam_id].set()

    def stop(self) -> None:
        self._stopped = True
        with self._lock:
            evts = list(self._ws_events.values()) + list(self._http_events.values())
        for e in evts:
            e.set()

    def _run_ws_camera(self, cam_id: str) -> None:
        ws_scheme = "wss" if self._scheme == "https" else "ws"
        port_part = ""
        if (self._scheme == "https" and self._port != 443) or (self._scheme == "http" and self._port != 80):
            port_part = f":{self._port}"
        ws_url = f"{ws_scheme}://{self._host}{port_part}{self._base_path}/ingest/ws/{cam_id}"
        headers = {"X-Edge-Api-Key": self._api_key} if self._api_key else {}

        while not self._stopped:
            with self._lock:
                disabled_until = self._ws_disabled_until.get(cam_id, 0.0)
            if time.monotonic() < disabled_until:
                self._ws_events[cam_id].wait(timeout=1.0)
                self._ws_events[cam_id].clear()
                continue

            try:
                with self._ws_connect(ws_url, additional_headers=headers, open_timeout=4.0, close_timeout=2.0) as ws:
                    with self._lock:
                        self._ws_connected[cam_id] = True
                        init_pkt = self._ws_init_cache.get(cam_id)
                        gop_pkts = list(self._ws_gop_cache.get(cam_id, []))
                        q = self._ws_queues[cam_id]
                        q.clear()
                    if init_pkt:
                        ws.send(init_pkt)
                        for gp in gop_pkts:
                            ws.send(gp)
                    logger.info("[%s] Connected H.264 fMP4 WebSocket stream -> %s", cam_id, ws_url)
                    while not self._stopped:
                        pkt: Optional[bytes] = None
                        with self._lock:
                            if q:
                                pkt = q.popleft()
                        if pkt is not None:
                            ws.send(pkt)
                        else:
                            self._ws_events[cam_id].wait(timeout=0.5)
                            self._ws_events[cam_id].clear()
            except Exception as exc:
                msg = str(exc).lower()
                with self._lock:
                    self._ws_connected[cam_id] = False
                # If backend has not enabled /ingest/ws/ yet (404/403/rejected), fall back to HTTP JPEG and probe every 20s
                if "404" in msg or "status" in msg or "rejected" in msg:
                    logger.debug("[%s] WebSocket video endpoint unavailable (%s); falling back to HTTP JPEG", cam_id, exc)
                    with self._lock:
                        self._ws_disabled_until[cam_id] = time.monotonic() + 20.0
                else:
                    logger.debug("[%s] WebSocket stream reconnect (%s)", cam_id, exc)
                    time.sleep(1.0)

    def _get_conn(self, cam_id: str) -> http.client.HTTPConnection:
        conn = self._conns.get(cam_id)
        if conn is None:
            if self._scheme == "https":
                conn = http.client.HTTPSConnection(self._host, self._port, timeout=3.0)
            else:
                conn = http.client.HTTPConnection(self._host, self._port, timeout=3.0)
            self._conns[cam_id] = conn
        return conn

    def _reset_conn(self, cam_id: str) -> None:
        conn = self._conns.pop(cam_id, None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def _post_one(self, cam_id: str, jpeg_bytes: bytes) -> None:
        path = f"{self._base_path}/ingest/frame/{cam_id}"
        headers = {
            "Content-Type": "image/jpeg",
            "X-Edge-Api-Key": self._api_key,
            "Connection": "keep-alive",
            "ngrok-skip-browser-warning": "true",
        }
        for attempt in range(2):
            try:
                conn = self._get_conn(cam_id)
                conn.request("POST", path, body=jpeg_bytes, headers=headers)
                resp = conn.getresponse()
                resp.read()
                return
            except Exception as exc:
                self._reset_conn(cam_id)
                if attempt == 1:
                    logger.debug("[%s] Preview frame push error: %s", cam_id, exc)

    def _run_http_camera(self, cam_id: str) -> None:
        evt = self._http_events[cam_id]
        while not self._stopped:
            evt.wait(timeout=0.5)
            evt.clear()
            while not self._stopped:
                jpeg_bytes: Optional[bytes] = None
                with self._lock:
                    jpeg_bytes = self._pending_jpeg.pop(cam_id, None)
                if jpeg_bytes is None:
                    break
                self._post_one(cam_id, jpeg_bytes)
        self._reset_conn(cam_id)
