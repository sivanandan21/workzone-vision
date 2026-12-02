"""Live MJPEG stream hub for real CCTV camera streams (with clean empty standby frame)."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple
import cv2
import numpy as np


def _render_empty_standby_frame(camera_id: str) -> np.ndarray:
    """Render clean empty dark standby frame when no real CCTV feed is connected."""
    w, h = 640, 400
    frame = np.full((h, w, 3), 24, dtype=np.uint8)
    frame[:, :] = (30, 18, 12)  # Deep dark slate BGR (#0c121e)

    # Subtle centered camera reticle
    cx, cy = w // 2, h // 2 - 12
    cv2.rectangle(frame, (cx - 28, cy - 18), (cx + 16, cy + 18), (72, 85, 110), 2, cv2.LINE_AA)
    pts = np.array([[cx + 18, cy - 8], [cx + 34, cy - 16], [cx + 34, cy + 16], [cx + 18, cy + 8]], dtype=np.int32)
    cv2.polylines(frame, [pts], isClosed=True, color=(72, 85, 110), thickness=2, lineType=cv2.LINE_AA)

    title = "Camera 1 — No Signal" if camera_id == "cam_1" else "Camera 2 — No Signal"
    subtitle = "Waiting for real CCTV RTSP / edge stream"

    (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 1)
    cv2.putText(
        frame,
        title,
        ((w - tw) // 2, cy + 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (165, 178, 200),
        1,
        cv2.LINE_AA,
    )
    (sw, _), _ = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
    cv2.putText(
        frame,
        subtitle,
        ((w - sw) // 2, cy + 74),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (105, 118, 140),
        1,
        cv2.LINE_AA,
    )
    return frame


class LiveStreamHub:
    """Thread-safe MJPEG frame buffer per camera with clean empty standby frames."""

    def __init__(self, stale_after_seconds: float = 5.0) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stale_after_seconds = stale_after_seconds
        self._frames: Dict[str, Tuple[bytes, float, int]] = {}
        self._standby_cache: Dict[str, bytes] = {}
        self._fmp4_init: Dict[str, bytes] = {}
        self._fmp4_gop: Dict[str, List[bytes]] = {}
        self._fmp4_stats: Dict[str, Tuple[float, int]] = {}
        self._fmp4_listeners: Dict[str, Set[Tuple[asyncio.AbstractEventLoop, asyncio.Queue]]] = {}

    def push_jpeg(self, camera_id: str, jpeg_bytes: bytes) -> None:
        with self._cond:
            prev_seq = self._frames[camera_id][2] if camera_id in self._frames else 0
            self._frames[camera_id] = (jpeg_bytes, time.time(), prev_seq + 1)
            self._cond.notify_all()

    @staticmethod
    def _enqueue_ws_packet(queue: asyncio.Queue, packet: bytes) -> None:
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            queue.put_nowait(packet)
        except asyncio.QueueFull:
            pass

    def _broadcast_fmp4(self, camera_id: str, packet: bytes) -> None:
        listeners = self._fmp4_listeners.get(camera_id)
        if not listeners:
            return
        for loop, queue in list(listeners):
            try:
                loop.call_soon_threadsafe(self._enqueue_ws_packet, queue, packet)
            except RuntimeError:
                pass

    def push_fmp4_init(self, camera_id: str, init_bytes: bytes) -> None:
        if not init_bytes:
            return
        packet = b"\x01" + init_bytes
        with self._cond:
            self._fmp4_init[camera_id] = init_bytes
            self._fmp4_gop[camera_id] = []
            self._broadcast_fmp4(camera_id, packet)

    def push_fmp4_fragment(self, camera_id: str, frag_bytes: bytes, is_keyframe: bool) -> None:
        if not frag_bytes:
            return
        packet = (b"\x02" if is_keyframe else b"\x03") + frag_bytes
        now = time.time()
        with self._cond:
            prev_seq = self._fmp4_stats[camera_id][1] if camera_id in self._fmp4_stats else 0
            self._fmp4_stats[camera_id] = (now, prev_seq + 1)
            if is_keyframe or camera_id not in self._fmp4_gop:
                self._fmp4_gop[camera_id] = [packet]
            else:
                gop = self._fmp4_gop[camera_id]
                if len(gop) < 90:
                    gop.append(packet)
            self._broadcast_fmp4(camera_id, packet)

    def subscribe_fmp4(
        self,
        camera_id: str,
        loop: asyncio.AbstractEventLoop,
    ) -> Tuple[Optional[bytes], List[bytes], asyncio.Queue]:
        queue: asyncio.Queue = asyncio.Queue(maxsize=90)
        with self._cond:
            init_bytes = self._fmp4_init.get(camera_id)
            gop_packets = list(self._fmp4_gop.get(camera_id, []))
            self._fmp4_listeners.setdefault(camera_id, set()).add((loop, queue))
        return init_bytes, gop_packets, queue

    def unsubscribe_fmp4(
        self,
        camera_id: str,
        loop: asyncio.AbstractEventLoop,
        queue: asyncio.Queue,
    ) -> None:
        with self._cond:
            listeners = self._fmp4_listeners.get(camera_id)
            if listeners:
                listeners.discard((loop, queue))

    def get_status(self) -> Dict[str, Dict[str, Any]]:
        now = time.time()
        status: Dict[str, Dict[str, Any]] = {}
        with self._cond:
            for cid in ("cam_1", "cam_2"):
                entry = self._frames.get(cid)
                fmp4_stat = self._fmp4_stats.get(cid)
                jpeg_age = max(0.0, now - entry[1]) if entry is not None else None
                fmp4_age = max(0.0, now - fmp4_stat[0]) if fmp4_stat is not None else None
                ages = [a for a in (jpeg_age, fmp4_age) if a is not None]
                if not ages:
                    status[cid] = {
                        "live": False,
                        "frames_received": 0,
                        "last_frame_age_sec": None,
                        "fmp4_ready": False,
                    }
                else:
                    min_age = min(ages)
                    total_frames = max(
                        entry[2] if entry is not None else 0,
                        fmp4_stat[1] if fmp4_stat is not None else 0,
                    )
                    fmp4_ready = bool(
                        self._fmp4_init.get(cid)
                        and fmp4_age is not None
                        and fmp4_age < self._stale_after_seconds
                    )
                    status[cid] = {
                        "live": min_age < self._stale_after_seconds,
                        "frames_received": total_frames,
                        "last_frame_age_sec": round(min_age, 2),
                        "fmp4_ready": fmp4_ready,
                    }
        return status

    def get_latest_jpeg(self, camera_id: str) -> bytes:
        now = time.time()
        with self._lock:
            entry = self._frames.get(camera_id)
            if entry is not None and (now - entry[1]) < self._stale_after_seconds:
                return entry[0]
            cached = self._standby_cache.get(camera_id)
            if cached is not None:
                return cached

        bgr = _render_empty_standby_frame(camera_id)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        jpg = buf.tobytes() if ok else b""
        with self._lock:
            self._standby_cache[camera_id] = jpg
        return jpg

    def mjpeg_generator(self, camera_id: str, fps: float = 15.0) -> Iterator[bytes]:
        min_interval = 1.0 / max(fps, 1.0)
        last_sent_seq = -1
        last_sent_at = 0.0
        while True:
            with self._cond:
                entry = self._frames.get(camera_id)
                cur_seq = entry[2] if entry is not None else 0
                is_fresh = entry is not None and (time.time() - entry[1]) < self._stale_after_seconds
                if cur_seq == last_sent_seq and is_fresh:
                    self._cond.wait(timeout=0.5)
                    entry = self._frames.get(camera_id)
                    cur_seq = entry[2] if entry is not None else 0
                    is_fresh = entry is not None and (time.time() - entry[1]) < self._stale_after_seconds

            now = time.time()
            elapsed = now - last_sent_at
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)

            jpg = self.get_latest_jpeg(camera_id)
            last_sent_seq = cur_seq
            last_sent_at = time.time()
            if jpg:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpg)).encode("ascii") + b"\r\n\r\n"
                    + jpg
                    + b"\r\n"
                )
            if not is_fresh:
                time.sleep(0.8)
