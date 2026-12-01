"""Main edge orchestrator wiring Cam 1 & Cam 2 streams, VEXDET ONNX, ByteTrack, LineZones, and ReID."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import http.client
import logging
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse
import uuid
import cv2
import numpy as np

from edge.src.capture import FramePacket, LatestFrameStream, SequentialVideoReader, _normalize_rtsp_source
from edge.src.config import SystemConfig
from edge.src.detector import DetectionBatch, OpenCVHogPersonDetector, PersonDetectorBackend, VexdetOnnxDetector, YoloPersonDetector
from edge.src.vision_utils import compute_iou_matrix
from edge.src.publisher import CloudEventPublisher
from edge.src.reid import CrossingReIDMatcher
from edge.src.tracker import IndependentCameraTracker
from edge.src.tripwire import BidirectionalLineZone, CrossingEvent

logger = logging.getLogger("workzone.edge")


class _AsyncFramePreviewPusher:
    """Non-blocking latest-frame HTTPS/HTTP Keep-Alive uploader for live dashboard previews."""

    def __init__(self, api_endpoint: str, api_key: str) -> None:
        parsed = urlparse(api_endpoint.rstrip("/"))
        self._scheme = parsed.scheme.lower()
        self._host = parsed.hostname or "localhost"
        self._port = parsed.port or (443 if self._scheme == "https" else 80)
        self._base_path = parsed.path.rstrip("/")
        self._api_key = api_key
        self._conn: Optional[http.client.HTTPConnection] = None
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._pending: Dict[str, bytes] = {}
        self._stopped = False
        self._thread = threading.Thread(target=self._run, name="preview-pusher", daemon=True)
        self._thread.start()

    def submit(self, cam_id: str, jpeg_bytes: bytes) -> None:
        with self._lock:
            self._pending[cam_id] = jpeg_bytes
        self._event.set()

    def stop(self) -> None:
        self._stopped = True
        self._event.set()

    def _get_conn(self) -> http.client.HTTPConnection:
        if self._conn is None:
            if self._scheme == "https":
                self._conn = http.client.HTTPSConnection(self._host, self._port, timeout=3.0)
            else:
                self._conn = http.client.HTTPConnection(self._host, self._port, timeout=3.0)
        return self._conn

    def _reset_conn(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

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
                conn = self._get_conn()
                conn.request("POST", path, body=jpeg_bytes, headers=headers)
                resp = conn.getresponse()
                resp.read()  # Drain body so keep-alive socket stays reusable
                return
            except Exception as exc:
                self._reset_conn()
                if attempt == 1:
                    logger.debug("[%s] Preview frame push error: %s", cam_id, exc)

    def _run(self) -> None:
        while not self._stopped:
            self._event.wait(timeout=0.5)
            self._event.clear()
            while not self._stopped:
                batch: List[Tuple[str, bytes]] = []
                with self._lock:
                    if self._pending:
                        batch = list(self._pending.items())
                        self._pending.clear()
                if not batch:
                    break
                for cam_id, jpeg_bytes in batch:
                    self._post_one(cam_id, jpeg_bytes)
        self._reset_conn()


class EdgePipelineProcessor:
    """Processes synchronized or live frames from cam_1 and cam_2 and emits crossing payloads."""

    def __init__(
        self,
        config: SystemConfig,
        detector: PersonDetectorBackend,
        publisher: CloudEventPublisher,
        reid_matcher: Optional[CrossingReIDMatcher] = None,
    ) -> None:
        self.config = config
        self.detector = detector
        self.publisher = publisher
        self.reid = reid_matcher or CrossingReIDMatcher(
            config=config.reid,
            custom_class_map=config.vexdet.custom_class_map,
        )

        self.trackers: Dict[str, IndependentCameraTracker] = {
            "cam_1": IndependentCameraTracker("cam_1"),
            "cam_2": IndependentCameraTracker("cam_2"),
        }
        self.tripwires: Dict[str, BidirectionalLineZone] = {
            cam_id: BidirectionalLineZone(cam_id, cam_cfg.tripwire)
            for cam_id, cam_cfg in config.cameras.items()
        }
        self.snapshots_dir = Path(config.cloud.snapshots_dir)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.emitted_events: List[Dict[str, Any]] = []
        self._last_preview_push: Dict[str, float] = {}
        self._held_boxes: Dict[str, List[Tuple[np.ndarray, str, float]]] = {}
        self._overlay_lock = threading.Lock()
        self._latest_boxes_labels: Dict[str, List[Tuple[Tuple[float, ...], str]]] = {}
        self._preview_pusher: Optional[_AsyncFramePreviewPusher] = None
        if config.cloud.transport.lower() == "https" and config.cloud.api_endpoint:
            self._preview_pusher = _AsyncFramePreviewPusher(
                config.cloud.api_endpoint,
                config.cloud.api_key,
            )

    def _compute_overlay_boxes(
        self,
        cam_id: str,
        tracked: list,
        batch: DetectionBatch,
    ) -> List[Tuple[Tuple[float, ...], str]]:
        """Build per-frame green bounding boxes with 1.5s per-person spatial holdover."""
        fresh_boxes: List[Tuple[np.ndarray, str]] = []
        tracked_arr_list = []
        for obj in tracked:
            key = (cam_id, obj.track_id)
            pid_tuple = self.reid._track_to_person.get(key)
            label = f"S-{pid_tuple[0]}" if pid_tuple else f"Person {obj.track_id}"
            arr = np.asarray(obj.box_xyxy, dtype=np.float32)
            fresh_boxes.append((arr, label))
            tracked_arr_list.append(arr)

        if len(batch) > 0:
            if tracked_arr_list:
                ious = compute_iou_matrix(batch.boxes_xyxy, np.asarray(tracked_arr_list, dtype=np.float32))
                max_ious = ious.max(axis=1)
            else:
                max_ious = np.zeros((len(batch),), dtype=np.float32)
            for idx in range(len(batch)):
                if float(max_ious[idx]) < 0.30:
                    conf = float(batch.scores[idx])
                    fresh_boxes.append((np.asarray(batch.boxes_xyxy[idx], dtype=np.float32), f"Person {conf:.0%}"))

        now_hold = time.time()
        next_held: List[Tuple[np.ndarray, str, float]] = [
            (arr, lbl, now_hold) for arr, lbl in fresh_boxes
        ]
        prev_held = [
            (hb, hlbl, hts)
            for hb, hlbl, hts in self._held_boxes.get(cam_id, [])
            if (now_hold - hts) <= 1.5
        ]
        if prev_held:
            if fresh_boxes:
                prev_mat = np.asarray([hb for hb, _, _ in prev_held], dtype=np.float32)
                fresh_mat = np.asarray([fb for fb, _ in fresh_boxes], dtype=np.float32)
                max_overlap = compute_iou_matrix(prev_mat, fresh_mat).max(axis=1)
            else:
                max_overlap = np.zeros((len(prev_held),), dtype=np.float32)
            for i, (hb, hlbl, hts) in enumerate(prev_held):
                if float(max_overlap[i]) < 0.25:
                    next_held.append((hb, hlbl, hts))

        self._held_boxes[cam_id] = next_held
        return [(tuple(arr.tolist()), lbl) for arr, lbl, _ in next_held]

    def _run_inference_step(
        self,
        packet: FramePacket,
        iso_timestamp_override: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Tuple[Tuple[float, ...], str]]]:
        """Run detection, ByteTrack, tripwire crossings, and update overlay cache."""
        cam_id = packet.camera_id
        frame_bgr = packet.frame_bgr
        h, w = frame_bgr.shape[:2]

        batch = self.detector.detect(frame_bgr)
        tracked = self.trackers[cam_id].update(frame_bgr, batch)
        crossings = self.tripwires[cam_id].update(tracked, w, h, packet.timestamp_epoch)

        emitted: List[Dict[str, Any]] = []
        for crossing in crossings:
            payload = self._handle_crossing(crossing, iso_timestamp_override)
            if payload is not None:
                emitted.append(payload)
                self.emitted_events.append(payload)

        if not crossings and self.publisher.queue.pending_count() > 0:
            self.publisher.flush_pending()

        boxes_labels = self._compute_overlay_boxes(cam_id, tracked, batch)
        with self._overlay_lock:
            self._latest_boxes_labels[cam_id] = boxes_labels
        return emitted, boxes_labels

    def process_frame(self, packet: FramePacket, iso_timestamp_override: Optional[str] = None) -> List[Dict[str, Any]]:
        """Process one camera frame packet synchronously; returns any emitted crossing payloads."""
        emitted, boxes_labels = self._run_inference_step(packet, iso_timestamp_override)
        h, w = packet.frame_bgr.shape[:2]
        self._push_preview_frame(packet.camera_id, packet.frame_bgr, boxes_labels, w, h)
        return emitted

    def _push_preview_frame(
        self,
        cam_id: str,
        frame_bgr: np.ndarray,
        boxes_labels: List[Tuple[Tuple[float, ...], str]],
        frame_w: int,
        frame_h: int,
    ) -> None:
        """Best-effort push of annotated live frame to EC2 backend MJPEG hub."""
        if self._preview_pusher is None:
            return
        now = time.time()
        if (now - self._last_preview_push.get(cam_id, 0.0)) < 0.06:
            return
        self._last_preview_push[cam_id] = now
        try:
            from edge.src.vision_utils import annotate_monitor_frame

            annotated = annotate_monitor_frame(
                frame_bgr,
                boxes_with_labels=boxes_labels,
                tripwire_segment=None,
                tripwire_label="",
            )
            if frame_w > 640:
                scale = 640.0 / float(frame_w)
                annotated = cv2.resize(
                    annotated,
                    (640, max(1, int(round(frame_h * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
            ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 68])
            if ok:
                self._preview_pusher.submit(cam_id, buf.tobytes())
        except Exception as exc:
            logger.debug("[%s] Preview frame encode error: %s", cam_id, exc)

    def _handle_crossing(
        self,
        crossing: CrossingEvent,
        iso_timestamp_override: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Run ReID ONLY on crossing events, save sharp crop, and publish via SQLite outbox."""
        match = self.reid.match_crossing(
            camera_id=crossing.camera_id,
            tracked_object=crossing.tracked_object,
            direction=crossing.direction,
            timestamp_epoch=crossing.timestamp_epoch,
        )
        if not match.matched or match.person_id is None:
            return None

        event_id = str(uuid.uuid4())
        cam_prefix = crossing.camera_id.replace("_", "").upper()
        direction_code = f"{cam_prefix}_{crossing.direction}"
        ts_iso = iso_timestamp_override or datetime.fromtimestamp(
            crossing.timestamp_epoch, tz=timezone.utc
        ).isoformat().replace("+00:00", "Z")

        snapshot_local_path: Optional[str] = None
        snapshot_s3_key: Optional[str] = None
        crop = crossing.tracked_object.sharpest_crop_bgr
        if crop is not None and crop.size > 0:
            fname = f"{match.person_id}_{crossing.camera_id}_{event_id[:8]}.jpg"
            local_file = self.snapshots_dir / fname
            cv2.imwrite(str(local_file), crop)
            snapshot_local_path = str(local_file)
            snapshot_s3_key = f"snapshots/{fname}"

        payload = {
            "event_id": event_id,
            "person_id": match.person_id,
            "display_name": match.display_name,
            "camera_id": crossing.camera_id,
            "direction": direction_code,
            "timestamp": ts_iso,
            "confidence": round(float(match.confidence), 4),
            "local_track_id": crossing.track_id,
            "snapshot_s3_key": snapshot_s3_key,
            "blur_score": round(float(crossing.tracked_object.sharpest_blur_score), 2),
            "reid_method": match.method,
        }
        self.publisher.publish_crossing(payload, snapshot_local_path=snapshot_local_path)
        return payload

    def run_dual_video_files(
        self,
        cam1_video_path: str,
        cam2_video_path: str,
        base_epoch: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Process two local MP4 video files sequentially (interleaved by timestamp)."""
        r1 = SequentialVideoReader("cam_1", cam1_video_path)
        r2 = SequentialVideoReader("cam_2", cam2_video_path)
        start_epoch = base_epoch if base_epoch is not None else time.time()

        try:
            p1 = r1.read_next()
            p2 = r2.read_next()
            while p1 is not None or p2 is not None:
                if p2 is None or (p1 is not None and p1.timestamp_epoch <= p2.timestamp_epoch):
                    pkt = p1
                    p1 = r1.read_next()
                else:
                    pkt = p2
                    p2 = r2.read_next()

                real_epoch = start_epoch + pkt.timestamp_epoch
                iso = datetime.fromtimestamp(real_epoch, tz=timezone.utc).isoformat().replace("+00:00", "Z")
                pkt.timestamp_epoch = real_epoch
                self.process_frame(pkt, iso_timestamp_override=iso)
        finally:
            r1.release()
            r2.release()
            self.publisher.flush_pending()

        return list(self.emitted_events)

    def run_live_rtsp(self, stop_after_seconds: Optional[float] = None) -> None:
        """Run decoupled AI detection thread + smooth 15 FPS RTSP live preview loop."""
        cam1_cfg = self.config.cameras["cam_1"]
        cam2_cfg = self.config.cameras["cam_2"]
        streams = [("cam_1", LatestFrameStream("cam_1", cam1_cfg.source).start())]
        if cam2_cfg.source and cam2_cfg.source.strip().lower() != "none":
            streams.append(("cam_2", LatestFrameStream("cam_2", cam2_cfg.source).start()))

        ai_stopped = threading.Event()
        ai_seq_seen = {"cam_1": -1, "cam_2": -1}

        def _ai_loop() -> None:
            while not ai_stopped.is_set():
                did_work = False
                for cid, stream in streams:
                    pkt = stream.read_latest(ai_seq_seen[cid])
                    if pkt is not None:
                        ai_seq_seen[cid] = pkt.frame_seq
                        try:
                            self._run_inference_step(pkt)
                        except Exception:
                            logger.exception("[%s] Inference error (continuing)", cid)
                        did_work = True
                if not did_work:
                    time.sleep(0.01)

        ai_thread = threading.Thread(target=_ai_loop, name="workzone-ai-worker", daemon=True)
        ai_thread.start()

        preview_seq_seen = {"cam_1": -1, "cam_2": -1}
        last_push = {"cam_1": 0.0, "cam_2": 0.0}
        min_interval = {
            "cam_1": 1.0 / max(cam1_cfg.target_fps, 1.0),
            "cam_2": 1.0 / max(cam2_cfg.target_fps, 1.0),
        }
        t_start = time.time()

        try:
            while True:
                if stop_after_seconds is not None and (time.time() - t_start) >= stop_after_seconds:
                    break
                progressed = False
                now = time.time()
                for cid, stream in streams:
                    if (now - last_push[cid]) < min_interval[cid]:
                        continue
                    pkt = stream.read_latest(preview_seq_seen[cid])
                    if pkt is not None:
                        preview_seq_seen[cid] = pkt.frame_seq
                        last_push[cid] = now
                        with self._overlay_lock:
                            boxes = list(self._latest_boxes_labels.get(cid, []))
                        h, w = pkt.frame_bgr.shape[:2]
                        self._push_preview_frame(cid, pkt.frame_bgr, boxes, w, h)
                        progressed = True
                if not progressed:
                    time.sleep(0.01)
        finally:
            ai_stopped.set()
            ai_thread.join(timeout=2.0)
            for _, stream in streams:
                stream.stop()
            if self._preview_pusher is not None:
                self._preview_pusher.stop()
            self.publisher.flush_pending()


def test_camera_connections(cfg: SystemConfig, push_preview: bool = True) -> bool:
    """Quick preflight check verifying RTSP/webcam frame grab & optional backend preview push."""
    all_ok = True
    for cid in ("cam_1", "cam_2"):
        cam_cfg = cfg.cameras[cid]
        if not cam_cfg.source or cam_cfg.source.strip().lower() == "none":
            continue
        src = _normalize_rtsp_source(cam_cfg.source)
        cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG) if isinstance(src, str) else cv2.VideoCapture(src)
        ret, frame = cap.read() if cap.isOpened() else (False, None)
        cap.release()
        if not ret or frame is None:
            logger.error("[%s] FAILED to read frame from '%s'", cid, cam_cfg.source)
            all_ok = False
            continue
        h, w = frame.shape[:2]
        logger.info("[%s] OK: read %dx%d frame from '%s'", cid, w, h, cam_cfg.source)
        if push_preview and cfg.cloud.transport.lower() == "https" and cfg.cloud.api_endpoint:
            import urllib.request
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                url = f"{cfg.cloud.api_endpoint.rstrip('/')}/ingest/frame/{cid}"
                req = urllib.request.Request(
                    url,
                    data=buf.tobytes(),
                    headers={"Content-Type": "image/jpeg", "X-Edge-Api-Key": cfg.cloud.api_key},
                    method="POST",
                )
                urllib.request.urlopen(req, timeout=3.0).close()
                logger.info("[%s] Pushed test frame to %s", cid, url)
    return all_ok


def run_edge_service(
    config_path: Optional[str] = None,
    cam1_source: Optional[str] = None,
    cam2_source: Optional[str] = None,
    api_url: Optional[str] = None,
    api_key: Optional[str] = None,
    onnx_path: Optional[str] = None,
    yolo_weights: Optional[str] = None,
    test_only: bool = False,
    hog_test: bool = False,
    all_people: bool = False,
) -> None:
    from edge.src.config import load_system_config
    from edge.src.offline_queue import OfflineEventQueue

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    cfg = load_system_config(config_path)
    if cam1_source:
        cfg.cameras["cam_1"].source = cam1_source
    if cam2_source:
        cfg.cameras["cam_2"].source = cam2_source
    if api_url:
        cfg.cloud.transport = "https"
        cfg.cloud.api_endpoint = api_url
    if api_key:
        cfg.cloud.api_key = api_key
    if onnx_path:
        cfg.vexdet.onnx_path = onnx_path
    if all_people:
        cfg.reid.strict_target_mode = False
        cfg.reid.allow_unknown_fallback = True

    if test_only:
        ok = test_camera_connections(cfg)
        raise SystemExit(0 if ok else 1)

    logger.info("Cam 1 source: %s | Cam 2 source: %s", cfg.cameras["cam_1"].source, cfg.cameras["cam_2"].source)
    logger.info("Cloud transport: %s (%s)", cfg.cloud.transport, cfg.cloud.api_endpoint)

    if yolo_weights:
        logger.info("Using YOLO person detector: %s", yolo_weights)
        detector: PersonDetectorBackend = YoloPersonDetector(cfg.vexdet, weights_path=yolo_weights)
    elif hog_test:
        logger.info("Using OpenCV HOG person detector (--hog-test mode)")
        detector = OpenCVHogPersonDetector(cfg.vexdet)
    else:
        logger.info("Starting WorkZone Edge with VEXDET ONNX: %s", cfg.vexdet.onnx_path)
        detector = VexdetOnnxDetector(cfg.vexdet)

    queue = OfflineEventQueue(cfg.cloud.offline_db_path)
    publisher = CloudEventPublisher(cfg.cloud, queue)
    processor = EdgePipelineProcessor(cfg, detector, publisher)
    processor.run_live_rtsp()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WorkZone Vision Real CCTV Edge Runner")
    parser.add_argument("--config", default=None, help="Path to system_config.yaml")
    parser.add_argument("--cam1", default=None, help="Camera 1 RTSP URL, MP4 path, or webcam index")
    parser.add_argument("--cam2", default=None, help="Camera 2 RTSP URL, MP4 path, or 'none' to disable")
    parser.add_argument("--api-url", default=None, help="Backend base URL (e.g. https://43-204-146-167.sslip.io)")
    parser.add_argument("--api-key", default=None, help="EDGE_INGEST_API_KEY value")
    parser.add_argument("--onnx", default=None, help="Path to exported VEXDET ONNX model")
    parser.add_argument("--yolo-weights", default=None, help="Path to YOLO .pt/.onnx weights (e.g. models/yolov8n.pt)")
    parser.add_argument("--test-cameras", action="store_true", help="Test camera connection + frame push and exit")
    parser.add_argument("--hog-test", action="store_true", help="Use built-in OpenCV HOG person detector for testing without ONNX")
    parser.add_argument("--all-people", action="store_true", help="Track all detected people instead of strict 2-student mode")
    args = parser.parse_args()

    run_edge_service(
        config_path=args.config,
        cam1_source=args.cam1,
        cam2_source=args.cam2,
        api_url=args.api_url,
        api_key=args.api_key,
        onnx_path=args.onnx,
        yolo_weights=args.yolo_weights,
        test_only=args.test_cameras,
        hog_test=args.hog_test,
        all_people=args.all_people,
    )
