"""Main edge orchestrator wiring Cam 1 & Cam 2 streams, VEXDET ONNX, ByteTrack, LineZones, and ReID."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import http.client
import logging
import os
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
from edge.src.detector import DetectionBatch, PersonDetectorBackend, VexdetOnnxDetector
from edge.src.vision_utils import compute_iou_matrix, enhance_cctv_clarity_bgr, enhance_low_light_bgr
from edge.src.publisher import CloudEventPublisher
from edge.src.reid import CrossingReIDMatcher
from edge.src.stream_encoder import (
    AsyncLiveStreamPusher as _AsyncFramePreviewPusher,
    Fmp4H264Encoder,
    compute_display_resolution,
    scale_boxes_for_display,
)
from edge.src.tracker import IndependentCameraTracker
from edge.src.tripwire import BidirectionalLineZone, CrossingEvent

logger = logging.getLogger("workzone.edge")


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
        self._last_snapshot_push: Dict[str, float] = {}
        self._fmp4_encoders: Dict[str, Optional[Fmp4H264Encoder]] = {}
        self._no_4k_fallback: set = set()
        self._overlay_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._active_stream_count = max(
            1,
            sum(
                1
                for c in config.cameras.values()
                if c.source and c.source.strip().lower() != "none"
            ),
        )
        self._latest_boxes_labels: Dict[str, List[Tuple[Tuple[float, ...], str]]] = {}
        self._latest_face_boxes_labels: Dict[str, List[Tuple[Tuple[float, ...], str]]] = {}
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
        resolved_labels: Optional[Dict[int, str]] = None,
    ) -> List[Tuple[Tuple[float, ...], str]]:
        """Build frame-exact green bounding boxes without stale trailing holdover."""
        fresh_boxes: List[Tuple[Tuple[float, ...], str]] = []
        tracked_arr_list = []
        enrolled_mode = self.reid.identity_store is None and self.reid.has_enrolled_profiles()
        bystander_lbl = self.config.reid.bystander_label or "Person"
        for obj in tracked:
            label: Optional[str] = resolved_labels.get(obj.track_id) if resolved_labels else None
            if not label:
                key = (cam_id, obj.track_id)
                with self._state_lock:
                    pid_tuple = self.reid._track_to_person.get(key)
                if pid_tuple:
                    perm_name = self.reid.get_permanent_display_name(pid_tuple[0])
                    label = perm_name if perm_name else f"S-{pid_tuple[0]}"
                elif self.reid.identity_store is not None:
                    label = "Learning..."
                elif enrolled_mode:
                    label = bystander_lbl
                else:
                    label = f"Person {obj.track_id}"
            arr = np.asarray(obj.box_xyxy, dtype=np.float32)
            fresh_boxes.append((tuple(arr.tolist()), label))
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
                    arr = np.asarray(batch.boxes_xyxy[idx], dtype=np.float32)
                    if self.reid.identity_store is not None:
                        fb_lbl = "Learning..."
                    elif enrolled_mode:
                        fb_lbl = bystander_lbl
                    else:
                        fb_lbl = f"Person {conf:.0%}"
                    fresh_boxes.append((tuple(arr.tolist()), fb_lbl))

        return fresh_boxes

    def _run_inference_step(
        self,
        packet: FramePacket,
        iso_timestamp_override: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Tuple[Tuple[float, ...], str]], List[Tuple[Tuple[float, ...], str]]]:
        """Run detection, ByteTrack, tripwire crossings, face recognition, and overlay cache update."""
        cam_id = packet.camera_id
        frame_bgr = packet.frame_bgr
        h, w = frame_bgr.shape[:2]

        batch = self.detector.detect(frame_bgr)
        tracked = self.trackers[cam_id].update(frame_bgr, batch)
        live_face_boxes: List[Tuple[Tuple[float, ...], str]] = []
        resolved_labels: Optional[Dict[int, str]] = None
        enrolled_mode = self.reid.identity_store is None and self.reid.has_enrolled_profiles()
        if self.reid.identity_store is not None:
            live_face_boxes, resolved_labels = self.reid.recognize_and_train_live_frame(
                cam_id,
                frame_bgr,
                tracked,
                timestamp_epoch=packet.timestamp_epoch,
            )
        elif enrolled_mode:
            live_face_boxes, resolved_labels = self.reid.recognize_enrolled_live_frame(
                cam_id,
                frame_bgr,
                tracked,
                timestamp_epoch=packet.timestamp_epoch,
            )
        crossings = self.tripwires[cam_id].update(tracked, w, h, packet.timestamp_epoch)

        emitted: List[Dict[str, Any]] = []
        if crossings:
            with self._state_lock:
                for crossing in crossings:
                    payload = self._handle_crossing(crossing, iso_timestamp_override)
                    if payload is not None:
                        emitted.append(payload)
                        self.emitted_events.append(payload)
        else:
            with self._state_lock:
                if self.publisher.queue.pending_count() > 0:
                    self.publisher.flush_pending()

        boxes_labels = self._compute_overlay_boxes(cam_id, tracked, batch, resolved_labels=resolved_labels)
        if self.reid.identity_store is not None or enrolled_mode:
            face_boxes_labels = live_face_boxes
        else:
            face_boxes_labels, boxes_labels = self.reid.detect_and_recognize_faces(frame_bgr, boxes_labels)
        with self._overlay_lock:
            self._latest_boxes_labels[cam_id] = boxes_labels
            self._latest_face_boxes_labels[cam_id] = face_boxes_labels
        return emitted, boxes_labels, face_boxes_labels

    def process_frame(self, packet: FramePacket, iso_timestamp_override: Optional[str] = None) -> List[Dict[str, Any]]:
        """Process one camera frame packet synchronously; returns any emitted crossing payloads."""
        emitted, boxes_labels, face_boxes_labels = self._run_inference_step(packet, iso_timestamp_override)
        h, w = packet.frame_bgr.shape[:2]
        self._push_preview_frame(
            packet.camera_id,
            packet.frame_bgr,
            boxes_labels,
            w,
            h,
            face_boxes_labels=face_boxes_labels,
        )
        return emitted

    def _get_or_create_fmp4_encoder(self, cam_id: str, dst_w: int, dst_h: int) -> Optional[Fmp4H264Encoder]:
        if self._preview_pusher is None:
            return None
        reset_req = self._preview_pusher.consume_encoder_reset(cam_id)
        existing = self._fmp4_encoders.get(cam_id)
        if existing is not None and (reset_req or existing.width != dst_w or existing.height != dst_h):
            existing.close()
            self._fmp4_encoders[cam_id] = None
            existing = None
        if existing is None:
            try:
                cam_cfg = self.config.cameras.get(cam_id)
                fps = int(round(cam_cfg.target_fps)) if cam_cfg is not None else 15
                bitrate = 2200 if self._active_stream_count > 1 else 3500
                existing = Fmp4H264Encoder(width=dst_w, height=dst_h, fps=fps, bitrate_kbps=bitrate, gop_frames=20)
                self._fmp4_encoders[cam_id] = existing
            except ImportError:
                return None
        return existing

    def _push_preview_frame(
        self,
        cam_id: str,
        frame_bgr: np.ndarray,
        boxes_labels: List[Tuple[Tuple[float, ...], str]],
        frame_w: int,
        frame_h: int,
        face_boxes_labels: Optional[List[Tuple[Tuple[float, ...], str]]] = None,
    ) -> None:
        """Encode crisp low-latency QHD+ (1920x1440) H.264 fMP4 WebSocket stream (or JPEG HTTP fallback)."""
        if self._preview_pusher is None:
            return
        now = time.time()
        if (now - self._last_preview_push.get(cam_id, 0.0)) < 0.03:
            return
        self._last_preview_push[cam_id] = now
        try:
            from edge.src.vision_utils import annotate_monitor_frame

            ws_active = self._preview_pusher.ws_streaming_active(cam_id)
            snap_w, snap_h = compute_display_resolution(frame_w, frame_h, target_height=None)
            clarity_native = enhance_cctv_clarity_bgr(frame_bgr)
            live_ts_label = datetime.fromtimestamp(now).strftime("%d %b %Y  %I:%M:%S %p")
            target_height = 1440 if (ws_active and cam_id not in self._no_4k_fallback) else None
            dst_w, dst_h = compute_display_resolution(frame_w, frame_h, target_height=target_height)

            # Primary: H.264 QHD+ (1920x1440) Spatial-AQ ultra-low-latency hardware fMP4 stream via WebSocket
            if ws_active:
                encoder = self._get_or_create_fmp4_encoder(cam_id, dst_w, dst_h)
                if encoder is not None:
                    # Fallback cleanly to 1440x1080 if host lacks GPU NVENC (remember choice to avoid thrashing)
                    if encoder.codec_name == "libx264" and dst_h > 1080:
                        self._no_4k_fallback.add(cam_id)
                        dst_w, dst_h = snap_w, snap_h
                        encoder = self._get_or_create_fmp4_encoder(cam_id, dst_w, dst_h)
                    if encoder is not None:
                        target_bgr = (
                            cv2.resize(clarity_native, (dst_w, dst_h), interpolation=cv2.INTER_CUBIC)
                            if (dst_w != frame_w or dst_h != frame_h)
                            else clarity_native
                        )
                        scaled_boxes = scale_boxes_for_display(boxes_labels, frame_w, frame_h, dst_w, dst_h)
                        scaled_faces = scale_boxes_for_display(face_boxes_labels or [], frame_w, frame_h, dst_w, dst_h)
                        annotated = annotate_monitor_frame(
                            target_bgr,
                            boxes_with_labels=scaled_boxes,
                            tripwire_segment=None,
                            tripwire_label="",
                            timestamp_label=live_ts_label,
                            face_boxes_with_labels=scaled_faces,
                        )
                        init_seg, frags = encoder.encode_frame(annotated, timestamp=now)
                        if init_seg is not None or frags:
                            self._preview_pusher.submit_fmp4(cam_id, init_seg, frags)
                        if (now - self._last_snapshot_push.get(cam_id, 0.0)) >= 1.5:
                            self._last_snapshot_push[cam_id] = now
                            snap_img = (
                                cv2.resize(annotated, (snap_w, snap_h), interpolation=cv2.INTER_AREA)
                                if (dst_w != snap_w or dst_h != snap_h)
                                else annotated
                            )
                            ok, snap_buf = cv2.imencode(".jpg", snap_img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                            if ok:
                                self._preview_pusher.submit(cam_id, snap_buf.tobytes())
                        return

            # Fallback: crisp 1440x1080 4:3 HTTP JPEG upload when PyAV/WebSocket endpoint is unavailable
            fb_base = (
                cv2.resize(clarity_native, (snap_w, snap_h), interpolation=cv2.INTER_CUBIC)
                if (snap_w != frame_w or snap_h != frame_h)
                else clarity_native
            )
            scaled_fb_boxes = scale_boxes_for_display(boxes_labels, frame_w, frame_h, snap_w, snap_h)
            scaled_fb_faces = scale_boxes_for_display(face_boxes_labels or [], frame_w, frame_h, snap_w, snap_h)
            annotated_fb = annotate_monitor_frame(
                fb_base,
                boxes_with_labels=scaled_fb_boxes,
                tripwire_segment=None,
                tripwire_label="",
                timestamp_label=live_ts_label,
                face_boxes_with_labels=scaled_fb_faces,
            )
            ok, buf = cv2.imencode(".jpg", annotated_fb, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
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
        """Run simultaneous per-camera lockstep detection + H.264/JPEG live streaming loops."""
        cam1_cfg = self.config.cameras["cam_1"]
        cam2_cfg = self.config.cameras["cam_2"]
        streams = [("cam_1", LatestFrameStream("cam_1", cam1_cfg.source).start())]
        if cam2_cfg.source and cam2_cfg.source.strip().lower() != "none":
            streams.append(("cam_2", LatestFrameStream("cam_2", cam2_cfg.source).start()))
        self._active_stream_count = max(1, len(streams))

        stop_evt = threading.Event()
        min_interval = {
            "cam_1": 1.0 / max(cam1_cfg.target_fps, 1.0),
            "cam_2": 1.0 / max(cam2_cfg.target_fps, 1.0),
        }

        def _camera_worker(cid: str, stream: LatestFrameStream) -> None:
            seq_seen = -1
            last_push = 0.0
            interval = min_interval.get(cid, 0.05)
            slot_lock = threading.Lock()
            slot_evt = threading.Event()
            pending_encode: List[
                Optional[Tuple[np.ndarray, List[Tuple[Tuple[float, ...], str]], int, int, List[Tuple[Tuple[float, ...], str]]]]
            ] = [None]

            def _encode_worker() -> None:
                while not stop_evt.is_set():
                    slot_evt.wait(timeout=0.2)
                    slot_evt.clear()
                    with slot_lock:
                        item = pending_encode[0]
                        pending_encode[0] = None
                    if item is None:
                        continue
                    f_bgr, b_lbls, fw, fh, fb_lbls = item
                    self._push_preview_frame(
                        cid,
                        f_bgr,
                        b_lbls,
                        fw,
                        fh,
                        face_boxes_labels=fb_lbls,
                    )

            enc_thread = threading.Thread(
                target=_encode_worker,
                name=f"workzone-enc-{cid}",
                daemon=True,
            )
            enc_thread.start()
            try:
                while not stop_evt.is_set():
                    now = time.time()
                    if (now - last_push) < interval:
                        time.sleep(0.004)
                        continue
                    pkt = stream.read_latest(seq_seen)
                    if pkt is not None:
                        seq_seen = pkt.frame_seq
                        last_push = now
                        try:
                            _, boxes_labels, face_boxes_labels = self._run_inference_step(pkt)
                            fh, fw = pkt.frame_bgr.shape[:2]
                            with slot_lock:
                                pending_encode[0] = (pkt.frame_bgr, boxes_labels, fw, fh, face_boxes_labels)
                            slot_evt.set()
                        except Exception:
                            logger.exception("[%s] Live inference error (continuing)", cid)
                    else:
                        time.sleep(0.004)
            finally:
                slot_evt.set()
                enc_thread.join(timeout=2.0)

        workers = [
            threading.Thread(
                target=_camera_worker,
                args=(cid, stream),
                name=f"workzone-cam-{cid}",
                daemon=True,
            )
            for cid, stream in streams
        ]
        for w in workers:
            w.start()

        t_start = time.time()
        try:
            while not stop_evt.is_set():
                if stop_after_seconds is not None and (time.time() - t_start) >= stop_after_seconds:
                    break
                time.sleep(0.1)
        except KeyboardInterrupt:
            pass
        finally:
            stop_evt.set()
            for w in workers:
                w.join(timeout=2.0)
            for _, stream in streams:
                stream.stop()
            for enc in self._fmp4_encoders.values():
                if enc is not None:
                    enc.close()
            self._fmp4_encoders.clear()
            if self._preview_pusher is not None:
                self._preview_pusher.stop()
            with self._state_lock:
                self.publisher.flush_pending()
            self.reid.close()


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
    test_only: bool = False,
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
    env_all_people = os.environ.get("EDGE_ALL_PEOPLE", "").strip().lower() in ("1", "true", "yes")
    if (all_people or env_all_people) and (cfg.reid.auto_enroll_from_live or not cfg.reid.enrolled_students):
        cfg.reid.strict_target_mode = False
        cfg.reid.allow_unknown_fallback = True

    if test_only:
        ok = test_camera_connections(cfg)
        raise SystemExit(0 if ok else 1)

    logger.info("Cam 1 source: %s | Cam 2 source: %s", cfg.cameras["cam_1"].source, cfg.cameras["cam_2"].source)
    logger.info("Cloud transport: %s (%s)", cfg.cloud.transport, cfg.cloud.api_endpoint)
    logger.info("Starting WorkZone Edge with VEXDET ONNX (%s): %s", cfg.vexdet.model_name, cfg.vexdet.onnx_path)
    detector: PersonDetectorBackend = VexdetOnnxDetector(cfg.vexdet)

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
    parser.add_argument("--test-cameras", action="store_true", help="Test camera connection + frame push and exit")
    parser.add_argument("--all-people", action="store_true", help="Track all detected people instead of strict 2-student mode")
    args = parser.parse_args()

    run_edge_service(
        config_path=args.config,
        cam1_source=args.cam1,
        cam2_source=args.cam2,
        api_url=args.api_url,
        api_key=args.api_key,
        onnx_path=args.onnx,
        test_only=args.test_cameras,
        all_people=args.all_people,
    )
