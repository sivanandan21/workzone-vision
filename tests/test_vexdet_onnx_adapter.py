"""Unit tests for VEXDET ONNX adapter, Laplacian blur filtering, CLAHE, and IoU deduplication."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from edge.src.config import CameraConfig, SystemConfig, VexdetEdgeConfig
from edge.src.detector import DetectionBatch, VexdetOnnxDetector
from edge.src.edge_runner import EdgePipelineProcessor
from edge.src.offline_queue import OfflineEventQueue
from edge.src.publisher import CloudEventPublisher
from edge.src.tracker import TrackedObject
from edge.src.vision_utils import (
    compute_blur_score,
    deduplicate_detections,
    enhance_cctv_frame,
    enhance_low_light_bgr,
    fuse_boxes_wbf,
)


def test_vexdet_apache_model_whitelist() -> None:
    assert VexdetEdgeConfig(model_name="RFDETRNano").model_name == "RFDETRNano"
    for forbidden in ("YOLOv8", "YOLO11", "ultralytics"):
        with pytest.raises(ValueError):
            VexdetEdgeConfig(model_name=forbidden)


def test_laplacian_blur_and_clahe() -> None:
    sharp = np.zeros((160, 160, 3), dtype=np.uint8)
    cv2.rectangle(sharp, (30, 30), (130, 130), (220, 220, 220), 2)
    cv2.putText(sharp, "VEXDET", (35, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    blurry = cv2.GaussianBlur(sharp, (15, 15), 5.0)

    assert compute_blur_score(sharp) > compute_blur_score(blurry) * 3.0

    dark_rgb = np.full((120, 120, 3), 25, dtype=np.uint8)
    dark_rgb[30:90, 30:90] = 60
    enhanced = enhance_cctv_frame(dark_rgb, clip_limit=2.0, tile_grid=(8, 8))
    assert enhanced.shape == dark_rgb.shape
    assert enhanced.dtype == np.uint8
    assert np.std(enhanced) > np.std(dark_rgb)


def test_deduplicate_overlapping_boxes() -> None:
    boxes = np.array(
        [
            [100, 100, 200, 300],
            [104, 102, 198, 298],  # Duplicate detection on same person
            [350, 110, 440, 310],
        ],
        dtype=np.float32,
    )
    scores = np.array([0.92, 0.78, 0.88], dtype=np.float32)
    cids = np.array([0, 0, 0], dtype=np.int32)
    names = ["person", "person", "person"]

    d_boxes, d_scores, _, _ = deduplicate_detections(boxes, scores, cids, names, iou_threshold=0.50)
    assert len(d_boxes) == 2
    assert float(d_scores[0]) == pytest.approx(0.92)

    # Nested smaller partial torso box inside a full-person box must also be suppressed
    nested_boxes = np.array(
        [
            [490, 60, 630, 820],   # Full walking person (0.95)
            [505, 180, 545, 345],  # Partial upper sub-box inside full person (0.53)
        ],
        dtype=np.float32,
    )
    n_boxes, n_scores, _, _ = deduplicate_detections(
        nested_boxes,
        np.array([0.95, 0.53], dtype=np.float32),
        np.array([0, 0], dtype=np.int32),
        ["person", "person"],
        iou_threshold=0.50,
    )
    assert len(n_boxes) == 1
    assert float(n_scores[0]) == pytest.approx(0.95)


def test_decode_rfdetr_onnx_outputs() -> None:
    # Construct adapter bypassing file check to test ONNX tensor decoding directly
    detector = VexdetOnnxDetector.__new__(VexdetOnnxDetector)
    detector.config = VexdetEdgeConfig(
        target_classes=["person"],
        custom_class_map={"student_1": "001", "student_2": "002"},
        confidence_threshold=0.45,
        dedup_iou_threshold=0.50,
    )
    detector.coco_person_class_id = 1
    detector.class_id_to_name = {0: "person", 1: "student_1", 2: "chair"}

    # Normalized cxcywh boxes + raw logits (sigmoid(3.0) ~= 0.95, sigmoid(-3.0) ~= 0.047)
    raw_boxes = np.array([[[0.5, 0.5, 0.2, 0.4], [0.2, 0.2, 0.1, 0.1], [0.8, 0.5, 0.15, 0.35]]], dtype=np.float32)
    raw_logits = np.array(
        [
            [
                [3.0, -4.0, -4.0],   # person ~0.95 (KEEP)
                [-4.0, -4.0, 3.0],   # chair ~0.95 (FILTER OUT)
                [-4.0, 2.5, -4.0],   # student_1 ~0.92 (KEEP)
            ]
        ],
        dtype=np.float32,
    )
    boxes, scores, cids, names = detector._decode_onnx_outputs([raw_boxes, raw_logits], orig_h=480, orig_w=640)
    assert len(boxes) == 2
    assert names == ["person", "student_1"]
    assert boxes[0][0] == pytest.approx(256.0)
    assert boxes[0][2] == pytest.approx(384.0)

    # Verify 91-class COCO ONNX keeps class 1 ('person') and ignores class 0 background
    coco_det = VexdetOnnxDetector.__new__(VexdetOnnxDetector)
    coco_det.config = VexdetEdgeConfig(model_name="RFDETRMedium", confidence_threshold=0.45)
    coco_det.coco_person_class_id = 1
    coco_det.class_id_to_name = {}
    coco_boxes = np.array([[[0.5, 0.5, 0.2, 0.4], [0.3, 0.3, 0.2, 0.4]]], dtype=np.float32)
    coco_logits = np.full((1, 2, 91), -4.0, dtype=np.float32)
    coco_logits[0, 0, 0] = 3.0   # class 0 background -> ignore
    coco_logits[0, 1, 1] = 3.0   # class 1 person -> keep
    c_boxes, _, c_cids, c_names = coco_det._decode_onnx_outputs([coco_boxes, coco_logits], orig_h=480, orig_w=640)
    assert len(c_boxes) == 1
    assert c_cids.tolist() == [1]
    assert c_names == ["person"]


def test_low_light_boost_and_wbf_fusion() -> None:
    very_dark = np.full((120, 120, 3), 18, dtype=np.uint8)
    very_dark[20:100, 30:90] = 35
    boosted = enhance_cctv_frame(very_dark, clip_limit=2.0, tile_grid=(8, 8))
    assert float(np.mean(boosted)) > float(np.mean(very_dark)) * 2.0

    preview_lit = enhance_low_light_bgr(very_dark)
    assert float(np.mean(preview_lit)) > float(np.mean(very_dark)) * 2.0

    well_lit = np.full((120, 120, 3), 140, dtype=np.uint8)
    assert np.array_equal(enhance_low_light_bgr(well_lit), well_lit)

    # Verify Weighted Boxes Fusion clusters multi-pass detections into weighted average + consensus boost
    boxes = np.array([[100, 100, 200, 300], [110, 104, 210, 296]], dtype=np.float32)
    scores = np.array([0.80, 0.40], dtype=np.float32)
    cids = np.array([1, 1], dtype=np.int32)
    f_boxes, f_scores, f_cids, f_names = fuse_boxes_wbf(boxes, scores, cids, ["person", "person"], iou_threshold=0.55)
    assert len(f_boxes) == 1
    assert float(f_scores[0]) > 0.80
    assert float(f_boxes[0][0]) == pytest.approx(103.33, abs=0.2)
    assert f_cids.tolist() == [1]
    assert f_names == ["person"]


def test_rejects_non_human_slivers_and_stale_overlay_ghosts(tmp_path) -> None:
    coco_det = VexdetOnnxDetector.__new__(VexdetOnnxDetector)
    coco_det.config = VexdetEdgeConfig(model_name="RFDETRLarge", confidence_threshold=0.52)
    coco_det.coco_person_class_id = 1
    coco_det.class_id_to_name = {}

    # Box 0: low-confidence object (0.34); Box 1: tiny 10x12 sliver; Box 2: flat 320x20 strip; Box 3: valid person
    raw_boxes = np.array(
        [
            [
                [0.10, 0.30, 0.09, 0.14],   # valid size but score ~0.34 < 0.52 -> reject
                [0.50, 0.50, 0.01, 0.011],  # 9.6 x 11.9 px -> too small on 960x1080 -> reject
                [0.50, 0.70, 0.33, 0.019],  # 317 x 20 px aspect > 4.5 -> flat non-human -> reject
                [0.75, 0.48, 0.09, 0.15],   # 86 x 162 px score ~0.95 -> keep
            ]
        ],
        dtype=np.float32,
    )
    raw_logits = np.full((1, 4, 91), -5.0, dtype=np.float32)
    raw_logits[0, 0, 1] = -0.66   # sigmoid(-0.66) ~= 0.34
    raw_logits[0, 1, 1] = 3.0     # tiny
    raw_logits[0, 2, 1] = 3.0     # ultra flat
    raw_logits[0, 3, 1] = 3.0     # valid human

    boxes, scores, cids, names = coco_det._decode_onnx_outputs([raw_boxes, raw_logits], orig_h=1080, orig_w=960)
    assert len(boxes) == 1
    assert cids.tolist() == [1]
    assert names == ["person"]
    assert float(scores[0]) > 0.90

    # Verify _compute_overlay_boxes returns ONLY current positions without ghost trailing boxes
    cfg = SystemConfig(
        cameras={
            "cam_1": CameraConfig(id="cam_1", name="Main", room="Room 1", source="none"),
            "cam_2": CameraConfig(id="cam_2", name="Alt", room="Room 2", source="none"),
        },
    )
    cfg.cloud.local_state_db_path = str(tmp_path / "q.db")
    cfg.cloud.snapshots_dir = str(tmp_path / "snaps")
    queue = OfflineEventQueue(cfg.cloud.local_state_db_path)
    pub = CloudEventPublisher(cfg.cloud, queue)
    proc = EdgePipelineProcessor(cfg, detector=coco_det, publisher=pub)

    b1 = DetectionBatch(
        boxes_xyxy=np.array([[100.0, 100.0, 180.0, 260.0]], dtype=np.float32),
        scores=np.array([0.92], dtype=np.float32),
        class_ids=np.array([1], dtype=np.int32),
        class_names=["person"],
    )
    out1 = proc._compute_overlay_boxes(
        "cam_1",
        [TrackedObject("cam_1", 1, np.array([100.0, 100.0, 180.0, 260.0], dtype=np.float32), (140.0, 260.0), 0.92, "person")],
        b1,
    )
    assert len(out1) == 1

    # Person moved to x=500: old x=100 box must NOT remain as a ghost box
    b2 = DetectionBatch(
        boxes_xyxy=np.array([[500.0, 100.0, 580.0, 260.0]], dtype=np.float32),
        scores=np.array([0.92], dtype=np.float32),
        class_ids=np.array([1], dtype=np.int32),
        class_names=["person"],
    )
    out2 = proc._compute_overlay_boxes(
        "cam_1",
        [TrackedObject("cam_1", 1, np.array([500.0, 100.0, 580.0, 260.0], dtype=np.float32), (540.0, 260.0), 0.92, "person")],
        b2,
    )
    assert len(out2) == 1
    assert out2[0][0][0] == pytest.approx(500.0)
    queue.close()


def test_lut_tensor_prep_and_fmp4_encoder() -> None:
    from edge.src.detector import IMAGENET_MEAN, IMAGENET_STD
    from edge.src.stream_encoder import Fmp4H264Encoder, compute_display_resolution, scale_boxes_for_display
    from edge.src.vision_utils import annotate_monitor_frame

    det = VexdetOnnxDetector.__new__(VexdetOnnxDetector)
    det._input_hw = (64, 64)
    lut_table = ((np.arange(256, dtype=np.float32)[:, None] / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)
    det._channel_luts = (
        np.ascontiguousarray(lut_table[:, 0]),
        np.ascontiguousarray(lut_table[:, 1]),
        np.ascontiguousarray(lut_table[:, 2]),
    )
    sample = np.random.default_rng(7).integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    expected = np.transpose((sample.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD, (2, 0, 1))[None, ...]
    actual = det._prepare_tensor(sample)
    assert np.allclose(actual, expected, atol=1e-6)

    assert compute_display_resolution(960, 1080) == (1440, 1080)
    assert compute_display_resolution(960, 1080, target_height=2160) == (2880, 2160)
    assert compute_display_resolution(1280, 720) == (1280, 720)
    scaled = scale_boxes_for_display([((100.0, 200.0, 300.0, 500.0), "Person 1")], 960, 1080, 1440, 1080)
    assert scaled[0][0] == pytest.approx((150.0, 200.0, 450.0, 500.0))

    hud_img = annotate_monitor_frame(
        np.full((480, 640, 3), 200, dtype=np.uint8),
        boxes_with_labels=[],
        timestamp_label="02 Dec 2026  05:00:00 PM",
    )
    # Dark HUD banner covers top-right edge and renders crisp bright clock digits
    assert float(hud_img[2, 635].mean()) < 60.0
    assert bool(np.any(hud_img[2:24, 430:] > 220))

    try:
        import av  # noqa: F401
    except ImportError:
        return

    enc = Fmp4H264Encoder(width=320, height=240, fps=15, bitrate_kbps=600, gop_frames=6)
    img = np.full((240, 320, 3), 90, dtype=np.uint8)
    init_found = False
    frags_found = 0
    for idx in range(5):
        init_seg, frags = enc.encode_frame(img, timestamp=100.0 + idx * 0.066)
        if init_seg:
            init_found = True
        frags_found += len(frags)
    enc.close()
    assert init_found
    assert frags_found >= 4


def test_simultaneous_dual_camera_processing_and_config(tmp_path) -> None:
    import threading
    from edge.src.capture import FramePacket
    from edge.src.config import load_system_config

    room_cfg = load_system_config("configs/cam4_room_config.yaml")
    assert "idc=4" in room_cfg.cameras["cam_1"].source
    assert "idc=6" in room_cfg.cameras["cam_2"].source
    assert room_cfg.cameras["cam_2"].target_fps >= 15.0

    class _MockDualDetector:
        def detect(self, frame_bgr: np.ndarray) -> DetectionBatch:
            # Distinguishes cam_1 (mean ~60) vs cam_2 (mean ~180)
            is_cam1 = float(frame_bgr.mean()) < 120.0
            box = [[50.0, 40.0, 120.0, 200.0]] if is_cam1 else [[200.0, 50.0, 290.0, 220.0]]
            return DetectionBatch(
                boxes_xyxy=np.array(box, dtype=np.float32),
                scores=np.array([0.91], dtype=np.float32),
                class_ids=np.array([1], dtype=np.int32),
                class_names=["person"],
            )

    cfg = SystemConfig(
        cameras={
            "cam_1": CameraConfig(id="cam_1", name="Cam 1", room="IN_ROOM_1", source="none"),
            "cam_2": CameraConfig(id="cam_2", name="Cam 2", room="IN_ROOM_2", source="none"),
        },
    )
    cfg.cloud.local_state_db_path = str(tmp_path / "dual_q.db")
    cfg.cloud.snapshots_dir = str(tmp_path / "dual_snaps")
    queue = OfflineEventQueue(cfg.cloud.local_state_db_path)
    pub = CloudEventPublisher(cfg.cloud, queue)
    proc = EdgePipelineProcessor(cfg, detector=_MockDualDetector(), publisher=pub)

    errors = []

    def _run_cam(cam_id: str, fill_val: int) -> None:
        try:
            frame = np.full((240, 320, 3), fill_val, dtype=np.uint8)
            for i in range(6):
                pkt = FramePacket(camera_id=cam_id, frame_bgr=frame, timestamp_epoch=1000.0 + i * 0.05, frame_seq=i)
                proc.process_frame(pkt)
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_run_cam, args=("cam_1", 60))
    t2 = threading.Thread(target=_run_cam, args=("cam_2", 180))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert not errors
    assert proc._latest_boxes_labels["cam_1"][0][0][0] == pytest.approx(50.0, abs=10.0)
    assert proc._latest_boxes_labels["cam_2"][0][0][0] == pytest.approx(200.0, abs=10.0)
    queue.close()


def test_rtsp_ffmpeg_options_scoped_to_rtsp_streams(monkeypatch) -> None:
    import os
    from edge.src import capture

    seen_opts = []

    class _DummyCap:
        def isOpened(self) -> bool:
            return False

    def _fake_cap(*args, **kwargs):
        seen_opts.append((args, os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")))
        return _DummyCap()

    monkeypatch.delenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", raising=False)
    monkeypatch.setattr(capture.cv2, "VideoCapture", _fake_cap)

    capture._open_video_capture("rtsp://admin:pass@192.168.1.33:554/stream", prefer_ffmpeg=True)
    assert seen_opts[-1][1] is not None and "fflags;nobuffer" in seen_opts[-1][1]
    assert "OPENCV_FFMPEG_CAPTURE_OPTIONS" not in os.environ

    monkeypatch.setenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|fflags;nobuffer")
    capture._open_video_capture("/tmp/sim_cam1.mp4", prefer_ffmpeg=False)
    assert seen_opts[-1][1] is None
    assert os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS") == "rtsp_transport;tcp|fflags;nobuffer"


def test_clarity_level51_resolution_and_live_face_boxes() -> None:
    from edge.src.config import ReIDConfig
    from edge.src.reid import CrossingReIDMatcher, EnrolledProfile
    from edge.src.stream_encoder import compute_display_resolution
    from edge.src.vision_utils import annotate_monitor_frame, enhance_cctv_clarity_bgr

    assert compute_display_resolution(960, 1080, target_height=2640) == (3520, 2640)

    # Daylight clarity filter sharpens details while keeping bright scene exposure intact
    rng = np.random.default_rng(11)
    bright = rng.integers(100, 190, size=(240, 320, 3), dtype=np.uint8)
    clarified = enhance_cctv_clarity_bgr(bright)
    assert clarified.shape == bright.shape and clarified.dtype == np.uint8

    # Live face detector/recognizer maps enrolled face vector onto both face box and person tag
    cfg = ReIDConfig(strict_target_mode=False)
    reid = CrossingReIDMatcher(cfg)
    enrolled_vec = np.zeros((128,), dtype=np.float32)
    enrolled_vec[0] = 1.0
    reid._profiles["001"] = EnrolledProfile(person_id="001", display_name="Alice", face_embeddings=[enrolled_vec])

    class _MockFD:
        def setInputSize(self, sz):
            self.sz = sz

        def detect(self, img):
            return 1, np.array([[20.0, 10.0, 40.0, 45.0, 0.92]], dtype=np.float32)

    class _MockFR:
        def alignCrop(self, img, face):
            return img

        def feature(self, aligned):
            v = np.zeros((1, 128), dtype=np.float32)
            v[0, 0] = 0.98
            v[0, 1] = 0.1
            return v

    reid._face_detector = _MockFD()
    reid._face_recognizer = _MockFR()

    frame = np.full((360, 480, 3), 120, dtype=np.uint8)
    face_boxes, updated_persons = reid.detect_and_recognize_faces(
        frame,
        [((100.0, 50.0, 240.0, 320.0), "Person 1")],
    )
    assert len(face_boxes) == 1
    assert face_boxes[0][1].startswith("Alice")
    assert updated_persons[0][1] == "Alice"

    rendered = annotate_monitor_frame(
        frame,
        boxes_with_labels=updated_persons,
        face_boxes_with_labels=face_boxes,
    )
    assert rendered.shape == frame.shape


def test_anamorphic_4x3_dvr_letterbox_unpads_correctly() -> None:
    detector = VexdetOnnxDetector.__new__(VexdetOnnxDetector)
    detector.config = VexdetEdgeConfig(
        target_classes=["person"],
        confidence_threshold=0.33,
        dedup_iou_threshold=0.55,
        enable_low_light_fusion=False,
        input_size=(704, 704),
    )
    detector._input_hw = (704, 704)
    detector._input_name = "images"
    detector._rfdetr_predictor = None
    detector.coco_person_class_id = 1
    detector.class_id_to_name = {0: "person"}

    class _MockOrt:
        def run(self, _, __):
            # Box centered in 704x704 canvas spanning the exact 4:3 letterbox band [y=88..616] -> height = 528/704 = 0.75
            boxes = np.array([[[0.5, 0.5, 0.25, 0.75]]], dtype=np.float32)
            logits = np.array([[[4.0, -4.0]]], dtype=np.float32)
            return [boxes, logits]

    detector._ort_session = _MockOrt()
    dvr_frame = np.full((1080, 960, 3), 120, dtype=np.uint8)
    batch = detector.detect(dvr_frame)
    assert len(batch) == 1
    assert batch.boxes_xyxy[0] == pytest.approx([360.0, 0.0, 600.0, 1080.0], abs=3.0)

    # Background query coordinate > 1.5 must NOT break normalized cxcywh decoding for real person queries
    class _DriftingBgOrt:
        def run(self, _, __):
            boxes = np.array([[[0.5, 0.5, 0.25, 0.75], [1.75, 1.80, 0.40, 0.40]]], dtype=np.float32)
            logits = np.array([[[4.0, -4.0], [-8.0, 4.0]]], dtype=np.float32)
            return [boxes, logits]

    detector._ort_session = _DriftingBgOrt()
    batch2 = detector.detect(dvr_frame)
    assert len(batch2) == 1
    assert batch2.boxes_xyxy[0] == pytest.approx([360.0, 0.0, 600.0, 1080.0], abs=3.0)
