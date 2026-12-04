"""Unit tests for crossing-event ReID, strict 2-student filtering, and 1-to-1 anti-duplicate matching."""

from __future__ import annotations

import cv2
import numpy as np

from edge.src.config import EnrolledStudentProfileConfig, ReIDConfig
from edge.src.reid import CrossingReIDMatcher
from edge.src.tracker import TrackedObject


def _solid_person_crop(shirt_bgr, pants_bgr) -> np.ndarray:
    img = np.full((128, 64, 3), 55, dtype=np.uint8)
    img[20:70, 10:54] = shirt_bgr
    img[70:120, 14:50] = pants_bgr
    cv2.line(img, (10, 40), (54, 40), (245, 245, 245), 2)
    return img


def test_strict_two_student_mode_rejects_bystander_and_avoids_duplicates() -> None:
    cfg = ReIDConfig(
        strict_target_mode=True,
        allow_unknown_fallback=False,
        combined_match_threshold=0.58,
        match_margin_threshold=0.05,
        enrolled_students={
            "001": EnrolledStudentProfileConfig(display_name="Student 1", custom_class_label="student_1"),
            "002": EnrolledStudentProfileConfig(display_name="Student 2", custom_class_label="student_2"),
        },
    )
    matcher = CrossingReIDMatcher(cfg, custom_class_map={"student_1": "001", "student_2": "002"})

    s1_crop = _solid_person_crop((230, 50, 20), (30, 40, 200))
    s2_crop = _solid_person_crop((210, 30, 180), (190, 180, 20))
    bystander_crop = _solid_person_crop((20, 220, 40), (20, 220, 220))

    matcher.register_student_reference("001", "Student 1", s1_crop, "student_1")
    matcher.register_student_reference("002", "Student 2", s2_crop, "student_2")

    t_s1 = TrackedObject("cam_1", 11, np.array([10, 10, 74, 138], np.float32), (42.0, 138.0), 0.9, "person", s1_crop, 200.0)
    t_bystander = TrackedObject("cam_1", 12, np.array([100, 10, 164, 138], np.float32), (132.0, 138.0), 0.9, "person", bystander_crop, 200.0)

    res_s1 = matcher.match_crossing("cam_1", t_s1, "INWARD", 10.0)
    assert res_s1.matched is True
    assert res_s1.person_id == "001"

    res_bystander = matcher.match_crossing("cam_1", t_bystander, "INWARD", 11.0)
    assert res_bystander.matched is False
    assert res_bystander.ignored_bystander is True

    # Cross-camera handoff to cam_2 matches same Student 1
    t_s1_cam2 = TrackedObject("cam_2", 5, np.array([20, 20, 84, 148], np.float32), (52.0, 148.0), 0.88, "person", s1_crop, 210.0)
    res_cam2 = matcher.match_crossing("cam_2", t_s1_cam2, "INWARD", 15.0)
    assert res_cam2.matched is True
    assert res_cam2.person_id == "001"

    # 1-to-1 Hungarian guard: even if two tracks resemble Student 1, at most ONE gets 001
    t_dup_s1 = TrackedObject("cam_1", 19, np.array([200, 10, 264, 138], np.float32), (232.0, 138.0), 0.8, "person", s1_crop, 200.0)
    assigned = matcher.match_frame_batch([t_s1, t_dup_s1, t_bystander])
    assigned_pids = [v.person_id for v in assigned.values()]
    assert assigned_pids.count("001") <= 1
    assert 12 not in assigned


def test_general_mode_unknown_track_fallback() -> None:
    cfg = ReIDConfig(strict_target_mode=False, appearance_match_threshold=0.90)
    matcher = CrossingReIDMatcher(cfg)
    unseen = TrackedObject(
        "cam_2",
        99,
        np.array([10, 10, 74, 138], np.float32),
        (42.0, 138.0),
        0.75,
        "person",
        _solid_person_crop((10, 10, 200), (200, 200, 200)),
        150.0,
    )
    res = matcher.match_crossing("cam_2", unseen, "INWARD", 25.0)
    assert res.matched is True
    assert res.person_id == "UNKNOWN_TRACK"


def test_live_auto_enroll_person_a_b_persists_across_restart(tmp_path) -> None:
    from edge.src.identity_store import index_to_person_label

    assert index_to_person_label(0) == ("PERSON_A", "Person A")
    assert index_to_person_label(1) == ("PERSON_B", "Person B")
    assert index_to_person_label(25) == ("PERSON_Z", "Person Z")
    assert index_to_person_label(26) == ("PERSON_AA", "Person AA")

    db_path = tmp_path / "live_identities.db"
    crops_dir = tmp_path / "crops"
    cfg = ReIDConfig(
        strict_target_mode=False,
        allow_unknown_fallback=True,
        auto_enroll_from_live=True,
        live_registry_db_path=str(db_path),
        live_crops_dir=str(crops_dir),
        face_match_threshold=0.42,
    )

    vec_a = np.zeros((128,), dtype=np.float32)
    vec_a[0] = 1.0
    vec_b = np.zeros((128,), dtype=np.float32)
    vec_b[10] = 1.0

    # Assign different synthetic face vectors per crop based on top-left corner marker pixel
    def _attach_mock_face(matcher: CrossingReIDMatcher) -> None:
        class _FD:
            def setInputSize(self, sz):
                self.sz = sz

            def detect(self, img):
                return 1, np.array([[12.0, 8.0, 24.0, 28.0, 0.91]], dtype=np.float32)

        class _FR:
            def alignCrop(self, img, face):
                return img

            def feature(self, aligned):
                cy, cx = aligned.shape[0] // 2, aligned.shape[1] // 2
                marker = int(aligned[cy, cx, 0])
                out = np.zeros((1, 128), dtype=np.float32)
                out[0, 0 if marker < 128 else 10] = 0.99
                return out

        matcher._face_detector = _FD()
        matcher._face_recognizer = _FR()

    def _make_frame_two_people(shirt_a, shirt_b, marker_left, marker_right):
        frame = np.full((300, 500, 3), 50, dtype=np.uint8)
        frame[40:260, 40:140] = shirt_a
        frame[42:180, 42:138, 0] = marker_left
        frame[40:260, 300:400] = shirt_b
        frame[42:180, 302:398, 0] = marker_right
        return frame

    # Session 1: Person A (left) and Person B (right) trained live from CCTV frames
    m1 = CrossingReIDMatcher(cfg)
    _attach_mock_face(m1)
    f1 = _make_frame_two_people((220, 40, 40), (40, 200, 40), marker_left=30, marker_right=210)
    t_a = TrackedObject("cam_1", 1, np.array([40, 40, 140, 260], np.float32), (90.0, 260.0), 0.92, "person")
    t_b = TrackedObject("cam_1", 2, np.array([300, 40, 400, 260], np.float32), (350.0, 260.0), 0.91, "person")

    for step in range(3):
        _, labels = m1.recognize_and_train_live_frame("cam_1", f1, [t_a, t_b], timestamp_epoch=100.0 + step)

    assert labels[1] == "Person A"
    assert labels[2] == "Person B"
    m1.close()

    # Session 2 (after full reload/restart): Person B moves to left wearing new shirt, Person A to right
    m2 = CrossingReIDMatcher(cfg)
    _attach_mock_face(m2)
    f2 = _make_frame_two_people((30, 30, 230), (180, 180, 30), marker_left=210, marker_right=30)
    t_b_new = TrackedObject("cam_2", 77, np.array([40, 40, 140, 260], np.float32), (90.0, 260.0), 0.90, "person")
    t_a_new = TrackedObject("cam_2", 88, np.array([300, 40, 400, 260], np.float32), (350.0, 260.0), 0.93, "person")

    _, labels_after_reload = m2.recognize_and_train_live_frame("cam_2", f2, [t_b_new, t_a_new], timestamp_epoch=99999.0)
    assert labels_after_reload[77] == "Person B"
    assert labels_after_reload[88] == "Person A"
    assert len(m2.identity_store.list_records()) == 2
    assert (crops_dir / "person_a").is_dir() and (crops_dir / "person_b").is_dir()
    m2.close()


def test_cross_camera_person_a_handoff_does_not_create_person_b(tmp_path) -> None:
    db_path = tmp_path / "handoff.db"
    cfg = ReIDConfig(
        strict_target_mode=False,
        allow_unknown_fallback=True,
        auto_enroll_from_live=True,
        live_registry_db_path=str(db_path),
        live_crops_dir=str(tmp_path / "crops"),
    )
    m = CrossingReIDMatcher(cfg)
    # Disable real local ONNX face/reid files if present so test deterministically checks handoff logic
    m._face_detector = None
    m._face_recognizer = None
    m._reid_ort = None

    shirt_crop = _solid_person_crop((210, 40, 40), (30, 30, 210))
    frame1 = np.full((300, 400, 3), 50, dtype=np.uint8)
    frame1[40:260, 40:140] = cv2.resize(shirt_crop, (100, 220))

    # Person A stays in cam_1 for 26 frames until enrolled as Person A
    t1 = TrackedObject("cam_1", 10, np.array([40, 40, 140, 260], np.float32), (90.0, 260.0), 0.90, "person")
    for idx in range(26):
        _, l1 = m.recognize_and_train_live_frame("cam_1", frame1, [t1], timestamp_epoch=100.0 + idx * 0.1)
    assert l1[10] == "Person A"

    # Person A exits cam_1 cleanly (next cam_1 frame has 0 people)
    m.recognize_and_train_live_frame("cam_1", frame1, [], timestamp_epoch=103.0)

    # 2 seconds later, Person A enters cam_2 with a brand-new track ID and slightly shifted view
    frame2 = np.full((300, 400, 3), 50, dtype=np.uint8)
    frame2[60:280, 200:300] = cv2.resize(shirt_crop, (100, 220))
    t2 = TrackedObject("cam_2", 55, np.array([200, 60, 300, 280], np.float32), (250.0, 280.0), 0.88, "person")
    _, l2 = m.recognize_and_train_live_frame("cam_2", frame2, [t2], timestamp_epoch=105.0)

    assert l2[55] == "Person A"
    assert len(m.identity_store.list_records()) == 1

    # Hybrid face + appearance matching handles tilted face scores (0.40 face + 0.75 OSNet)
    fa = np.zeros((128,), dtype=np.float32)
    fa[0] = 1.0
    aa = np.zeros((512,), dtype=np.float32)
    aa[0] = 1.0
    m.identity_store.record_observation("PERSON_A", face_vec=fa, face_score=0.80, app_vec=aa, camera_id="cam_2")

    f_tilt = np.zeros((128,), dtype=np.float32)
    f_tilt[0] = 0.40
    f_tilt[1] = float(np.sqrt(1.0 - 0.40 ** 2))
    a_tilt = np.zeros((512,), dtype=np.float32)
    a_tilt[0] = 0.75
    a_tilt[1] = float(np.sqrt(1.0 - 0.75 ** 2))
    hyb_pid, _, hyb_method = m.identity_store.match_best(face_vec=f_tilt, app_vec=a_tilt, camera_id="cam_2")
    assert hyb_pid == "PERSON_A"
    assert hyb_method == "hybrid_face_app"

    # Stranger with 0.44 face similarity + 0.62 appearance when Person A leaves MUST NOT steal Person A
    f_stranger = np.zeros((128,), dtype=np.float32)
    f_stranger[0] = 0.44
    f_stranger[2] = float(np.sqrt(1.0 - 0.44 ** 2))
    a_stranger = np.zeros((512,), dtype=np.float32)
    a_stranger[0] = 0.62
    a_stranger[2] = float(np.sqrt(1.0 - 0.62 ** 2))
    steal_pid, _, steal_method = m.identity_store.match_best(
        face_vec=f_stranger,
        app_vec=a_stranger,
        face_threshold=0.52,
        appearance_threshold=0.84,
        handoff_appearance_threshold=0.64,
        handoff_window_seconds=12.0,
        now_epoch=130.0,
        camera_id="cam_2",
    )
    assert steal_pid is None
    assert steal_method == "unmatched"
    m.close()


def test_global_uniqueness_prevents_same_person_in_both_cameras_simultaneously(tmp_path) -> None:
    cfg = ReIDConfig(
        strict_target_mode=False,
        allow_unknown_fallback=True,
        auto_enroll_from_live=True,
        live_registry_db_path=str(tmp_path / "unique.db"),
        live_crops_dir=str(tmp_path / "unique_crops"),
        face_match_threshold=0.42,
    )
    m = CrossingReIDMatcher(cfg)

    class _FD:
        def setInputSize(self, sz):
            self.sz = sz

        def detect(self, img):
            return 1, np.array([[12.0, 8.0, 24.0, 28.0, 0.92]], dtype=np.float32)

    class _FR:
        def alignCrop(self, img, face):
            return img

        def feature(self, aligned):
            # Intentionally return identical vector so only global uniqueness keeps cam_1 & cam_2 distinct
            out = np.zeros((1, 128), dtype=np.float32)
            out[0, 0] = 1.0
            return out

    m._face_detector = _FD()
    m._face_recognizer = _FR()
    m._reid_ort = None

    frame1 = np.full((300, 400, 3), 80, dtype=np.uint8)
    t1 = TrackedObject("cam_1", 1, np.array([40, 40, 140, 260], np.float32), (90.0, 260.0), 0.92, "person")
    for idx in range(3):
        _, l1 = m.recognize_and_train_live_frame("cam_1", frame1, [t1], timestamp_epoch=100.0 + idx * 0.1)
    assert l1[1] == "Person A"

    # While Person A is actively visible on cam_1, cam_2 must NOT assign Person A to a simultaneous box
    frame2 = np.full((300, 400, 3), 90, dtype=np.uint8)
    t2 = TrackedObject("cam_2", 7, np.array([150, 40, 250, 260], np.float32), (200.0, 260.0), 0.92, "person")
    for idx in range(3):
        _, l2 = m.recognize_and_train_live_frame("cam_2", frame2, [t2], timestamp_epoch=100.3 + idx * 0.1)
    assert l2[7] != "Person A"
    assert l2[7] == "Person B"
    m.close()


def test_fast_learning_and_landmark_false_face_rejection(tmp_path) -> None:
    cfg = ReIDConfig(
        strict_target_mode=False,
        allow_unknown_fallback=True,
        auto_enroll_from_live=True,
        live_registry_db_path=str(tmp_path / "fast.db"),
        live_crops_dir=str(tmp_path / "fast_crops"),
    )
    m = CrossingReIDMatcher(cfg)
    m._reid_ort = None

    # 1. Invalid 15-float YuNet hair hallucination (eyes below nose, uniform ROI) must be ignored cleanly
    class _BadHairFD:
        def setInputSize(self, sz):
            self.sz = sz

        def detect(self, img):
            # [x, y, w, h, rx, ry, lx, ly, nx, ny, ..., score] with eyes at bottom & nose above eyes
            return 1, np.array([[20, 20, 40, 48, 30, 58, 50, 58, 40, 30, 32, 62, 48, 62, 0.85]], dtype=np.float32)

    m._face_detector = _BadHairFD()
    f_plain = np.full((300, 400, 3), 60, dtype=np.uint8)
    assert m._extract_face_in_box(f_plain, (40, 40, 140, 260)) is None

    # 2. Occluded body-only track (confidence 0.38) learns cleanly within 10 frames instead of 25+
    m._face_detector = None
    f_occ = np.full((300, 400, 3), 70, dtype=np.uint8)
    f_occ[60:220, 60:140] = cv2.resize(_solid_person_crop((200, 50, 50), (40, 40, 190)), (80, 160))
    t_occ = TrackedObject("cam_1", 42, np.array([60, 60, 140, 220], np.float32), (100.0, 220.0), 0.38, "person")
    for idx in range(10):
        _, lbls = m.recognize_and_train_live_frame("cam_1", f_occ, [t_occ], timestamp_epoch=200.0 + idx * 0.1)
    assert lbls.get(42) == "Person A"
    m.close()


def test_enrolled_target_vigu_and_generic_person_uniqueness(tmp_path) -> None:
    from edge.src.config import CameraConfig, SystemConfig
    from edge.src.detector import DetectionBatch
    from edge.src.edge_runner import EdgePipelineProcessor
    from edge.src.offline_queue import OfflineEventQueue
    from edge.src.publisher import CloudEventPublisher

    ref_dir = tmp_path / "vigu"
    ref_dir.mkdir(parents=True, exist_ok=True)
    v_face = np.zeros((128,), dtype=np.float32)
    v_face[3] = 1.0
    v_app = np.zeros((512,), dtype=np.float32)
    v_app[7] = 1.0
    fw = (v_face * 4.0).astype(np.float32)
    aw = (v_app * 4.0).astype(np.float32)
    np.savez_compressed(
        str(ref_dir / "trained_profile.npz"),
        person_id=np.array(["VIGU"]),
        display_name=np.array(["VIGU"]),
        face_embeddings=v_face[None, :],
        app_embeddings=v_app[None, :],
        face_w=fw,
        face_b=np.array([-1.5], dtype=np.float32),
        app_w=aw,
        app_b=np.array([-1.5], dtype=np.float32),
    )

    cfg = SystemConfig(
        cameras={
            "cam_1": CameraConfig(id="cam_1", name="Cam 1", room="IN_ROOM_1", source="none"),
            "cam_2": CameraConfig(id="cam_2", name="Cam 2", room="IN_ROOM_2", source="none"),
        },
        reid=ReIDConfig(
            strict_target_mode=True,
            allow_unknown_fallback=False,
            auto_enroll_from_live=False,
            bystander_label="Person",
            face_detector_onnx="",
            face_recognizer_onnx="",
            appearance_reid_onnx="",
            enrolled_students={
                "VIGU": EnrolledStudentProfileConfig(display_name="VIGU", references_dir=str(ref_dir)),
            },
        ),
    )
    cfg.cloud.local_state_db_path = str(tmp_path / "state.db")
    cfg.cloud.offline_db_path = str(tmp_path / "outbox.db")
    cfg.cloud.snapshots_dir = str(tmp_path / "snaps")

    class _DummyDet:
        def detect(self, frame_bgr):
            return DetectionBatch(
                boxes_xyxy=np.array([[40, 40, 140, 260], [220, 40, 320, 260]], dtype=np.float32),
                scores=np.array([0.92, 0.90], dtype=np.float32),
                class_ids=np.array([1, 1], dtype=np.int32),
                class_names=["person", "person"],
            )

    queue = OfflineEventQueue(cfg.cloud.offline_db_path)
    pub = CloudEventPublisher(cfg.cloud, queue)
    proc = EdgePipelineProcessor(cfg, detector=_DummyDet(), publisher=pub)

    class _FD:
        def setInputSize(self, sz):
            self.sz = sz

        def detect(self, img):
            return 1, np.array([[12.0, 8.0, 24.0, 28.0, 0.92]], dtype=np.float32)

    class _FR:
        def alignCrop(self, img, face):
            return img

        def feature(self, aligned):
            cy, cx = aligned.shape[0] // 2, aligned.shape[1] // 2
            marker = int(aligned[cy, cx, 0])
            out = np.zeros((1, 128), dtype=np.float32)
            out[0, 3 if marker < 128 else 25] = 1.0
            return out

    proc.reid._face_detector = _FD()
    proc.reid._face_recognizer = _FR()

    frame = np.full((300, 400, 3), 220, dtype=np.uint8)
    frame[40:260, 40:140] = 30  # Left person = VIGU face marker

    from edge.src.capture import FramePacket

    _, boxes_lbls, face_lbls = proc._run_inference_step(FramePacket("cam_1", frame, 1, 100.0))
    labels_set = [lbl for _, lbl in boxes_lbls]
    assert labels_set.count("VIGU") == 1
    assert labels_set.count("Person") == 1
    assert [lbl for _, lbl in face_lbls] == ["VIGU"]

    # Simultaneous cam_2 with a non-Vigu stranger must stay Person and never duplicate VIGU
    stranger_frame = np.full((300, 400, 3), 220, dtype=np.uint8)
    _, cam2_lbls, _ = proc._run_inference_step(FramePacket("cam_2", stranger_frame, 1, 100.1))
    assert all(lbl == "Person" for _, lbl in cam2_lbls)

    # Track-swap on cam_1 (same box swapped to stranger face) self-heals back to Person within 2 frames
    for idx in range(2):
        _, after_swap_lbls, _ = proc._run_inference_step(FramePacket("cam_1", stranger_frame, 2 + idx, 101.0 + idx * 0.1))
    assert all(lbl == "Person" for _, lbl in after_swap_lbls)

    # Once VIGU is cleared from cam_1 and appears on cam_2, cam_2 picks up VIGU cleanly
    _, cam2_vigu_lbls, _ = proc._run_inference_step(FramePacket("cam_2", frame, 2, 102.0))
    cam2_names = [lbl for _, lbl in cam2_vigu_lbls]
    assert cam2_names.count("VIGU") == 1
    assert cam2_names.count("Person") == 1

    queue.close()
    proc.reid.close()
