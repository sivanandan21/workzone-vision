"""Crossing-event-only Re-Identification & strict 2-student target matching."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from edge.src.config import ReIDConfig
from edge.src.identity_store import PersistentIdentityRecord, PersistentIdentityStore, _max_same_shape_cosine
from edge.src.tracker import TrackedObject


@dataclass
class EnrolledProfile:
    person_id: str
    display_name: str
    custom_class_label: str = ""
    face_embeddings: List[np.ndarray] = field(default_factory=list)
    appearance_embeddings: List[np.ndarray] = field(default_factory=list)
    session_appearance: Optional[np.ndarray] = None
    face_clf_w: Optional[np.ndarray] = None
    face_clf_b: float = 0.0
    app_clf_w: Optional[np.ndarray] = None
    app_clf_b: float = 0.0
    last_session_seen_epoch: float = 0.0
    last_session_camera_id: str = ""


@dataclass
class ReIDMatchResult:
    matched: bool
    person_id: Optional[str]
    display_name: str
    confidence: float
    method: str
    ignored_bystander: bool = False


class CrossingReIDMatcher:
    """Matches identities ONLY when a doorway crossing event occurs."""

    def __init__(
        self,
        config: ReIDConfig,
        custom_class_map: Optional[Dict[str, str]] = None,
    ) -> None:
        self.config = config
        self.custom_class_map = {k.lower(): v for k, v in (custom_class_map or {}).items()}
        self._face_detector = None
        self._face_recognizer = None
        self._reid_ort = None
        self._profiles: Dict[str, EnrolledProfile] = {}
        self._track_to_person: Dict[Tuple[str, int], Tuple[str, float]] = {}
        self._room1_recent_gallery: Dict[str, Tuple[np.ndarray, float, str]] = {}
        self._live_face_gallery: List[Tuple[str, np.ndarray]] = []
        self._pending_obs: Dict[Tuple[str, int], Dict[str, Any]] = {}
        self._last_app_refresh: Dict[Tuple[str, int], float] = {}
        self._active_pids_by_cam: Dict[str, Tuple[Set[str], float]] = {}
        self._active_owner_by_pid: Dict[str, Tuple[str, int, float, float]] = {}
        self._pid_lock_time: Dict[Tuple[str, int], float] = {}
        self._track_face_cache: Dict[Tuple[str, int], Tuple[float, float, float, float, float]] = {}
        self._bound_frame_count: Dict[Tuple[str, int], int] = {}
        self._track_face_mismatch: Dict[Tuple[str, int], int] = {}
        self._active_owner_is_face: Dict[str, bool] = {}
        self._next_anon_num = 1
        self._face_lock = threading.Lock()
        self._reid_lock = threading.Lock()
        self._live_state_lock = threading.RLock()
        self.identity_store: Optional[PersistentIdentityStore] = None

        self._load_optional_models()
        self._load_enrolled_profiles()
        if self.config.auto_enroll_from_live and self.config.live_registry_db_path:
            self.identity_store = PersistentIdentityStore(
                db_path=self.config.live_registry_db_path,
                crops_dir=self.config.live_crops_dir,
            )
            for rec in self.identity_store.list_records():
                self._sync_profile_from_record(rec)

    def _sync_profile_from_record(self, rec: PersistentIdentityRecord) -> None:
        self._profiles[rec.person_id] = EnrolledProfile(
            person_id=rec.person_id,
            display_name=rec.display_name,
            face_embeddings=list(rec.face_vectors),
            appearance_embeddings=list(rec.appearance_vectors),
            session_appearance=rec.appearance_vectors[-1] if rec.appearance_vectors else None,
        )

    def get_permanent_display_name(self, person_id: str) -> Optional[str]:
        if self.identity_store is not None:
            rec = self.identity_store.get_record(person_id)
            if rec is not None:
                return rec.display_name
        prof = self._profiles.get(person_id)
        return prof.display_name if prof is not None else None

    def close(self) -> None:
        if self.identity_store is not None:
            self.identity_store.close()

    def _load_optional_models(self) -> None:
        fd_path = Path(self.config.face_detector_onnx)
        fr_path = Path(self.config.face_recognizer_onnx)
        if fd_path.is_file() and fr_path.is_file() and hasattr(cv2, "FaceDetectorYN"):
            # Score >= 0.54 reduces back-of-head/table false face boxes on ceiling CCTV
            self._face_detector = cv2.FaceDetectorYN.create(str(fd_path), "", (320, 320), 0.54, 0.30, 5000)
            self._face_recognizer = cv2.FaceRecognizerSF.create(str(fr_path), "")

        reid_path = Path(self.config.appearance_reid_onnx)
        if reid_path.is_file():
            import onnxruntime as ort
            avail = ort.get_available_providers()
            # Keep DmlExecutionProvider exclusive to VexdetOnnxDetector (two DML sessions crash 0xC0000005)
            provs = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if provs == ["CPUExecutionProvider"]:
                opts.intra_op_num_threads = 4
            self._reid_ort = ort.InferenceSession(str(reid_path), sess_options=opts, providers=provs)

    def has_enrolled_profiles(self) -> bool:
        """Return True when target profiles (e.g., VIGU) are pre-enrolled."""
        return bool(self._profiles)

    def _load_enrolled_profiles(self) -> None:
        for pid, prof_cfg in self.config.enrolled_students.items():
            profile = EnrolledProfile(
                person_id=pid,
                display_name=prof_cfg.display_name,
                custom_class_label=prof_cfg.custom_class_label.lower(),
            )
            if prof_cfg.references_dir:
                ref_dir = Path(prof_cfg.references_dir)
                npz_path = ref_dir / "trained_profile.npz"
                loaded_npz = False
                if npz_path.is_file():
                    try:
                        with np.load(str(npz_path), allow_pickle=False) as data:
                            if "face_embeddings" in data:
                                profile.face_embeddings = [
                                    _l2_normalize(np.asarray(v, dtype=np.float32).flatten())
                                    for v in data["face_embeddings"]
                                ]
                            if "app_embeddings" in data and self._reid_ort is not None:
                                profile.appearance_embeddings = [
                                    _l2_normalize(np.asarray(v, dtype=np.float32).flatten())
                                    for v in data["app_embeddings"]
                                ]
                            if "face_w" in data and "face_b" in data:
                                profile.face_clf_w = np.asarray(data["face_w"], dtype=np.float32).flatten()
                                profile.face_clf_b = float(np.asarray(data["face_b"], dtype=np.float32).flatten()[0])
                            if "app_w" in data and "app_b" in data and self._reid_ort is not None:
                                profile.app_clf_w = np.asarray(data["app_w"], dtype=np.float32).flatten()
                                profile.app_clf_b = float(np.asarray(data["app_b"], dtype=np.float32).flatten()[0])
                            loaded_npz = bool(profile.face_embeddings or profile.appearance_embeddings)
                    except Exception:
                        loaded_npz = False
                if not loaded_npz and ref_dir.is_dir():
                    for img_file in sorted(ref_dir.iterdir()):
                        if img_file.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                            bgr = cv2.imread(str(img_file))
                            if bgr is not None:
                                self._add_reference_crop(profile, bgr)
                elif loaded_npz and self._reid_ort is None and ref_dir.is_dir():
                    for img_file in sorted(ref_dir.iterdir()):
                        if img_file.name.startswith("body_") and img_file.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                            bgr = cv2.imread(str(img_file))
                            if bgr is not None:
                                app_v = self.extract_appearance_embedding(bgr)
                                if app_v is not None:
                                    profile.appearance_embeddings.append(app_v)
            self._profiles[pid] = profile

    def register_student_reference(
        self,
        person_id: str,
        display_name: str,
        reference_bgr: np.ndarray,
        custom_class_label: str = "",
    ) -> None:
        """Enroll or append a reference image for a target student at runtime."""
        if person_id not in self._profiles:
            self._profiles[person_id] = EnrolledProfile(
                person_id=person_id,
                display_name=display_name,
                custom_class_label=custom_class_label.lower(),
            )
        self._add_reference_crop(self._profiles[person_id], reference_bgr)

    def _add_reference_crop(self, profile: EnrolledProfile, bgr: np.ndarray) -> None:
        face_vec = self.extract_face_embedding(bgr)
        if face_vec is not None:
            profile.face_embeddings.append(face_vec)
        app_vec = self.extract_appearance_embedding(bgr)
        if app_vec is not None:
            profile.appearance_embeddings.append(app_vec)

    def extract_face_embedding(self, crop_bgr: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if crop_bgr is None or crop_bgr.size == 0 or self._face_detector is None or self._face_recognizer is None:
            return None
        h, w = crop_bgr.shape[:2]
        if h < 32 or w < 32:
            return None
        work = cv2.resize(crop_bgr, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC) if min(h, w) < 180 else crop_bgr
        wh, ww = work.shape[:2]
        with self._face_lock:
            self._face_detector.setInputSize((ww, wh))
            _, faces = self._face_detector.detect(work)
            if faces is None or len(faces) == 0:
                return None
            best_face = max(faces, key=lambda row: float(row[-1]))
            aligned = self._face_recognizer.alignCrop(work, best_face)
            feat = self._face_recognizer.feature(aligned).flatten().astype(np.float32)
        return _l2_normalize(feat)

    def _identify_face_vector(
        self,
        face_vec: np.ndarray,
        det_score: float = 1.0,
    ) -> Tuple[Optional[str], str, float]:
        """Match a face vector against enrolled profiles first, then cross-camera live faces."""
        best_enrolled: Optional[Tuple[str, float]] = None
        for prof in self._profiles.values():
            if not prof.face_embeddings:
                continue
            sim = max(float(np.dot(face_vec, ref)) for ref in prof.face_embeddings)
            if best_enrolled is None or sim > best_enrolled[1]:
                best_enrolled = (prof.display_name, sim)

        if best_enrolled is not None and best_enrolled[1] >= self.config.face_match_threshold:
            return best_enrolled[0], best_enrolled[0], best_enrolled[1]

        best_idx = -1
        best_sim = 0.0
        for idx, (_, ref_vec) in enumerate(self._live_face_gallery):
            sim = float(np.dot(face_vec, ref_vec))
            if sim > best_sim:
                best_sim = sim
                best_idx = idx

        match_thresh = max(0.38, self.config.face_match_threshold)
        if best_idx >= 0 and best_sim >= match_thresh:
            face_name, old_vec = self._live_face_gallery[best_idx]
            if best_sim >= 0.48 and det_score >= 0.45:
                self._live_face_gallery[best_idx] = (face_name, _blend_ema(old_vec, face_vec, alpha=0.25))
            return None, face_name, best_sim

        if det_score < 0.45:
            return None, f"Face {det_score:.0%}", det_score

        face_name = f"Face {len(self._live_face_gallery) + 1}"
        if len(self._live_face_gallery) < 32:
            self._live_face_gallery.append((face_name, face_vec))
        return None, face_name, 1.0

    def _extract_face_in_box(
        self,
        frame_bgr: np.ndarray,
        box: Tuple[float, ...],
        embed_face: bool = True,
    ) -> Optional[Tuple[Tuple[float, float, float, float], float, Optional[np.ndarray]]]:
        """Detect and optionally embed the sharpest visible face strictly inside a person box."""
        if self._face_detector is None or frame_bgr is None or frame_bgr.size == 0:
            return None
        img_h, img_w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in box]
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        uy1 = max(0, int(round(y1)) - 4)
        ux1 = max(0, int(round(x1)))
        ux2 = min(img_w, int(round(x2)))
        uy2 = min(img_h, int(round(y1 + bh * 0.45)) + 4)
        crop = frame_bgr[uy1:uy2, ux1:ux2]
        if crop.size == 0 or crop.shape[0] < 24 or crop.shape[1] < 24:
            return None

        ch, cw = crop.shape[:2]
        anamorphic_x = 1.5 if (img_w == 960 and img_h == 1080) else 1.0
        up_scale = 2.0 if min(ch, cw) < 220 else 1.0
        scale_x = up_scale * anamorphic_x
        scale_y = up_scale
        target_cw = max(2, int(round(cw * scale_x)))
        target_ch = max(2, int(round(ch * scale_y)))
        work = (
            cv2.resize(crop, (target_cw, target_ch), interpolation=cv2.INTER_CUBIC)
            if (target_cw != cw or target_ch != ch)
            else crop
        )
        wh, ww = work.shape[:2]
        with self._face_lock:
            self._face_detector.setInputSize((ww, wh))
            _, faces = self._face_detector.detect(work)
            if faces is None or len(faces) == 0:
                return None
            best_face = max(faces, key=lambda row: float(row[-1]))
            det_score = float(best_face[-1])
            fx = ux1 + float(best_face[0]) / scale_x
            fy = uy1 + float(best_face[1]) / scale_y
            fw = float(best_face[2]) / scale_x
            fh = float(best_face[3]) / scale_y
            if fw < 10.0 or fh < 10.0:
                return None

            # Reject hair/shirt hallucinations using YuNet 5-landmark geometry and ROI contrast (skip 5-float mocks)
            if len(best_face) >= 14:
                if fw < 13.0 or fh < 15.0:
                    return None
                bx_f, by_f, bw_f, bh_f = float(best_face[0]), float(best_face[1]), float(best_face[2]), float(best_face[3])
                rx, ry, lx, ly, nx, ny = [float(v) for v in best_face[4:10]]
                if max(ry, ly) > by_f + 0.72 * bh_f or min(ry, ly) < by_f - 0.10 * bh_f:
                    return None
                eye_dx = abs(lx - rx)
                if eye_dx < 0.08 * bw_f or eye_dx > 0.88 * bw_f or abs(ly - ry) > 0.45 * bh_f:
                    return None
                if ny < min(ry, ly) - 0.08 * bh_f:
                    return None
                rx1 = max(0, int(round(bx_f)))
                ry1 = max(0, int(round(by_f)))
                rx2 = min(ww, int(round(bx_f + bw_f)))
                ry2 = min(wh, int(round(by_f + bh_f)))
                if rx2 <= rx1 + 4 or ry2 <= ry1 + 4:
                    return None
                face_roi = work[ry1:ry2, rx1:rx2]
                if float(np.std(face_roi)) < 10.0:
                    return None

            face_vec: Optional[np.ndarray] = None
            if embed_face and self._face_recognizer is not None:
                aligned = self._face_recognizer.alignCrop(work, best_face)
                feat = self._face_recognizer.feature(aligned).flatten().astype(np.float32)
                face_vec = _l2_normalize(feat)
        return (fx, fy, fx + fw, fy + fh), det_score, face_vec

    @staticmethod
    def _extract_person_crop(frame_bgr: np.ndarray, box: Tuple[float, ...]) -> Optional[np.ndarray]:
        img_h, img_w = frame_bgr.shape[:2]
        x1 = max(0, int(round(box[0])))
        y1 = max(0, int(round(box[1])))
        x2 = min(img_w, int(round(box[2])))
        y2 = min(img_h, int(round(box[3])))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        crop = frame_bgr[y1:y2, x1:x2]
        if img_w == 960 and img_h == 1080:
            crop = cv2.resize(
                crop,
                (max(2, int(round(crop.shape[1] * 1.5))), max(2, crop.shape[0])),
                interpolation=cv2.INTER_CUBIC,
            )
        return crop.copy()

    def detect_and_recognize_faces(
        self,
        frame_bgr: np.ndarray,
        person_boxes_labels: Sequence[Tuple[Tuple[float, ...], str]],
    ) -> Tuple[List[Tuple[Tuple[float, ...], str]], List[Tuple[Tuple[float, ...], str]]]:
        """Detect visible human faces strictly inside active person detections and identify them."""
        if (
            self._face_detector is None
            or not person_boxes_labels
            or frame_bgr is None
            or frame_bgr.size == 0
        ):
            return [], list(person_boxes_labels)

        face_boxes: List[Tuple[Tuple[float, ...], str]] = []
        updated_persons: List[Tuple[Tuple[float, ...], str]] = []

        for box, person_label in person_boxes_labels:
            found = self._extract_face_in_box(frame_bgr, box)
            if found is None:
                updated_persons.append((box, person_label))
                continue
            fbox, det_score, face_vec = found
            face_label = f"Face {det_score:.0%}"
            resolved_person_label = person_label
            if face_vec is not None:
                with self._face_lock:
                    enrolled_name, rec_label, sim = self._identify_face_vector(face_vec, det_score=det_score)
                if enrolled_name:
                    face_label = f"{enrolled_name} ({sim:.0%})"
                    resolved_person_label = enrolled_name
                else:
                    face_label = rec_label
            face_boxes.append((fbox, face_label))
            updated_persons.append((box, resolved_person_label))

        return face_boxes, updated_persons

    def _active_other_cam_set(self, camera_id: str, now: float) -> Set[str]:
        active: Set[str] = set()
        for other_cam, (pids_set, ts_val) in list(self._active_pids_by_cam.items()):
            if other_cam != camera_id and (now - ts_val) <= 2.5:
                active.update(pids_set)
        for pid, owner in list(self._active_owner_by_pid.items()):
            if owner[0] != camera_id and (now - owner[3]) <= 2.5:
                active.add(pid)
        return active

    def _evict_track_binding(self, tkey: Tuple[str, int]) -> None:
        self._track_to_person.pop(tkey, None)
        self._pid_lock_time.pop(tkey, None)
        self._bound_frame_count.pop(tkey, None)
        self._track_face_mismatch.pop(tkey, None)

    @staticmethod
    def _predict_clf_prob(
        vec: Optional[np.ndarray],
        weights: Optional[np.ndarray],
        bias: float,
    ) -> Optional[float]:
        if vec is None or weights is None or vec.shape != weights.shape:
            return None
        logit = float(np.clip(float(np.dot(vec, weights)) + bias, -20.0, 20.0))
        return float(1.0 / (1.0 + np.exp(-logit)))

    def _extract_faces_dedup(
        self,
        camera_id: str,
        frame_bgr: np.ndarray,
        tracked_objects: Sequence[TrackedObject],
        plan_by_tid: Dict[int, Tuple[Optional[str], bool, bool, int]],
    ) -> Dict[int, Optional[Tuple[Tuple[float, float, float, float], float, Optional[np.ndarray]]]]:
        """Extract/project per-track faces and deduplicate overlapping boxes claiming the same face."""
        per_track_face: Dict[int, Optional[Tuple[Tuple[float, float, float, float], float, Optional[np.ndarray]]]] = {}
        claimed_faces: List[Tuple[int, float, float, float]] = []
        for obj in tracked_objects:
            tkey = (camera_id, obj.track_id)
            box = tuple(float(v) for v in obj.box_xyxy)
            _, run_yunet, embed_face, _ = plan_by_tid[obj.track_id]
            ff: Optional[Tuple[Tuple[float, float, float, float], float, Optional[np.ndarray]]] = None
            if run_yunet:
                ff = self._extract_face_in_box(frame_bgr, box, embed_face=embed_face)
                if ff is not None:
                    fbox, det_score, _ = ff
                    bw = max(1.0, box[2] - box[0])
                    bh = max(1.0, box[3] - box[1])
                    self._track_face_cache[tkey] = (
                        (fbox[0] - box[0]) / bw,
                        (fbox[1] - box[1]) / bh,
                        (fbox[2] - box[0]) / bw,
                        (fbox[3] - box[1]) / bh,
                        det_score,
                    )
                else:
                    self._track_face_cache.pop(tkey, None)
            else:
                cached = self._track_face_cache.get(tkey)
                if cached is not None:
                    bw = max(1.0, box[2] - box[0])
                    bh = max(1.0, box[3] - box[1])
                    ff = (
                        (
                            box[0] + cached[0] * bw,
                            box[1] + cached[1] * bh,
                            box[0] + cached[2] * bw,
                            box[1] + cached[3] * bh,
                        ),
                        cached[4],
                        None,
                    )

            per_track_face[obj.track_id] = ff
            if ff is not None:
                fbox, _, _ = ff
                fcx = 0.5 * (fbox[0] + fbox[2])
                fcy = 0.5 * (fbox[1] + fbox[3])
                hx = 0.5 * (box[0] + box[2])
                hy = box[1] + 0.16 * max(1.0, box[3] - box[1])
                hdist = float(np.hypot(fcx - hx, fcy - hy))
                dup_owner: Optional[int] = None
                for i, (other_tid, ocx, ocy, odist) in enumerate(claimed_faces):
                    if np.hypot(fcx - ocx, fcy - ocy) < 28.0:
                        if hdist < odist:
                            per_track_face[other_tid] = None
                            claimed_faces[i] = (obj.track_id, fcx, fcy, hdist)
                        else:
                            per_track_face[obj.track_id] = None
                        dup_owner = other_tid
                        break
                if dup_owner is None:
                    claimed_faces.append((obj.track_id, fcx, fcy, hdist))
        return per_track_face

    @staticmethod
    def _compute_overlap_flags(tracked_objects: Sequence[TrackedObject]) -> Dict[int, bool]:
        """Flag tracks whose bounding boxes heavily overlap another person in the frame."""
        is_overlapped: Dict[int, bool] = {}
        for i, obj_a in enumerate(tracked_objects):
            ba = obj_a.box_xyxy
            area_a = max(1.0, float((ba[2] - ba[0]) * (ba[3] - ba[1])))
            ov = False
            for j, obj_b in enumerate(tracked_objects):
                if i == j:
                    continue
                bb = obj_b.box_xyxy
                ix1 = max(float(ba[0]), float(bb[0]))
                iy1 = max(float(ba[1]), float(bb[1]))
                ix2 = min(float(ba[2]), float(bb[2]))
                iy2 = min(float(ba[3]), float(bb[3]))
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    area_b = max(1.0, float((bb[2] - bb[0]) * (bb[3] - bb[1])))
                    iou = inter / max(1.0, area_a + area_b - inter)
                    if iou >= 0.22 or (inter / area_a) >= 0.35:
                        ov = True
                        break
            is_overlapped[obj_a.track_id] = ov
        return is_overlapped

    def _score_enrolled_live_candidate(
        self,
        profile: EnrolledProfile,
        face_vec: Optional[np.ndarray],
        face_score: float,
        app_vec: Optional[np.ndarray],
        camera_id: str,
        now_epoch: float,
        obs_count: int,
        face_hits: int = 1,
    ) -> Tuple[float, float, bool, str]:
        """Score an enrolled profile against a live track, returning (assign_score, conf, is_face, method)."""
        face_sim: Optional[float] = None
        if face_vec is not None and profile.face_embeddings:
            face_sim = _max_same_shape_cosine(face_vec, profile.face_embeddings)
        face_prob = self._predict_clf_prob(face_vec, profile.face_clf_w, profile.face_clf_b)

        # Reject appearance match immediately if a clear upright face contradicts this enrolled person
        app_enrolled_sim: Optional[float] = None
        if app_vec is not None and profile.appearance_embeddings:
            app_enrolled_sim = _max_same_shape_cosine(app_vec, profile.appearance_embeddings)
        app_session_sim: Optional[float] = None
        if (
            app_vec is not None
            and profile.session_appearance is not None
            and (now_epoch - profile.last_session_seen_epoch) <= 1800.0
            and app_vec.shape == profile.session_appearance.shape
        ):
            app_session_sim = float(np.dot(app_vec, profile.session_appearance))
        app_prob = self._predict_clf_prob(app_vec, profile.app_clf_w, profile.app_clf_b)

        best_app = max(
            [v for v in (app_enrolled_sim, app_session_sim) if v is not None],
            default=0.0,
        )

        if face_vec is not None and face_sim is not None:
            clear_frontal_contradiction = face_score >= 0.84 and face_sim < 0.26
            body_not_confirmed = (
                (app_prob is not None and app_prob < 0.12)
                or (app_prob is None and (app_enrolled_sim or 0.0) < 0.68)
            )
            moderate_contradiction = face_score >= 0.62 and face_sim < 0.32 and body_not_confirmed
            if clear_frontal_contradiction or moderate_contradiction:
                return 0.0, 0.0, False, "face_contradicted"

        # 1. Biometric Face Match (clothing-invariant, guarded against low-res/profile hallucinations)
        f_thresh = max(0.42, self.config.face_match_threshold)
        if face_sim is not None and face_score >= 0.62:
            strong_face = face_score >= 0.68 and face_sim >= 0.48
            body_corroborated = face_sim >= f_thresh and best_app >= 0.58
            multi_frame_face = face_score >= 0.64 and face_sim >= 0.45 and face_hits >= 2
            if strong_face or body_corroborated or multi_frame_face:
                return 1.0 + face_sim, float(face_sim), True, "enrolled_face"

        # 2. Multi-modal Hybrid Face + Body Match (handles tilted/partially occluded doorway faces)
        if face_sim is not None and face_score >= 0.60 and face_sim >= 0.36 and best_app >= 0.62:
            hyb = 0.55 * face_sim + 0.45 * best_app
            if hyb >= 0.52:
                return 0.9 + hyb, float(hyb), True, "enrolled_hybrid"

        # 3. Cross-camera departure handoff (within configured transition window)
        if (
            camera_id
            and profile.last_session_camera_id
            and profile.last_session_camera_id != camera_id
            and (now_epoch - profile.last_session_seen_epoch) <= self.config.cross_camera_window_seconds
            and best_app >= 0.64
            and (app_prob is None or app_prob >= 0.15 or (app_session_sim or 0.0) >= 0.72)
        ):
            return 0.6 + best_app, float(best_app), False, "cross_cam_handoff"

        # 4. Enrolled Multi-View Body (e.g. back/bent/seated view) or Session Clothing Continuity
        if app_enrolled_sim is not None:
            strong_clf = app_enrolled_sim >= 0.575 and app_prob is not None and app_prob >= 0.14
            strong_cos = app_enrolled_sim >= max(0.68, self.config.appearance_match_threshold) and (
                app_prob is None or app_prob >= 0.12
            )
            if (strong_clf or strong_cos) and (obs_count >= 2 or app_enrolled_sim >= 0.72):
                return 0.4 + app_enrolled_sim, float(app_enrolled_sim), False, "enrolled_body"

        if app_session_sim is not None and app_session_sim >= 0.80 and obs_count >= 2:
            return 0.35 + app_session_sim, float(app_session_sim), False, "session_body"

        return 0.0, 0.0, False, "unmatched"

    def recognize_enrolled_live_frame(
        self,
        camera_id: str,
        frame_bgr: np.ndarray,
        tracked_objects: Sequence[TrackedObject],
        timestamp_epoch: Optional[float] = None,
    ) -> Tuple[List[Tuple[Tuple[float, ...], str]], Dict[int, str]]:
        """Identify enrolled target people (e.g. VIGU) across both cameras; label everyone else cleanly."""
        if not self._profiles or frame_bgr is None or frame_bgr.size == 0:
            return [], {}

        now = time.time() if timestamp_epoch is None else float(timestamp_epoch)
        bystander_lbl = self.config.bystander_label or "Person"
        used_pids_in_cam: Set[str] = set()
        plan_by_tid: Dict[int, Tuple[Optional[str], bool, bool, int]] = {}

        with self._live_state_lock:
            for obj in tracked_objects:
                tkey = (camera_id, obj.track_id)
                bound = self._track_to_person.get(tkey)
                pid: Optional[str] = None
                if bound is not None:
                    pid = bound[0]
                    owner = self._active_owner_by_pid.get(pid)
                    if owner is not None and owner[0] != camera_id and (now - owner[3]) <= 2.5:
                        my_lock = self._pid_lock_time.get(tkey, now)
                        if owner[2] <= my_lock:
                            self._evict_track_binding(tkey)
                            pid = None
                        else:
                            self._active_owner_by_pid[pid] = (camera_id, obj.track_id, my_lock, now)
                    if pid is not None and pid in self._profiles:
                        if pid not in used_pids_in_cam:
                            used_pids_in_cam.add(pid)
                            self._active_owner_by_pid[pid] = (
                                camera_id,
                                obj.track_id,
                                self._pid_lock_time.get(tkey, now),
                                now,
                            )
                        else:
                            self._evict_track_binding(tkey)
                            pid = None
                    else:
                        pid = None

                if pid is not None:
                    bcount = self._bound_frame_count.get(tkey, 0) + 1
                    self._bound_frame_count[tkey] = bcount
                    embed_face = (bcount <= 4) or (bcount % 2 == 1)
                    plan_by_tid[obj.track_id] = (pid, embed_face, embed_face, bcount)
                else:
                    prev_obs = self._pending_obs.get(tkey)
                    obs_num = (int(prev_obs.get("obs_count", 0)) + 1) if prev_obs is not None else 1
                    self._pending_obs[tkey] = {
                        "obs_count": obs_num,
                        "app_vec": prev_obs.get("app_vec") if prev_obs is not None else None,
                        "face_hits_by_pid": dict(prev_obs.get("face_hits_by_pid", {})) if prev_obs is not None else {},
                        "last_epoch": now,
                    }
                    plan_by_tid[obj.track_id] = (None, True, True, obs_num)

            for opid, oinfo in list(self._active_owner_by_pid.items()):
                if oinfo[0] == camera_id and opid not in used_pids_in_cam:
                    self._active_owner_by_pid.pop(opid, None)
                    self._active_owner_is_face.pop(opid, None)
            self._active_pids_by_cam[camera_id] = (set(used_pids_in_cam), now)

        per_track_face = self._extract_faces_dedup(camera_id, frame_bgr, tracked_objects, plan_by_tid)
        is_overlapped = self._compute_overlap_flags(tracked_objects)

        per_track_app: Dict[int, Optional[np.ndarray]] = {}
        bound_app_budget = 1
        for obj in tracked_objects:
            tkey = (camera_id, obj.track_id)
            planned_pid, _, _, obs_seq = plan_by_tid[obj.track_id]
            box = tuple(float(v) for v in obj.box_xyxy)
            if planned_pid is not None:
                last_ref = self._last_app_refresh.get(tkey, 0.0)
                want_app = (
                    bound_app_budget > 0
                    and not is_overlapped.get(obj.track_id, False)
                    and (now - last_ref) >= 8.0
                )
                if want_app:
                    crop = self._extract_person_crop(frame_bgr, box)
                    app_v = self.extract_appearance_embedding(crop)
                    if app_v is not None:
                        self._last_app_refresh[tkey] = now
                        bound_app_budget -= 1
                    per_track_app[obj.track_id] = app_v
                else:
                    per_track_app[obj.track_id] = None
            else:
                pending = self._pending_obs.get(tkey, {})
                cached_app = pending.get("app_vec")
                run_app = self._reid_ort is None or obs_seq in (1, 4, 8, 14) or cached_app is None
                if run_app:
                    crop = self._extract_person_crop(frame_bgr, box)
                    if crop is None:
                        crop = obj.sharpest_crop_bgr
                    app_v = self.extract_appearance_embedding(crop)
                    if app_v is not None and tkey in self._pending_obs:
                        self._pending_obs[tkey]["app_vec"] = app_v
                    per_track_app[obj.track_id] = app_v if app_v is not None else cached_app
                else:
                    per_track_app[obj.track_id] = cached_app

        resolved_labels: Dict[int, str] = {}
        face_boxes: List[Tuple[Tuple[float, ...], str]] = []
        with self._live_state_lock:
            active_other_cam_pids = self._active_other_cam_set(camera_id, now)
            unbound_objs: List[TrackedObject] = []

            for obj in tracked_objects:
                tkey = (camera_id, obj.track_id)
                bound = self._track_to_person.get(tkey)
                if bound is None:
                    unbound_objs.append(obj)
                    continue
                pid = bound[0]
                if pid in active_other_cam_pids:
                    owner = self._active_owner_by_pid.get(pid)
                    if owner is not None and owner[0] != camera_id and owner[2] <= self._pid_lock_time.get(tkey, now):
                        self._evict_track_binding(tkey)
                        used_pids_in_cam.discard(pid)
                        unbound_objs.append(obj)
                        continue
                prof = self._profiles.get(pid)
                if prof is None:
                    self._evict_track_binding(tkey)
                    unbound_objs.append(obj)
                    continue

                ff = per_track_face.get(obj.track_id)
                fbox = ff[0] if ff else None
                det_score = ff[1] if ff else 0.0
                face_vec = ff[2] if ff else None
                app_v = per_track_app.get(obj.track_id)
                fsim_check: Optional[float] = None
                if face_vec is not None and prof.face_embeddings and det_score >= 0.58:
                    fsim_check = _max_same_shape_cosine(face_vec, prof.face_embeddings)
                    if fsim_check is not None and fsim_check < 0.28:
                        if det_score < 0.84 and det_score >= 0.62 and app_v is None:
                            app_v = self.extract_appearance_embedding(self._extract_person_crop(frame_bgr, tuple(float(v) for v in obj.box_xyxy)))
                        app_prob_check = self._predict_clf_prob(app_v, prof.app_clf_w, prof.app_clf_b)
                        app_ok = (
                            app_v is not None
                            and (
                                (app_prob_check is not None and app_prob_check >= 0.14)
                                or (_max_same_shape_cosine(app_v, prof.appearance_embeddings) or 0.0) >= 0.68
                            )
                        )
                        if det_score >= 0.84 or (det_score >= 0.62 and not app_ok):
                            mm = self._track_face_mismatch.get(tkey, 0) + 1
                            self._track_face_mismatch[tkey] = mm
                            if mm >= 2:
                                self._evict_track_binding(tkey)
                                used_pids_in_cam.discard(pid)
                                unbound_objs.append(obj)
                                continue
                    elif fsim_check is not None and fsim_check >= 0.34:
                        self._track_face_mismatch[tkey] = 0

                prof.last_session_seen_epoch = now
                prof.last_session_camera_id = camera_id
                if (
                    app_v is not None
                    and not is_overlapped.get(obj.track_id, False)
                    and fsim_check is not None
                    and fsim_check >= self.config.face_match_threshold
                ):
                    prof.session_appearance = _blend_ema(prof.session_appearance, app_v, alpha=0.30)
                    self._active_owner_is_face[pid] = True

                resolved_labels[obj.track_id] = prof.display_name
                if fbox is not None:
                    face_boxes.append((fbox, prof.display_name))

            # 1-to-1 Hungarian matching across unbound tracks vs available enrolled profiles
            cand_pids = [p for p in self._profiles if p not in used_pids_in_cam]
            if unbound_objs and cand_pids:
                score_mat = np.zeros((len(unbound_objs), len(cand_pids)), dtype=np.float32)
                cand_meta: Dict[Tuple[int, int], Tuple[float, bool, str]] = {}
                for r, obj in enumerate(unbound_objs):
                    tkey = (camera_id, obj.track_id)
                    ff = per_track_face.get(obj.track_id)
                    det_score = ff[1] if ff else 0.0
                    face_vec = ff[2] if (ff and det_score >= 0.58) else None
                    app_v = per_track_app.get(obj.track_id)
                    pend_entry = self._pending_obs.get(tkey, {})
                    obs_count = int(pend_entry.get("obs_count", 1))
                    hits_map = pend_entry.setdefault("face_hits_by_pid", {})
                    for c, pid in enumerate(cand_pids):
                        prof = self._profiles[pid]
                        cur_hits = int(hits_map.get(pid, 0))
                        if face_vec is not None and prof.face_embeddings:
                            fsim_live = _max_same_shape_cosine(face_vec, prof.face_embeddings)
                            if fsim_live is not None and fsim_live >= max(0.42, self.config.face_match_threshold):
                                cur_hits += 1
                            elif fsim_live is not None and fsim_live < 0.34:
                                cur_hits = 0
                            hits_map[pid] = cur_hits
                        assign_sc, conf, is_face, method = self._score_enrolled_live_candidate(
                            profile=prof,
                            face_vec=face_vec,
                            face_score=det_score,
                            app_vec=app_v,
                            camera_id=camera_id,
                            now_epoch=now,
                            obs_count=obs_count,
                            face_hits=max(1, cur_hits) if cur_hits > 0 else 0,
                        )
                        # Block simultaneous duplicates on other camera unless verified biometric face supersedes non-face owner
                        if pid in active_other_cam_pids:
                            other_is_face = self._active_owner_is_face.get(pid, False)
                            if not (is_face and conf >= 0.48 and not other_is_face):
                                assign_sc = 0.0
                        score_mat[r, c] = assign_sc
                        cand_meta[(r, c)] = (conf, is_face, method)

                row_ind, col_ind = linear_sum_assignment(-score_mat)
                for r, c in zip(row_ind, col_ind):
                    if float(score_mat[r, c]) <= 0.0:
                        continue
                    obj = unbound_objs[r]
                    pid = cand_pids[c]
                    conf, is_face, _ = cand_meta[(r, c)]
                    tkey = (camera_id, obj.track_id)

                    # If overtaking an older non-face lock on the other camera, evict the stale remote binding
                    prev_owner = self._active_owner_by_pid.get(pid)
                    if prev_owner is not None and prev_owner[0] != camera_id:
                        self._evict_track_binding((prev_owner[0], prev_owner[1]))

                    prof = self._profiles[pid]
                    self._track_to_person[tkey] = (pid, conf)
                    self._pid_lock_time[tkey] = now
                    self._bound_frame_count[tkey] = 1
                    self._last_app_refresh[tkey] = now
                    self._active_owner_by_pid[pid] = (camera_id, obj.track_id, now, now)
                    self._active_owner_is_face[pid] = is_face
                    used_pids_in_cam.add(pid)
                    self._pending_obs.pop(tkey, None)

                    prof.last_session_seen_epoch = now
                    prof.last_session_camera_id = camera_id
                    app_v = per_track_app.get(obj.track_id)
                    if app_v is not None and is_face and not is_overlapped.get(obj.track_id, False):
                        prof.session_appearance = _blend_ema(prof.session_appearance, app_v, alpha=0.35)

                    resolved_labels[obj.track_id] = prof.display_name
                    ff = per_track_face.get(obj.track_id)
                    if ff is not None:
                        face_boxes.append((ff[0], prof.display_name))

            for obj in tracked_objects:
                if obj.track_id not in resolved_labels:
                    resolved_labels[obj.track_id] = bystander_lbl

            for opid, oinfo in list(self._active_owner_by_pid.items()):
                if oinfo[0] == camera_id and opid not in used_pids_in_cam:
                    self._active_owner_by_pid.pop(opid, None)
                    self._active_owner_is_face.pop(opid, None)
            self._active_pids_by_cam[camera_id] = (set(used_pids_in_cam), now)

            if len(self._pending_obs) > 256:
                stale = [k for k, v in self._pending_obs.items() if (now - float(v.get("last_epoch", 0.0))) > 30.0]
                for k in stale:
                    self._pending_obs.pop(k, None)

        return face_boxes, resolved_labels

    def recognize_and_train_live_frame(
        self,
        camera_id: str,
        frame_bgr: np.ndarray,
        tracked_objects: Sequence[TrackedObject],
        timestamp_epoch: Optional[float] = None,
    ) -> Tuple[List[Tuple[Tuple[float, ...], str]], Dict[int, str]]:
        """Identify active tracks against persistent Person A/B/C registry and continuously train."""
        if self.identity_store is None or frame_bgr is None or frame_bgr.size == 0:
            return [], {}

        now = time.time() if timestamp_epoch is None else float(timestamp_epoch)
        live_face_thresh = max(0.52, self.config.face_match_threshold + 0.10)
        app_thresh = 0.84 if self._reid_ort is not None else max(0.74, self.config.appearance_match_threshold + 0.08)
        handoff_thresh = 0.64 if self._reid_ort is not None else 0.70
        handoff_window = 12.0

        used_pids_in_cam: Set[str] = set()
        plan_by_tid: Dict[int, Tuple[Optional[str], bool, bool, int]] = {}

        with self._live_state_lock:
            # 1. Reserve locked identities for this camera and resolve any cross-camera collision first
            for obj in tracked_objects:
                tkey = (camera_id, obj.track_id)
                bound = self._track_to_person.get(tkey)
                pid: Optional[str] = None
                if bound is not None:
                    pid = bound[0]
                    owner = self._active_owner_by_pid.get(pid)
                    if owner is not None and owner[0] != camera_id and (now - owner[3]) <= 2.5:
                        my_lock = self._pid_lock_time.get(tkey, now)
                        if owner[2] <= my_lock:
                            self._evict_track_binding(tkey)
                            pid = None
                        else:
                            self._active_owner_by_pid[pid] = (camera_id, obj.track_id, my_lock, now)
                    if pid is not None:
                        if pid not in used_pids_in_cam:
                            used_pids_in_cam.add(pid)
                            self._active_owner_by_pid[pid] = (
                                camera_id,
                                obj.track_id,
                                self._pid_lock_time.get(tkey, now),
                                now,
                            )
                        else:
                            # Two simultaneous boxes in the same camera cannot hold the same identity
                            self._evict_track_binding(tkey)
                            pid = None

                if pid is not None:
                    bcount = self._bound_frame_count.get(tkey, 0) + 1
                    self._bound_frame_count[tkey] = bcount
                    rec = self.identity_store.get_record(pid)
                    embed_face = (
                        (rec is not None and not rec.face_vectors and (bcount % 4 == 1))
                        or (rec is not None and len(rec.face_vectors) < 5 and (bcount % 6 == 1))
                        or (bcount % 30 == 0)
                    )
                    run_yunet = embed_face or (bcount % 3 == 1)
                    plan_by_tid[obj.track_id] = (pid, run_yunet, embed_face, bcount)
                else:
                    pending_prev = self._pending_obs.get(tkey)
                    next_obs_num = (int(pending_prev["obs_count"]) + 1) if pending_prev is not None else 1
                    run_yunet = True
                    plan_by_tid[obj.track_id] = (None, run_yunet, True, next_obs_num)

            # Release global ownership immediately when a person leaves this camera's frame
            for opid, oinfo in list(self._active_owner_by_pid.items()):
                if oinfo[0] == camera_id and opid not in used_pids_in_cam:
                    self._active_owner_by_pid.pop(opid, None)
            self._active_pids_by_cam[camera_id] = (set(used_pids_in_cam), now)

        # 2. Extract / project faces and deduplicate overlapping person boxes claiming the same face
        per_track_face = self._extract_faces_dedup(camera_id, frame_bgr, tracked_objects, plan_by_tid)

        # 3. Extract OSNet-AIN appearance embeddings outside the identity-map lock, throttled for low latency
        is_overlapped = self._compute_overlap_flags(tracked_objects)

        per_track_app: Dict[int, Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]] = {}
        bound_app_budget = 1
        for obj in tracked_objects:
            tkey = (camera_id, obj.track_id)
            box = tuple(float(v) for v in obj.box_xyxy)
            planned_pid, _, _, obs_seq = plan_by_tid[obj.track_id]
            found_face = per_track_face.get(obj.track_id)
            face_vec = found_face[2] if found_face else None

            if planned_pid is not None:
                rec = self.identity_store.get_record(planned_pid)
                last_refresh = self._last_app_refresh.get(tkey, 0.0)
                has_apps = rec is not None and len(rec.appearance_vectors) > 0
                if is_overlapped.get(obj.track_id, False) and has_apps:
                    want_app = False
                else:
                    want_app = (
                        (rec is not None and len(rec.appearance_vectors) < 2 and (now - last_refresh) >= 4.0)
                        or (now - last_refresh) >= 16.0
                    )
                need_app = want_app and bound_app_budget > 0
                crop = self._extract_person_crop(frame_bgr, box) if (face_vec is not None or need_app) else None
                app_vec = self.extract_appearance_embedding(crop) if (need_app and crop is not None) else None
                if app_vec is not None:
                    self._last_app_refresh[tkey] = now
                    bound_app_budget -= 1
                per_track_app[obj.track_id] = (app_vec, crop, crop)
            else:
                crop = obj.sharpest_crop_bgr if obj.sharpest_crop_bgr is not None else self._extract_person_crop(frame_bgr, box)
                live_crop = self._extract_person_crop(frame_bgr, box)
                pending_prev = self._pending_obs.get(tkey)
                has_cached_app = pending_prev is not None and pending_prev.get("app_vec") is not None
                run_app = (
                    self._reid_ort is None
                    or obs_seq in (1, 5, 10)
                    or not has_cached_app
                )
                app_vec = (
                    self.extract_appearance_embedding(live_crop if live_crop is not None else crop)
                    if run_app
                    else pending_prev.get("app_vec")
                )
                per_track_app[obj.track_id] = (app_vec, live_crop, crop)

        # 4. Atomic match, conflict prevention, and enrollment under _live_state_lock
        resolved_labels: Dict[int, str] = {}
        face_boxes: List[Tuple[Tuple[float, ...], str]] = []
        with self._live_state_lock:
            active_other_cam_pids = self._active_other_cam_set(camera_id, now)

            for obj in tracked_objects:
                tkey = (camera_id, obj.track_id)
                found_face = per_track_face.get(obj.track_id)
                fbox = found_face[0] if found_face else None
                det_score = found_face[1] if found_face else 0.0
                face_vec = found_face[2] if found_face else None
                app_vec, live_crop, crop = per_track_app[obj.track_id]
                match_face_vec = face_vec if (face_vec is not None and det_score >= 0.56) else None

                bound = self._track_to_person.get(tkey)
                if bound is not None:
                    pid = bound[0]
                    # Re-check if another camera took ownership while features were extracted
                    if pid in active_other_cam_pids:
                        owner = self._active_owner_by_pid.get(pid)
                        if owner is not None and owner[0] != camera_id and owner[2] <= self._pid_lock_time.get(tkey, now):
                            self._evict_track_binding(tkey)
                            used_pids_in_cam.discard(pid)
                            bound = None

                if bound is not None:
                    pid = bound[0]
                    rec = self.identity_store.get_record(pid)
                    # Self-heal if tracker swapped ID onto a clearly different face
                    if (
                        rec is not None
                        and rec.face_vectors
                        and face_vec is not None
                        and det_score >= 0.62
                    ):
                        fsim_check = _max_same_shape_cosine(face_vec, rec.face_vectors)
                        if fsim_check is not None and fsim_check < 0.28:
                            mm = self._track_face_mismatch.get(tkey, 0) + 1
                            self._track_face_mismatch[tkey] = mm
                            if mm >= 2:
                                self._evict_track_binding(tkey)
                                used_pids_in_cam.discard(pid)
                                continue
                            resolved_labels[obj.track_id] = rec.display_name
                            if fbox is not None:
                                face_boxes.append((fbox, rec.display_name))
                            continue
                        elif fsim_check is not None and fsim_check >= 0.34:
                            self._track_face_mismatch[tkey] = 0

                    # If this track was body-only and now reveals a clear face matching an existing person, rebind cleanly
                    if (
                        match_face_vec is not None
                        and det_score >= 0.58
                        and rec is not None
                        and not rec.face_vectors
                    ):
                        face_pid, face_sim, _ = self.identity_store.match_best(
                            face_vec=match_face_vec,
                            app_vec=None,
                            excluded_person_ids=used_pids_in_cam - {pid},
                            active_other_cam_pids=active_other_cam_pids,
                            face_threshold=live_face_thresh,
                            handoff_window_seconds=handoff_window,
                            now_epoch=now,
                            camera_id=camera_id,
                        )
                        if face_pid is not None and face_pid != pid:
                            used_pids_in_cam.discard(pid)
                            pid = face_pid
                            lock_now = self._pid_lock_time.get(tkey, now)
                            self._track_to_person[tkey] = (pid, face_sim)
                            self._active_owner_by_pid[pid] = (camera_id, obj.track_id, lock_now, now)
                            used_pids_in_cam.add(pid)
                            rec = self.identity_store.get_record(pid)

                    disp = rec.display_name if rec is not None else (self.get_permanent_display_name(pid) or f"Person {pid}")
                    resolved_labels[obj.track_id] = disp

                    if face_vec is not None or app_vec is not None:
                        self.identity_store.record_observation(
                            person_id=pid,
                            face_vec=face_vec,
                            face_score=det_score,
                            allow_face_save=(det_score >= 0.58),
                            app_vec=app_vec,
                            crop_bgr=crop,
                            camera_id=camera_id,
                            now_epoch=now,
                        )
                        updated_rec = self.identity_store.get_record(pid)
                        if updated_rec is not None:
                            self._sync_profile_from_record(updated_rec)

                    if fbox is not None:
                        face_boxes.append((fbox, disp))
                    continue

                matched_pid, sim, method = self.identity_store.match_best(
                    face_vec=match_face_vec,
                    app_vec=app_vec,
                    excluded_person_ids=used_pids_in_cam,
                    active_other_cam_pids=active_other_cam_pids,
                    face_threshold=live_face_thresh,
                    appearance_threshold=app_thresh,
                    handoff_appearance_threshold=handoff_thresh,
                    handoff_window_seconds=handoff_window,
                    now_epoch=now,
                    camera_id=camera_id,
                )
                if matched_pid is not None:
                    self._track_to_person[tkey] = (matched_pid, sim)
                    self._pid_lock_time[tkey] = now
                    self._bound_frame_count[tkey] = 1
                    self._last_app_refresh[tkey] = now
                    self._active_owner_by_pid[matched_pid] = (camera_id, obj.track_id, now, now)
                    used_pids_in_cam.add(matched_pid)
                    self._pending_obs.pop(tkey, None)
                    existing_rec = self.identity_store.get_record(matched_pid)
                    allow_f_save = (
                        det_score >= 0.58
                        and (
                            method in ("live_face", "hybrid_face_app")
                            or (existing_rec is not None and not existing_rec.face_vectors)
                        )
                    )
                    self.identity_store.record_observation(
                        person_id=matched_pid,
                        face_vec=face_vec,
                        face_score=det_score,
                        allow_face_save=allow_f_save,
                        app_vec=app_vec,
                        crop_bgr=live_crop if live_crop is not None else crop,
                        camera_id=camera_id,
                        now_epoch=now,
                    )
                    rec = self.identity_store.get_record(matched_pid)
                    if rec is not None:
                        self._sync_profile_from_record(rec)
                    disp = rec.display_name if rec is not None else matched_pid
                    resolved_labels[obj.track_id] = disp
                    if fbox is not None:
                        face_boxes.append((fbox, disp))
                    continue

                # Buffer observations briefly before assigning a new permanent Person A/B/C label
                pending = self._pending_obs.get(tkey)
                if pending is None:
                    pending = {
                        "obs_count": 0,
                        "face_hits": 0,
                        "best_face_vec": None,
                        "best_face_score": 0.0,
                        "best_crop": None,
                        "app_vec": None,
                        "last_epoch": now,
                    }
                    self._pending_obs[tkey] = pending

                pending["obs_count"] += 1
                pending["last_epoch"] = now
                if app_vec is not None:
                    pending["app_vec"] = app_vec
                if live_crop is not None:
                    pending["best_crop"] = live_crop
                elif pending["best_crop"] is None and crop is not None:
                    pending["best_crop"] = crop
                if face_vec is not None and det_score >= 0.58:
                    pending["face_hits"] += 1
                    if det_score > float(pending["best_face_score"]):
                        pending["best_face_score"] = det_score
                        pending["best_face_vec"] = face_vec

                should_enroll = (
                    (pending["face_hits"] >= 1 and float(pending["best_face_score"]) >= 0.68)
                    or (pending["face_hits"] >= 2 and float(pending["best_face_score"]) >= 0.58)
                    or (pending["obs_count"] >= 10 and float(obj.confidence) >= 0.35)
                    or (pending["obs_count"] >= 14)
                )
                if should_enroll:
                    recheck_pid, recheck_sim, _ = self.identity_store.match_best(
                        face_vec=pending["best_face_vec"],
                        app_vec=pending["app_vec"],
                        excluded_person_ids=used_pids_in_cam,
                        active_other_cam_pids=active_other_cam_pids,
                        face_threshold=live_face_thresh,
                        appearance_threshold=app_thresh,
                        handoff_appearance_threshold=handoff_thresh,
                        handoff_window_seconds=handoff_window,
                        now_epoch=now,
                        camera_id=camera_id,
                    )
                    if recheck_pid is not None:
                        self._track_to_person[tkey] = (recheck_pid, recheck_sim)
                        self._pid_lock_time[tkey] = now
                        self._bound_frame_count[tkey] = 1
                        self._last_app_refresh[tkey] = now
                        self._active_owner_by_pid[recheck_pid] = (camera_id, obj.track_id, now, now)
                        used_pids_in_cam.add(recheck_pid)
                        self._pending_obs.pop(tkey, None)
                        rec = self.identity_store.get_record(recheck_pid)
                    else:
                        rec = self.identity_store.enroll_new(
                            face_vec=pending["best_face_vec"],
                            app_vec=pending["app_vec"],
                            crop_bgr=pending["best_crop"],
                            face_score=float(pending["best_face_score"]),
                            camera_id=camera_id,
                            now_epoch=now,
                        )
                        self._track_to_person[tkey] = (rec.person_id, 1.0)
                        self._pid_lock_time[tkey] = now
                        self._bound_frame_count[tkey] = 1
                        self._last_app_refresh[tkey] = now
                        self._active_owner_by_pid[rec.person_id] = (camera_id, obj.track_id, now, now)
                        used_pids_in_cam.add(rec.person_id)
                        self._pending_obs.pop(tkey, None)
                    if rec is not None:
                        self._sync_profile_from_record(rec)
                        resolved_labels[obj.track_id] = rec.display_name
                        if fbox is not None:
                            face_boxes.append((fbox, rec.display_name))
                elif fbox is not None:
                    face_boxes.append((fbox, f"Learning {det_score:.0%}"))

            for opid, oinfo in list(self._active_owner_by_pid.items()):
                if oinfo[0] == camera_id and opid not in used_pids_in_cam:
                    self._active_owner_by_pid.pop(opid, None)
            self._active_pids_by_cam[camera_id] = (set(used_pids_in_cam), now)

            if len(self._pending_obs) > 256:
                stale = [k for k, v in self._pending_obs.items() if (now - float(v.get("last_epoch", 0.0))) > 30.0]
                for k in stale:
                    self._pending_obs.pop(k, None)
            if len(self._track_face_cache) > 512:
                active_keys = {(camera_id, obj.track_id) for obj in tracked_objects}
                for k in list(self._track_face_cache.keys()):
                    if k[0] == camera_id and k not in active_keys:
                        self._track_face_cache.pop(k, None)

        return face_boxes, resolved_labels

    def extract_appearance_embedding(self, crop_bgr: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """Extract L2-normalized upper/mid/lower HSV+BGR spatial appearance embedding."""
        if crop_bgr is None or crop_bgr.size == 0:
            return None

        if self._reid_ort is not None:
            resized = cv2.resize(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB), (128, 256))
            arr = (resized.astype(np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
            nchw = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)
            inp_name = self._reid_ort.get_inputs()[0].name
            with self._reid_lock:
                vec = self._reid_ort.run(None, {inp_name: nchw})[0].flatten().astype(np.float32)
            return _l2_normalize(vec)

        # Zero-dependency fallback: central crop ignoring edge background + 3 vertical bands
        resized = cv2.resize(crop_bgr, (64, 128), interpolation=cv2.INTER_AREA)
        center = resized[:, 10:54, :]
        hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
        parts_hsv = [hsv[0:36, :], hsv[36:82, :], hsv[82:128, :]]
        parts_bgr = [center[0:36, :], center[36:82, :], center[82:128, :]]
        feats: List[np.ndarray] = []
        for h_band, b_band in zip(parts_hsv, parts_bgr):
            # Mask out low-saturation neutral gray background pixels when present
            fg_mask = cv2.inRange(h_band, np.array([0, 25, 20]), np.array([180, 255, 255]))
            use_mask = fg_mask if int(np.count_nonzero(fg_mask)) >= 20 else None
            hs_hist = cv2.calcHist([h_band], [0, 1], use_mask, [18, 4], [0, 180, 25, 256]).flatten()
            hs_hist = _l2_normalize(hs_hist)
            mean_bgr = cv2.mean(b_band, mask=use_mask)[:3]
            bgr_norm = _l2_normalize(np.asarray(mean_bgr, dtype=np.float32))
            feats.append(hs_hist * 0.75)
            feats.append(bgr_norm * 0.25)
        vec = np.concatenate(feats).astype(np.float32)
        return _l2_normalize(vec)

    def match_crossing(
        self,
        camera_id: str,
        tracked_object: TrackedObject,
        direction: str,
        timestamp_epoch: float,
    ) -> ReIDMatchResult:
        """Identify a person when a LineZone crossing event fires."""
        cache_key = (camera_id, tracked_object.track_id)
        crop = tracked_object.sharpest_crop_bgr
        app_vec = self.extract_appearance_embedding(crop)
        face_vec = self.extract_face_embedding(crop)
        cname_lower = tracked_object.class_name.lower()

        # Reuse track-locked identity if already verified for this track
        if cache_key in self._track_to_person:
            pid, cached_conf = self._track_to_person[cache_key]
            prof = self._profiles.get(pid)
            display = self.get_permanent_display_name(pid) or f"Person {pid}"
            if self.identity_store is not None:
                self.identity_store.record_observation(
                    person_id=pid,
                    face_vec=None,
                    face_score=0.0,
                    allow_face_save=False,
                    app_vec=app_vec,
                    crop_bgr=crop,
                    camera_id=camera_id,
                    now_epoch=timestamp_epoch,
                )
            elif app_vec is not None and prof is not None:
                prof.session_appearance = _blend_ema(prof.session_appearance, app_vec)
            if camera_id == "cam_1" and app_vec is not None:
                self._room1_recent_gallery[pid] = (app_vec, timestamp_epoch, display)
            return ReIDMatchResult(
                matched=True,
                person_id=pid,
                display_name=display,
                confidence=cached_conf,
                method="track_lock",
            )

        # Persistent Live Self-Trained Registry (Person A, Person B, ...) when enabled
        if self.identity_store is not None and not self.config.strict_target_mode:
            active_other = set()
            for other_cam, (pids_set, ts_val) in list(self._active_pids_by_cam.items()):
                if other_cam != camera_id and (timestamp_epoch - ts_val) <= 2.0:
                    active_other.update(pids_set)
            matched_pid, sim, method = self.identity_store.match_best(
                face_vec=face_vec,
                app_vec=app_vec,
                active_other_cam_pids=active_other,
                face_threshold=self.config.face_match_threshold,
                appearance_threshold=0.76 if self._reid_ort is not None else max(0.74, self.config.appearance_match_threshold + 0.08),
                handoff_appearance_threshold=0.45 if self._reid_ort is not None else 0.70,
                now_epoch=timestamp_epoch,
                camera_id=camera_id,
            )
            if matched_pid is not None:
                rec = self.identity_store.get_record(matched_pid)
                self.identity_store.record_observation(
                    person_id=matched_pid,
                    face_vec=None,
                    face_score=0.0,
                    allow_face_save=False,
                    app_vec=app_vec,
                    crop_bgr=crop,
                    camera_id=camera_id,
                    now_epoch=timestamp_epoch,
                )
            else:
                rec = self.identity_store.enroll_new(
                    face_vec=None,
                    app_vec=app_vec,
                    crop_bgr=crop,
                    face_score=0.0,
                    camera_id=camera_id,
                    now_epoch=timestamp_epoch,
                )
                sim = 1.0
                method = "live_auto_enroll"
            if rec is not None:
                self._sync_profile_from_record(rec)
                self._track_to_person[cache_key] = (rec.person_id, sim)
                return ReIDMatchResult(
                    matched=True,
                    person_id=rec.person_id,
                    display_name=rec.display_name,
                    confidence=sim,
                    method=method,
                )

        # Strict 2-Student Target Mode (Option 1 + Option 2 hybrid)
        if self.config.strict_target_mode and self._profiles:
            result = self._match_against_enrolled(
                tracked_object=tracked_object,
                cname_lower=cname_lower,
                face_vec=face_vec,
                app_vec=app_vec,
            )
            if result.matched and result.person_id and result.person_id != "UNKNOWN_TRACK":
                self._track_to_person[cache_key] = (result.person_id, result.confidence)
                prof = self._profiles.get(result.person_id)
                if prof is not None and app_vec is not None:
                    prof.session_appearance = _blend_ema(prof.session_appearance, app_vec)
                if camera_id == "cam_1" and app_vec is not None:
                    self._room1_recent_gallery[result.person_id] = (app_vec, timestamp_epoch, result.display_name)
            return result

        # General Multi-Person Mode (strict_target_mode=False)
        if camera_id == "cam_2":
            best_pid, best_score, best_display = self._match_recent_room1(app_vec, timestamp_epoch)
            if best_pid is not None and best_score >= self.config.appearance_match_threshold:
                self._track_to_person[cache_key] = (best_pid, best_score)
                return ReIDMatchResult(
                    matched=True,
                    person_id=best_pid,
                    display_name=best_display,
                    confidence=best_score,
                    method="cross_camera_appearance",
                )
            return ReIDMatchResult(
                matched=True,
                person_id="UNKNOWN_TRACK",
                display_name="Unknown Person",
                confidence=best_score,
                method="unknown_fallback",
            )

        # cam_1 in general mode: match existing session gallery or assign new track ID
        best_pid, best_score, best_display = self._match_recent_room1(app_vec, timestamp_epoch)
        if best_pid is not None and best_score >= self.config.appearance_match_threshold:
            self._track_to_person[cache_key] = (best_pid, best_score)
            if app_vec is not None:
                self._room1_recent_gallery[best_pid] = (app_vec, timestamp_epoch, best_display)
            return ReIDMatchResult(
                matched=True,
                person_id=best_pid,
                display_name=best_display,
                confidence=best_score,
                method="appearance_gallery",
            )

        new_pid = f"P{self._next_anon_num:03d}"
        self._next_anon_num += 1
        display = f"Person {new_pid}"
        self._track_to_person[cache_key] = (new_pid, float(tracked_object.confidence))
        if app_vec is not None:
            self._room1_recent_gallery[new_pid] = (app_vec, timestamp_epoch, display)
        return ReIDMatchResult(
            matched=True,
            person_id=new_pid,
            display_name=display,
            confidence=float(tracked_object.confidence),
            method="new_session_id",
        )

    def match_frame_batch(self, tracked_objects: List[TrackedObject]) -> Dict[int, ReIDMatchResult]:
        """1-to-1 Hungarian assignment of candidate tracks to enrolled target students (never duplicates)."""
        if not tracked_objects or not self._profiles:
            return {}

        pids = list(self._profiles.keys())
        score_mat = np.zeros((len(tracked_objects), len(pids)), dtype=np.float32)

        for r, obj in enumerate(tracked_objects):
            crop = obj.sharpest_crop_bgr
            face_vec = self.extract_face_embedding(crop)
            app_vec = self.extract_appearance_embedding(crop)
            cname_lower = obj.class_name.lower()
            for c, pid in enumerate(pids):
                score_mat[r, c] = self._score_candidate(
                    self._profiles[pid], cname_lower, float(obj.confidence), face_vec, app_vec
                )

        row_ind, col_ind = linear_sum_assignment(-score_mat)
        assigned: Dict[int, ReIDMatchResult] = {}
        for r, c in zip(row_ind, col_ind):
            score = float(score_mat[r, c])
            row_scores = sorted([float(x) for x in score_mat[r]], reverse=True)
            margin = (row_scores[0] - row_scores[1]) if len(row_scores) > 1 else row_scores[0]
            obj = tracked_objects[r]
            pid = pids[c]
            prof = self._profiles[pid]
            if score >= self.config.combined_match_threshold and (
                len(pids) == 1 or margin >= self.config.match_margin_threshold
            ):
                assigned[obj.track_id] = ReIDMatchResult(
                    matched=True,
                    person_id=pid,
                    display_name=prof.display_name,
                    confidence=score,
                    method="hungarian_1to1",
                )
        return assigned

    def _match_against_enrolled(
        self,
        tracked_object: TrackedObject,
        cname_lower: str,
        face_vec: Optional[np.ndarray],
        app_vec: Optional[np.ndarray],
    ) -> ReIDMatchResult:
        scores: List[Tuple[str, float]] = []
        for pid, prof in self._profiles.items():
            score = self._score_candidate(
                prof, cname_lower, float(tracked_object.confidence), face_vec, app_vec
            )
            scores.append((pid, score))

        scores.sort(key=lambda item: item[1], reverse=True)
        best_pid, best_score = scores[0]
        second_score = scores[1][1] if len(scores) > 1 else 0.0
        margin = best_score - second_score

        if best_score >= self.config.combined_match_threshold and (
            len(scores) == 1 or margin >= self.config.match_margin_threshold
        ):
            prof = self._profiles[best_pid]
            return ReIDMatchResult(
                matched=True,
                person_id=best_pid,
                display_name=prof.display_name,
                confidence=best_score,
                method="enrolled_hybrid",
            )

        if self.config.allow_unknown_fallback:
            return ReIDMatchResult(
                matched=True,
                person_id="UNKNOWN_TRACK",
                display_name=self.config.bystander_label or "Unknown Person",
                confidence=best_score,
                method="unknown_fallback",
            )

        return ReIDMatchResult(
            matched=False,
            person_id=None,
            display_name="Ignored Bystander",
            confidence=best_score,
            method="bystander_rejected",
            ignored_bystander=True,
        )

    def _score_candidate(
        self,
        profile: EnrolledProfile,
        cname_lower: str,
        det_conf: float,
        face_vec: Optional[np.ndarray],
        app_vec: Optional[np.ndarray],
    ) -> float:
        weights = 0.0
        weighted_sum = 0.0

        # Option 2 signal: custom VEXDET class label (e.g., "student_1" -> "001")
        mapped_pid = self.custom_class_map.get(cname_lower)
        if mapped_pid is not None or (profile.custom_class_label and cname_lower == profile.custom_class_label):
            cls_match = 1.0 if (mapped_pid == profile.person_id or cname_lower == profile.custom_class_label) else 0.0
            weighted_sum += 0.40 * (cls_match * det_conf)
            weights += 0.40

        # Option 1 signal A: face embedding similarity
        face_sim_val: Optional[float] = None
        if face_vec is not None and profile.face_embeddings:
            face_sim = max(float(np.dot(face_vec, ref)) for ref in profile.face_embeddings)
            face_sim_val = face_sim
            face_norm = float(np.clip((face_sim + 0.1) / 1.1, 0.0, 1.0))
            weighted_sum += 0.45 * face_norm
            weights += 0.45

        # Reject appearance match immediately if visible face clearly contradicts stored profile
        if face_sim_val is not None and face_sim_val < 0.32:
            return 0.0

        # Option 1 signal B: reference + session appearance similarity
        app_refs = list(profile.appearance_embeddings)
        if profile.session_appearance is not None:
            app_refs.append(profile.session_appearance)
        if app_vec is not None and app_refs:
            app_sim = max(float(np.dot(app_vec, ref)) for ref in app_refs)
            # Gate weak appearance matches when no face or custom-class evidence supports them
            if face_vec is None and weights == 0.0 and app_sim < self.config.appearance_match_threshold:
                return 0.0
            app_norm = float(np.clip(app_sim, 0.0, 1.0))
            weighted_sum += 0.35 * app_norm
            weights += 0.35

        return float(weighted_sum / weights) if weights > 0.0 else 0.0

    def _match_recent_room1(
        self,
        app_vec: Optional[np.ndarray],
        timestamp_epoch: float,
    ) -> Tuple[Optional[str], float, str]:
        if app_vec is None:
            return None, 0.0, "Unknown Person"

        best_pid: Optional[str] = None
        best_score = 0.0
        best_display = "Unknown Person"
        for pid, (ref_vec, ref_ts, disp) in list(self._room1_recent_gallery.items()):
            if (timestamp_epoch - ref_ts) > max(self.config.cross_camera_window_seconds, 3600.0):
                continue
            sim = float(np.dot(app_vec, ref_vec))
            if sim > best_score:
                best_score = sim
                best_pid = pid
                best_display = disp
        return best_pid, best_score, best_display


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return (vec / norm).astype(np.float32) if norm > 1e-8 else vec.astype(np.float32)


def _blend_ema(prev: Optional[np.ndarray], curr: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    if prev is None:
        return curr
    return _l2_normalize((1.0 - alpha) * prev + alpha * curr)
