"""Persistent SQLite-backed live CCTV identity registry and continuous training store."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import sqlite3
import threading
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple
import cv2
import numpy as np


def _max_same_shape_cosine(vec: np.ndarray, refs: Sequence[np.ndarray]) -> Optional[float]:
    """Return max dot-product similarity across stored vectors matching vec's dimensionality."""
    same_shape = [float(np.dot(vec, ref)) for ref in refs if ref.shape == vec.shape]
    return max(same_shape) if same_shape else None


def index_to_person_label(index: int) -> Tuple[str, str]:
    """Convert zero-based sequence index into permanent (PERSON_ID, 'Person <Letter>') pair."""
    n = max(0, int(index))
    letters: List[str] = []
    while True:
        letters.append(chr(ord("A") + (n % 26)))
        n = (n // 26) - 1
        if n < 0:
            break
    suffix = "".join(reversed(letters))
    return f"PERSON_{suffix}", f"Person {suffix}"


@dataclass
class PersistentIdentityRecord:
    """In-memory view of one permanently learned person in SQLite."""

    seq_index: int
    person_id: str
    display_name: str
    created_epoch: float
    last_seen_epoch: float
    last_camera_id: str = ""
    samples_count: int = 1
    face_vectors: List[np.ndarray] = field(default_factory=list)
    appearance_vectors: List[np.ndarray] = field(default_factory=list)
    last_db_touch_epoch: float = 0.0
    last_app_saved_epoch: float = 0.0


class PersistentIdentityStore:
    """Thread-safe SQLite store persisting live-trained face & appearance identities."""

    MAX_FACE_EXEMPLARS = 12
    MAX_APP_EXEMPLARS = 8

    def __init__(self, db_path: str, crops_dir: str = "") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.crops_dir = Path(crops_dir) if crops_dir else None
        if self.crops_dir is not None:
            self.crops_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()
        self._records: Dict[str, PersistentIdentityRecord] = {}
        self._load_all()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS identities (
                    seq_index INTEGER PRIMARY KEY,
                    person_id TEXT UNIQUE NOT NULL,
                    display_name TEXT UNIQUE NOT NULL,
                    created_epoch REAL NOT NULL,
                    last_seen_epoch REAL NOT NULL,
                    last_camera_id TEXT NOT NULL DEFAULT '',
                    samples_count INTEGER NOT NULL DEFAULT 1
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS identity_embeddings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    vec_blob BLOB NOT NULL,
                    quality_score REAL NOT NULL,
                    created_epoch REAL NOT NULL,
                    FOREIGN KEY (person_id) REFERENCES identities(person_id)
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_emb_pid_kind ON identity_embeddings(person_id, kind)"
            )

    def _load_all(self) -> None:
        cur = self._conn.cursor()
        rows = cur.execute(
            """
            SELECT seq_index, person_id, display_name, created_epoch, last_seen_epoch,
                   last_camera_id, samples_count
            FROM identities
            ORDER BY seq_index ASC
            """
        ).fetchall()
        for seq_idx, pid, disp, created_ep, last_ep, last_cam, cnt in rows:
            self._records[pid] = PersistentIdentityRecord(
                seq_index=int(seq_idx),
                person_id=str(pid),
                display_name=str(disp),
                created_epoch=float(created_ep),
                last_seen_epoch=float(last_ep),
                last_camera_id=str(last_cam or ""),
                samples_count=int(cnt),
                last_db_touch_epoch=float(last_ep),
            )

        emb_rows = cur.execute(
            """
            SELECT person_id, kind, vec_blob, created_epoch
            FROM identity_embeddings
            ORDER BY id ASC
            """
        ).fetchall()
        for pid, kind, blob, created_ep in emb_rows:
            rec = self._records.get(pid)
            if rec is None:
                continue
            vec = np.frombuffer(blob, dtype=np.float32).copy()
            if kind == "face":
                rec.face_vectors.append(vec)
            elif kind == "appearance":
                rec.appearance_vectors.append(vec)
                rec.last_app_saved_epoch = max(rec.last_app_saved_epoch, float(created_ep))

    def list_records(self) -> List[PersistentIdentityRecord]:
        with self._lock:
            return sorted(self._records.values(), key=lambda r: r.seq_index)

    def get_record(self, person_id: str) -> Optional[PersistentIdentityRecord]:
        with self._lock:
            return self._records.get(person_id)

    def match_best(
        self,
        face_vec: Optional[np.ndarray],
        app_vec: Optional[np.ndarray],
        excluded_person_ids: Optional[Set[str]] = None,
        active_other_cam_pids: Optional[Set[str]] = None,
        face_threshold: float = 0.42,
        appearance_threshold: float = 0.68,
        handoff_appearance_threshold: float = 0.46,
        recent_window_seconds: float = 21600.0,
        handoff_window_seconds: float = 25.0,
        now_epoch: Optional[float] = None,
        camera_id: str = "",
    ) -> Tuple[Optional[str], float, str]:
        """Match biometric face (permanent), cross-camera departure handoff, then appearance."""
        now = time.time() if now_epoch is None else float(now_epoch)
        excluded = excluded_person_ids or set()
        other_active = active_other_cam_pids or set()

        with self._lock:
            candidates = [r for r in self._records.values() if r.person_id not in excluded]
            if not candidates:
                return None, 0.0, "empty"

            # 1. Permanent face matching across all saved multi-view exemplars
            if face_vec is not None:
                face_scores: List[Tuple[str, float]] = []
                for rec in candidates:
                    sim = _max_same_shape_cosine(face_vec, rec.face_vectors)
                    if sim is not None:
                        face_scores.append((rec.person_id, sim))
                if face_scores:
                    face_scores.sort(key=lambda x: x[1], reverse=True)
                    best_pid, best_sim = face_scores[0]
                    second_sim = face_scores[1][1] if len(face_scores) > 1 else 0.0
                    margin = best_sim - second_sim
                    if best_sim >= face_threshold and (len(face_scores) == 1 or margin >= 0.03):
                        return best_pid, best_sim, "live_face"

            # 1b. Multi-modal face + deep OSNet-AIN hybrid (handles tilted/looking-down CCTV angles)
            if face_vec is not None and app_vec is not None:
                hybrid_scores: List[Tuple[str, float]] = []
                for rec in candidates:
                    if rec.person_id in other_active:
                        continue
                    fsim = _max_same_shape_cosine(face_vec, rec.face_vectors)
                    asim = _max_same_shape_cosine(app_vec, rec.appearance_vectors)
                    if fsim is not None and asim is not None and fsim >= 0.29 and asim >= 0.62:
                        hybrid_scores.append((rec.person_id, 0.55 * fsim + 0.45 * asim))
                if hybrid_scores:
                    hybrid_scores.sort(key=lambda x: x[1], reverse=True)
                    best_pid, best_hyb = hybrid_scores[0]
                    second_hyb = hybrid_scores[1][1] if len(hybrid_scores) > 1 else 0.0
                    if best_hyb >= 0.47 and (len(hybrid_scores) == 1 or (best_hyb - second_hyb) >= 0.03):
                        return best_pid, best_hyb, "hybrid_face_app"

            # 2. Cross-camera departure handoff & recent-session appearance continuity
            if app_vec is not None:
                handoff_scores: List[Tuple[str, float]] = []
                app_scores: List[Tuple[str, float]] = []
                for rec in candidates:
                    if (now - rec.last_seen_epoch) > recent_window_seconds:
                        continue
                    # Do not match appearance across rooms while that person is still visible in the other room
                    if rec.person_id in other_active:
                        continue
                    # Reject appearance match if a visible face clearly contradicts stored faces
                    if face_vec is not None:
                        max_face_sim = _max_same_shape_cosine(face_vec, rec.face_vectors)
                        if max_face_sim is not None and max_face_sim < max(0.28, face_threshold - 0.14):
                            continue
                    sim = _max_same_shape_cosine(app_vec, rec.appearance_vectors)
                    if sim is None:
                        continue
                    if (
                        camera_id
                        and rec.last_camera_id
                        and rec.last_camera_id != camera_id
                        and (now - rec.last_seen_epoch) <= handoff_window_seconds
                    ):
                        handoff_scores.append((rec.person_id, sim))
                    app_scores.append((rec.person_id, sim))

                if handoff_scores:
                    handoff_scores.sort(key=lambda x: x[1], reverse=True)
                    best_pid, best_sim = handoff_scores[0]
                    second_sim = handoff_scores[1][1] if len(handoff_scores) > 1 else 0.0
                    if best_sim >= handoff_appearance_threshold and (
                        len(handoff_scores) == 1 or (best_sim - second_sim) >= 0.05
                    ):
                        return best_pid, best_sim, "cross_camera_handoff"

                if app_scores:
                    app_scores.sort(key=lambda x: x[1], reverse=True)
                    best_pid, best_sim = app_scores[0]
                    second_sim = app_scores[1][1] if len(app_scores) > 1 else 0.0
                    if best_sim >= appearance_threshold and (
                        len(app_scores) == 1 or (best_sim - second_sim) >= 0.04
                    ):
                        return best_pid, best_sim, "live_appearance"

        return None, 0.0, "unmatched"

    def _save_crop_file(self, person_id: str, crop_bgr: Optional[np.ndarray], prefix: str, idx: int) -> None:
        if self.crops_dir is None or crop_bgr is None or crop_bgr.size == 0:
            return
        person_dir = self.crops_dir / person_id.lower()
        person_dir.mkdir(parents=True, exist_ok=True)
        existing = list(person_dir.glob("*.jpg"))
        if len(existing) >= 12:
            return
        out_path = person_dir / f"{prefix}_{idx:03d}.jpg"
        try:
            cv2.imwrite(str(out_path), crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        except Exception:
            pass

    def _insert_embedding(
        self,
        person_id: str,
        kind: str,
        vec: np.ndarray,
        quality_score: float,
        now_epoch: float,
    ) -> None:
        arr = np.asarray(vec, dtype=np.float32).flatten()
        self._conn.execute(
            """
            INSERT INTO identity_embeddings (person_id, kind, vec_blob, quality_score, created_epoch)
            VALUES (?, ?, ?, ?, ?)
            """,
            (person_id, kind, arr.tobytes(), float(quality_score), float(now_epoch)),
        )

    def enroll_new(
        self,
        face_vec: Optional[np.ndarray],
        app_vec: Optional[np.ndarray],
        crop_bgr: Optional[np.ndarray] = None,
        face_score: float = 0.0,
        camera_id: str = "",
        now_epoch: Optional[float] = None,
    ) -> PersistentIdentityRecord:
        """Assign the next permanent sequential Person A/B/C label and persist to SQLite."""
        now = time.time() if now_epoch is None else float(now_epoch)
        with self._lock:
            next_seq = (max(r.seq_index for r in self._records.values()) + 1) if self._records else 0
            person_id, display_name = index_to_person_label(next_seq)
            face_list: List[np.ndarray] = []
            app_list: List[np.ndarray] = []
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO identities (
                        seq_index, person_id, display_name, created_epoch,
                        last_seen_epoch, last_camera_id, samples_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (next_seq, person_id, display_name, now, now, camera_id, 1),
                )
                if face_vec is not None and face_score >= 0.54:
                    f_arr = np.asarray(face_vec, dtype=np.float32).flatten()
                    self._insert_embedding(person_id, "face", f_arr, face_score, now)
                    face_list.append(f_arr)
                if app_vec is not None:
                    a_arr = np.asarray(app_vec, dtype=np.float32).flatten()
                    self._insert_embedding(person_id, "appearance", a_arr, 1.0, now)
                    app_list.append(a_arr)

            rec = PersistentIdentityRecord(
                seq_index=next_seq,
                person_id=person_id,
                display_name=display_name,
                created_epoch=now,
                last_seen_epoch=now,
                last_camera_id=camera_id,
                samples_count=1,
                face_vectors=face_list,
                appearance_vectors=app_list,
                last_db_touch_epoch=now,
                last_app_saved_epoch=now if app_list else 0.0,
            )
            self._records[person_id] = rec
            self._save_crop_file(person_id, crop_bgr, "enroll", 1)
            return rec

    def record_observation(
        self,
        person_id: str,
        face_vec: Optional[np.ndarray] = None,
        face_score: float = 0.0,
        allow_face_save: bool = True,
        app_vec: Optional[np.ndarray] = None,
        crop_bgr: Optional[np.ndarray] = None,
        camera_id: str = "",
        now_epoch: Optional[float] = None,
    ) -> None:
        """Continuously enrich stored multi-angle face & recent clothing exemplars for a known person."""
        now = time.time() if now_epoch is None else float(now_epoch)
        with self._lock:
            rec = self._records.get(person_id)
            if rec is None:
                return
            rec.last_seen_epoch = now
            if camera_id:
                rec.last_camera_id = camera_id

            added_face = False
            if (
                allow_face_save
                and face_vec is not None
                and face_score >= 0.54
                and len(rec.face_vectors) < self.MAX_FACE_EXEMPLARS
            ):
                f_arr = np.asarray(face_vec, dtype=np.float32).flatten()
                max_sim = _max_same_shape_cosine(f_arr, rec.face_vectors)
                if max_sim is None or (0.45 <= max_sim < 0.88):
                    added_face = True
                    rec.face_vectors.append(f_arr)
                    rec.samples_count += 1

            added_app = False
            if app_vec is not None and (
                len(rec.appearance_vectors) < 4 or (now - rec.last_app_saved_epoch) >= 20.0
            ):
                a_arr = np.asarray(app_vec, dtype=np.float32).flatten()
                max_app = _max_same_shape_cosine(a_arr, rec.appearance_vectors)
                if max_app is None or max_app < 0.94 or (now - rec.last_app_saved_epoch) >= 60.0:
                    added_app = True
                    rec.appearance_vectors.append(a_arr)
                    rec.last_app_saved_epoch = now
                    if len(rec.appearance_vectors) > self.MAX_APP_EXEMPLARS:
                        rec.appearance_vectors.pop(0)

            should_touch = (now - rec.last_db_touch_epoch) >= 10.0
            if added_face or added_app or should_touch:
                with self._conn:
                    self._conn.execute(
                        """
                        UPDATE identities
                        SET last_seen_epoch = ?, last_camera_id = ?, samples_count = ?
                        WHERE person_id = ?
                        """,
                        (now, rec.last_camera_id, rec.samples_count, person_id),
                    )
                    if added_face and face_vec is not None:
                        self._insert_embedding(person_id, "face", rec.face_vectors[-1], face_score, now)
                    if added_app and app_vec is not None:
                        self._insert_embedding(person_id, "appearance", rec.appearance_vectors[-1], 1.0, now)
                        self._conn.execute(
                            """
                            DELETE FROM identity_embeddings
                            WHERE person_id = ? AND kind = 'appearance' AND id NOT IN (
                                SELECT id FROM identity_embeddings
                                WHERE person_id = ? AND kind = 'appearance'
                                ORDER BY id DESC LIMIT ?
                            )
                            """,
                            (person_id, person_id, self.MAX_APP_EXEMPLARS),
                        )
                rec.last_db_touch_epoch = now

            if added_face:
                self._save_crop_file(person_id, crop_bgr, "face", len(rec.face_vectors))

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass
