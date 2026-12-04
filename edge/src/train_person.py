"""Curate multi-angle crops, run CCTV-domain augmentation, and train target person model."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

from edge.src.config import SystemConfig, load_system_config
from edge.src.detector import VexdetOnnxDetector
from edge.src.reid import CrossingReIDMatcher, _l2_normalize
from edge.src.vision_utils import enhance_cctv_clarity_bgr


def _box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter / max(1.0, area_a + area_b - inter))


def _detect_best_face_in_crop(
    face_detector,
    crop_bgr: np.ndarray,
    require_eye_separation: bool = True,
) -> Optional[Tuple[np.ndarray, float]]:
    """Run YuNet on an image crop and return (yunet_row, det_score) for the clearest valid face."""
    if face_detector is None or crop_bgr is None or crop_bgr.size == 0:
        return None
    h, w = crop_bgr.shape[:2]
    scale = 2.0 if min(h, w) < 220 else 1.0
    work = cv2.resize(crop_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC) if scale != 1.0 else crop_bgr
    wh, ww = work.shape[:2]
    face_detector.setInputSize((ww, wh))
    _, faces = face_detector.detect(work)
    if faces is None or len(faces) == 0:
        return None

    # Prefer largest high-confidence foreground face
    candidates = []
    for row in faces:
        score = float(row[-1])
        fw = float(row[2]) / scale
        fh = float(row[3]) / scale
        if fw < 14.0 or fh < 16.0 or score < 0.60:
            continue
        if len(row) >= 14:
            bw_f, bh_f = float(row[2]), float(row[3])
            bx_f, by_f = float(row[0]), float(row[1])
            rx, ry, lx, ly, nx, ny = [float(v) for v in row[4:10]]
            if max(ry, ly) > by_f + 0.72 * bh_f or min(ry, ly) < by_f - 0.10 * bh_f:
                continue
            eye_dx = abs(lx - rx)
            if require_eye_separation and (eye_dx < 0.045 * bw_f or eye_dx > 0.88 * bw_f):
                continue
            if abs(ly - ry) > 0.45 * bh_f or ny < min(ry, ly) - 0.08 * bh_f:
                continue
            rx1, ry1 = max(0, int(round(bx_f))), max(0, int(round(by_f)))
            rx2, ry2 = min(ww, int(round(bx_f + bw_f))), min(wh, int(round(by_f + bh_f)))
            if rx2 <= rx1 + 4 or ry2 <= ry1 + 4:
                continue
            if float(np.std(work[ry1:ry2, rx1:rx2])) < 10.0:
                continue
        area = fw * fh
        candidates.append((score * np.sqrt(area), score, row.copy(), scale))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    _, best_score, best_row, best_scale = candidates[0]
    if best_scale != 1.0:
        for idx in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13):
            if idx < len(best_row) - 1:
                best_row[idx] /= best_scale
    return best_row, best_score


def _extract_sface(face_recognizer, img_bgr: np.ndarray, face_row: np.ndarray) -> np.ndarray:
    aligned = face_recognizer.alignCrop(img_bgr, face_row)
    feat = face_recognizer.feature(aligned).flatten().astype(np.float32)
    return _l2_normalize(feat)


def _augment_cctv_variants(crop_bgr: np.ndarray, is_face: bool = False) -> List[Tuple[str, np.ndarray]]:
    """Generate realistic DVR / lighting / resolution / flip augmentations for robust CCTV generalization."""
    h, w = crop_bgr.shape[:2]
    variants: List[Tuple[str, np.ndarray]] = [("orig", crop_bgr)]

    # 1. Horizontal mirror (handles left/right walking directions & profile symmetry)
    variants.append(("flip", cv2.flip(crop_bgr, 1)))

    # 2. DVR 960x1080 anamorphic horizontal squeeze -> restored + edge clarity CLAHE
    sq_w = max(8, int(round(w / 1.5)))
    squeezed = cv2.resize(crop_bgr, (sq_w, h), interpolation=cv2.INTER_AREA)
    restored = enhance_cctv_clarity_bgr(cv2.resize(squeezed, (w, h), interpolation=cv2.INTER_CUBIC))
    variants.append(("dvr_clahe", restored))
    variants.append(("dvr_clahe_flip", cv2.flip(restored, 1)))

    # 3. Low-res far-camera downscale & re-upscale simulation
    low_wh = (44, 52) if is_face else (48, 96)
    down = cv2.resize(crop_bgr, low_wh, interpolation=cv2.INTER_AREA)
    low_up = cv2.resize(down, (w, h), interpolation=cv2.INTER_CUBIC)
    variants.append(("lowres", low_up))

    # 4. Exposure extremes (bright window backlight vs shadowy corner)
    for tag, gamma in (("bright", 0.80), ("dim", 1.28)):
        lut = np.array([min(255, int(round(((i / 255.0) ** gamma) * 255.0))) for i in range(256)], dtype=np.uint8)
        variants.append((tag, cv2.LUT(crop_bgr, lut)))

    return variants


def _train_linear_cosine_head(
    positives: np.ndarray,
    negatives: np.ndarray,
    steps: int = 360,
    lr: float = 0.08,
    reg_lambda: float = 0.015,
) -> Tuple[np.ndarray, float, float]:
    """Train a calibrated L2-regularized binary classifier (PyTorch if available, else NumPy GD)."""
    dim = positives.shape[1]
    centroid = _l2_normalize(np.mean(positives, axis=0).astype(np.float32))
    pos_scores_c = positives @ centroid
    neg_scores_c = negatives @ centroid if len(negatives) > 0 else np.array([0.0], dtype=np.float32)

    X = np.vstack([positives, negatives]).astype(np.float32)
    y = np.concatenate([
        np.ones((len(positives),), dtype=np.float32),
        np.zeros((len(negatives),), dtype=np.float32),
    ])

    # Balance class loss weights so many negatives cannot overwhelm ~40 positive embeddings
    pos_weight = float(max(1.0, len(negatives) / max(1, len(positives))))

    try:
        import torch

        torch.manual_seed(42)
        w = torch.tensor(centroid * 4.0, dtype=torch.float32, requires_grad=True)
        b = torch.tensor(-1.8, dtype=torch.float32, requires_grad=True)
        x_t = torch.from_numpy(X)
        y_t = torch.from_numpy(y)
        pw_t = torch.tensor(pos_weight, dtype=torch.float32)
        opt = torch.optim.AdamW([w, b], lr=lr, weight_decay=reg_lambda)
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pw_t)
        for _ in range(steps):
            opt.zero_grad()
            logits = x_t @ w + b
            loss = loss_fn(logits, y_t)
            loss.backward()
            opt.step()
        w_np = w.detach().numpy().astype(np.float32)
        b_np = float(b.detach().item())
    except ImportError:
        w_np = (centroid * 4.0).astype(np.float32)
        b_np = -1.8
        sample_weights = np.where(y > 0.5, pos_weight, 1.0).astype(np.float32)
        for _ in range(steps):
            logits = np.clip(X @ w_np + b_np, -20.0, 20.0)
            probs = 1.0 / (1.0 + np.exp(-logits))
            err = (probs - y) * sample_weights
            grad_w = (X.T @ err) / len(X) + reg_lambda * w_np
            grad_b = float(np.mean(err))
            w_np -= lr * grad_w
            b_np -= lr * grad_b

    pos_probs = 1.0 / (1.0 + np.exp(-np.clip(positives @ w_np + b_np, -20.0, 20.0)))
    neg_probs = 1.0 / (1.0 + np.exp(-np.clip(negatives @ w_np + b_np, -20.0, 20.0))) if len(negatives) else np.array([0.0])
    auc_proxy = float(np.mean(pos_probs) - np.max(neg_probs))
    print(
        f"  Trained {dim}-D head | centroid pos_min={pos_scores_c.min():.3f} neg_max={neg_scores_c.max():.3f} "
        f"| prob pos_min={pos_probs.min():.3f} pos_mean={pos_probs.mean():.3f} neg_max={neg_probs.max():.3f} (margin={auc_proxy:.3f})"
    )
    return w_np, b_np, float(auc_proxy)


def train_target_person(
    person_id: str,
    display_name: str,
    image_paths: Sequence[Path],
    output_dir: Path,
    cfg: SystemConfig,
    negative_dirs: Optional[Sequence[Path]] = None,
) -> Dict[str, object]:
    """Curate clean person/face crops, build multi-view exemplars + classifier, and save trained_profile.npz."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for old_jpg in output_dir.glob("*.jpg"):
        old_jpg.unlink()

    det = VexdetOnnxDetector(cfg.vexdet)
    reid = CrossingReIDMatcher(cfg.reid)
    if reid._face_detector is None or reid._face_recognizer is None:
        raise RuntimeError("YuNet / SFace ONNX models must be present to train face recognition.")

    face_crops_clean: List[Tuple[str, np.ndarray, np.ndarray, float]] = []
    body_crops_clean: List[Tuple[str, np.ndarray]] = []
    distractor_faces: List[np.ndarray] = []
    distractor_bodies: List[np.ndarray] = []

    for img_idx, img_path in enumerate(image_paths, 1):
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        batch = det.detect(bgr)
        boxes = sorted(
            [
                (
                    float(batch.scores[i]),
                    tuple(float(v) for v in batch.boxes_xyxy[i]),
                    float((batch.boxes_xyxy[i][2] - batch.boxes_xyxy[i][0]) * (batch.boxes_xyxy[i][3] - batch.boxes_xyxy[i][1])),
                )
                for i in range(len(batch))
            ],
            key=lambda x: x[2],
            reverse=True,
        )
        if not boxes:
            continue

        _, main_box, main_area = boxes[0]
        mx1, my1, mx2, my2 = [int(round(v)) for v in main_box]
        mx1, my1 = max(0, mx1), max(0, my1)
        mx2, my2 = min(w, mx2), min(h, my2)
        area_frac = main_area / float(max(1, h * w))

        # Keep true foreground face, checking upper 72% of main person box so close-up portraits work
        upper_y2 = min(h, int(round(my1 + (my2 - my1) * 0.72)))
        upper_crop = bgr[my1:upper_y2, mx1:mx2].copy()

        # Mask any smaller background person/poster box (e.g. printed poster standee) overlapping corner of main box
        body_clean = bgr[my1:my2, mx1:mx2].copy()
        for _, sec_box, _ in boxes[1:]:
            sx1, sy1, sx2, sy2 = [int(round(v)) for v in sec_box]
            sx1, sy1 = max(0, sx1), max(0, sy1)
            sx2, sy2 = min(w, sx2), min(h, sy2)
            if sx2 > sx1 + 12 and sy2 > sy1 + 12:
                distractor_bodies.append(bgr[sy1:sy2, sx1:sx2].copy())
                df = _detect_best_face_in_crop(reid._face_detector, bgr[sy1:sy2, sx1:sx2])
                if df is not None:
                    distractor_faces.append(_extract_sface(reid._face_recognizer, bgr[sy1:sy2, sx1:sx2], df[0]))
            # Neutralize overlapping poster rectangle in main body crop
            ox1 = max(0, sx1 - mx1)
            oy1 = max(0, sy1 - my1)
            ox2 = min(body_clean.shape[1], sx2 - mx1)
            oy2 = min(body_clean.shape[0], sy2 - my1)
            if ox2 > ox1 and oy2 > oy1:
                body_clean[oy1:oy2, ox1:ox2] = (75, 75, 75)
            ux1 = max(0, sx1 - mx1)
            uy1 = max(0, sy1 - my1)
            ux2 = min(upper_crop.shape[1], sx2 - mx1)
            uy2 = min(upper_crop.shape[0], sy2 - my1)
            if ux2 > ux1 and uy2 > uy1:
                upper_crop[uy1:uy2, ux1:ux2] = (75, 75, 75)

        face_res = _detect_best_face_in_crop(reid._face_detector, upper_crop, require_eye_separation=True)
        if face_res is not None:
            frow, fscore = face_res
            fx, fy, fw, fh = [float(v) for v in frow[:4]]
            pad_x = fw * 0.45
            pad_y = fh * 0.45
            cx1 = max(0, int(round(fx - pad_x)))
            cy1 = max(0, int(round(fy - pad_y)))
            cx2 = min(upper_crop.shape[1], int(round(fx + fw + pad_x)))
            cy2 = min(upper_crop.shape[0], int(round(fy + fh + pad_y)))
            if cx2 > cx1 + 24 and cy2 > cy1 + 24:
                fcrop = upper_crop[cy1:cy2, cx1:cx2].copy()
                fvec = _extract_sface(reid._face_recognizer, upper_crop, frow)
                face_crops_clean.append((img_path.name, fcrop, fvec, fscore))

        # Extreme zoomed face close-ups (>=90% frame area) stay face-only; standing/torso/bent/seated become body exemplars
        if area_frac < 0.90 and body_clean.shape[0] >= 48 and body_clean.shape[1] >= 24:
            body_crops_clean.append((img_path.name, body_clean))

    # Filter out any face outliers cleanly by checking median consistency against primary frontal faces
    if len(face_crops_clean) >= 3:
        raw_vecs = np.stack([x[2] for x in face_crops_clean], axis=0)
        sim_mat = raw_vecs @ raw_vecs.T
        med_sims = np.median(sim_mat, axis=1)
        filtered_faces = []
        for item, msim in zip(face_crops_clean, med_sims):
            if float(msim) >= 0.33 or item[3] >= 0.88:
                filtered_faces.append(item)
            else:
                print(f"  Skipped outlier face {item[0]} (median_sim={msim:.3f}, score={item[3]:.2f})")
        face_crops_clean = filtered_faces

    print(f"Curated clean crops for {display_name}: {len(face_crops_clean)} face crops, {len(body_crops_clean)} body crops")

    face_embeddings: List[np.ndarray] = []
    face_aug_vecs: List[np.ndarray] = []
    for idx, (src_name, fcrop, base_vec, fscore) in enumerate(face_crops_clean, 1):
        out_f = output_dir / f"face_{idx:02d}.jpg"
        cv2.imwrite(str(out_f), fcrop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        face_embeddings.append(base_vec)
        face_aug_vecs.append(base_vec)
        for vtag, vimg in _augment_cctv_variants(fcrop, is_face=True)[1:]:
            aug_res = _detect_best_face_in_crop(reid._face_detector, vimg, require_eye_separation=True)
            if aug_res is not None:
                avec = _extract_sface(reid._face_recognizer, vimg, aug_res[0])
                face_aug_vecs.append(avec)
                if vtag in ("flip", "dvr_clahe", "lowres"):
                    face_embeddings.append(avec)

    app_embeddings: List[np.ndarray] = []
    app_aug_vecs: List[np.ndarray] = []
    for idx, (src_name, bcrop) in enumerate(body_crops_clean, 1):
        out_b = output_dir / f"body_{idx:02d}.jpg"
        cv2.imwrite(str(out_b), bcrop, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
        for vtag, vimg in _augment_cctv_variants(bcrop, is_face=False):
            avec = reid.extract_appearance_embedding(vimg)
            if avec is not None:
                app_aug_vecs.append(avec)
                if vtag in ("orig", "flip", "dvr_clahe", "lowres"):
                    app_embeddings.append(avec)

    # Collect hard negatives from poster distractors + optional non-target room folders
    neg_face_vecs: List[np.ndarray] = list(distractor_faces)
    neg_app_vecs: List[np.ndarray] = []
    for dcrop in distractor_bodies:
        dv = reid.extract_appearance_embedding(dcrop)
        if dv is not None:
            neg_app_vecs.append(dv)

    for ndir in (negative_dirs or ()):
        if not ndir.is_dir() or ndir.resolve() == output_dir.resolve():
            continue
        for jpg in list(ndir.glob("*.jpg"))[:3]:
            nbgr = cv2.imread(str(jpg))
            if nbgr is None:
                continue
            nf = _detect_best_face_in_crop(reid._face_detector, nbgr, require_eye_separation=True)
            if nf is not None:
                neg_face_vecs.append(_extract_sface(reid._face_recognizer, nbgr, nf[0]))
            na = reid.extract_appearance_embedding(nbgr)
            if na is not None:
                neg_app_vecs.append(na)

    if not neg_face_vecs:
        rng = np.random.default_rng(7)
        rand_f = rng.normal(size=(32, 128)).astype(np.float32)
        neg_face_vecs = [_l2_normalize(r) for r in rand_f]
    if not neg_app_vecs:
        rng = np.random.default_rng(9)
        rand_a = rng.normal(size=(32, 512)).astype(np.float32)
        neg_app_vecs = [_l2_normalize(r) for r in rand_a]

    print(
        f"Training classifiers for {display_name}: "
        f"face(+={len(face_aug_vecs)}, -={len(neg_face_vecs)}), "
        f"app(+={len(app_aug_vecs)}, -={len(neg_app_vecs)})"
    )
    pos_face_arr = np.stack(face_embeddings, axis=0).astype(np.float32)
    aug_face_arr = np.stack(face_aug_vecs, axis=0).astype(np.float32)
    neg_face_arr = np.stack(neg_face_vecs, axis=0).astype(np.float32)
    fw, fb, fmargin = _train_linear_cosine_head(aug_face_arr, neg_face_arr, steps=300, reg_lambda=0.05)

    pos_app_arr = np.stack(app_embeddings, axis=0).astype(np.float32)
    aug_app_arr = np.stack(app_aug_vecs, axis=0).astype(np.float32)
    neg_app_arr = np.stack(neg_app_vecs, axis=0).astype(np.float32)
    aw, ab, amargin = _train_linear_cosine_head(aug_app_arr, neg_app_arr, steps=300, reg_lambda=0.08)

    npz_path = output_dir / "trained_profile.npz"
    np.savez_compressed(
        str(npz_path),
        person_id=np.array([person_id]),
        display_name=np.array([display_name]),
        face_embeddings=pos_face_arr,
        app_embeddings=pos_app_arr,
        face_w=fw,
        face_b=np.array([fb], dtype=np.float32),
        app_w=aw,
        app_b=np.array([ab], dtype=np.float32),
    )
    reid.close()
    print(f"Saved trained model artifact to: {npz_path}")
    return {
        "npz_path": str(npz_path),
        "num_face_crops": len(face_crops_clean),
        "num_body_crops": len(body_crops_clean),
        "num_face_vectors": len(face_embeddings),
        "num_app_vectors": len(app_embeddings),
        "face_margin": fmargin,
        "app_margin": amargin,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train WorkZone target person profile from reference photos")
    parser.add_argument("--person-id", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--config", default="configs/cam4_room_config.yaml")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--neg-root", default="data/enrolled_students")
    parser.add_argument("sources", nargs="+", help="Image paths or directories of the target person")
    args = parser.parse_args()

    imgs: List[Path] = []
    for raw in args.sources:
        p = Path(raw)
        if p.is_dir():
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
                imgs.extend(sorted(p.glob(ext)))
        elif p.is_file():
            imgs.append(p)
    cfg = load_system_config(args.config)
    out_dir = Path(args.output_dir) if args.output_dir else Path("data/enrolled_students") / args.name.lower().replace(" ", "_")
    neg_dirs = [d for d in sorted(Path(args.neg_root).glob("person_*"))] if Path(args.neg_root).is_dir() else []
    train_target_person(args.person_id, args.name, imgs, out_dir, cfg, negative_dirs=neg_dirs)


if __name__ == "__main__":
    main()
