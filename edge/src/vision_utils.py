"""Lightweight edge image quality, CLAHE preprocessing, and IoU deduplication utilities.

Derived directly from VEXDET (sivanandan21/VEXDET) without heavy PyTorch dependencies.
"""

from __future__ import annotations

from typing import List, Optional, Tuple
import cv2
import numpy as np


def compute_blur_score(frame_or_gray: np.ndarray) -> float:
    """Calculate image sharpness using variance of the Laplacian (from VEXDET)."""
    if frame_or_gray is None or frame_or_gray.size == 0:
        return 0.0
    if frame_or_gray.ndim == 3:
        gray = cv2.cvtColor(frame_or_gray, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame_or_gray
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return float(laplacian.var())


def is_frame_sharp(frame_or_gray: np.ndarray, blur_threshold: float = 100.0) -> Tuple[bool, float]:
    """Return (is_sharp, score) comparing Laplacian variance against blur_threshold."""
    score = compute_blur_score(frame_or_gray)
    return score >= float(blur_threshold), score


def enhance_cctv_frame(
    image_rgb: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply adaptive low-light shadow recovery + LAB L-channel CLAHE (from VEXDET)."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got {image_rgb.shape}")
    if image_rgb.dtype != np.uint8:
        image_rgb = np.clip(image_rgb, 0, 255).astype(np.uint8)

    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    mean_l = float(np.mean(l_ch))
    eff_clip = float(clip_limit)

    # Low-light AI shadow boost: lift dark pixels via fast LUT gamma before local CLAHE
    if mean_l < 100.0:
        gamma = float(np.clip(mean_l / 120.0, 0.35, 0.90))
        lut = np.array(
            [min(255, int(round(((i / 255.0) ** gamma) * 255.0))) for i in range(256)],
            dtype=np.uint8,
        )
        l_ch = cv2.LUT(l_ch, lut)
        eff_clip = max(eff_clip, 4.0 if mean_l < 65.0 else 3.0)

    clahe = cv2.createCLAHE(
        clipLimit=eff_clip,
        tileGridSize=(int(tile_grid[0]), int(tile_grid[1])),
    )
    l_enhanced = clahe.apply(l_ch)
    merged = cv2.merge([l_enhanced, a_ch, b_ch])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def enhance_low_light_bgr(
    frame_bgr: np.ndarray,
    brightness_threshold: float = 78.0,
    clip_limit: float = 3.2,
) -> np.ndarray:
    """Brighten dim CCTV frames for live monitoring while leaving well-lit scenes untouched."""
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    if float(np.mean(gray)) >= float(brightness_threshold):
        return frame_bgr
    enhanced_rgb = enhance_cctv_frame(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), clip_limit=clip_limit)
    return cv2.cvtColor(enhanced_rgb, cv2.COLOR_RGB2BGR)


def enhance_cctv_clarity_bgr(
    frame_bgr: np.ndarray,
    low_light_threshold: float = 92.0,
) -> np.ndarray:
    """Recover local contrast and sharpen facial/clothing edges cleanly without halos."""
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3:
        return frame_bgr

    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    mean_l = float(np.mean(l_ch))
    if mean_l < float(low_light_threshold):
        gamma = float(np.clip(mean_l / 120.0, 0.38, 0.90))
        lut = np.array(
            [min(255, int(round(((i / 255.0) ** gamma) * 255.0))) for i in range(256)],
            dtype=np.uint8,
        )
        l_ch = cv2.LUT(l_ch, lut)
        eff_clip = 3.2 if mean_l < 65.0 else 2.4
    else:
        eff_clip = 1.25

    clahe = cv2.createCLAHE(clipLimit=eff_clip, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_ch)
    clean_bgr = cv2.cvtColor(cv2.merge([l_enhanced, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    soft = cv2.GaussianBlur(clean_bgr, (0, 0), 0.85)
    return cv2.addWeighted(clean_bgr, 1.22, soft, -0.22, 0)


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Pairwise IoU matrix between [x1, y1, x2, y2] arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])

    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0).astype(np.float32)


def deduplicate_detections(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    class_names: List[str],
    iou_threshold: float = 0.50,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Class-agnostic greedy NMS suppressing duplicate overlapping boxes on the same person."""
    if len(boxes) <= 1:
        return boxes, scores, class_ids, class_names

    order = np.argsort(-scores)
    keep_indices: List[int] = []
    ious = compute_iou_matrix(boxes, boxes)
    areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    ix1 = np.maximum(boxes[:, None, 0], boxes[None, :, 0])
    iy1 = np.maximum(boxes[:, None, 1], boxes[None, :, 1])
    ix2 = np.minimum(boxes[:, None, 2], boxes[None, :, 2])
    iy2 = np.minimum(boxes[:, None, 3], boxes[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    contain = (inter / np.maximum(1e-6, np.minimum(areas[:, None], areas[None, :]))).astype(np.float32)

    suppressed = np.zeros(len(boxes), dtype=bool)
    for idx in order:
        if suppressed[idx]:
            continue
        keep_indices.append(int(idx))
        # Suppress both high-IoU duplicates and partial upper/lower sub-boxes nested inside a full person box
        nested = (contain[idx] >= 0.72) & (areas <= areas[idx] * 1.15)
        overlap = (ious[idx] >= iou_threshold) | nested
        suppressed |= overlap

    kept = np.array(keep_indices, dtype=np.int32)
    return (
        boxes[kept],
        scores[kept],
        class_ids[kept],
        [class_names[i] for i in keep_indices],
    )


def fuse_boxes_wbf(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    class_names: List[str],
    iou_threshold: float = 0.55,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Weighted Boxes Fusion (from VEXDET) averaging multi-pass TTA/low-light boxes."""
    if len(boxes) == 0:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
            [],
        )

    fused_boxes: List[np.ndarray] = []
    fused_scores: List[float] = []
    fused_cids: List[int] = []
    fused_names: List[str] = []
    names_arr = np.asarray(class_names, dtype=object)

    for cls in np.unique(class_ids):
        mask = class_ids == cls
        c_boxes = boxes[mask]
        c_scores = scores[mask]
        c_names = names_arr[mask]
        order = np.argsort(-c_scores)

        clusters: List[dict] = []
        for idx in order:
            b = c_boxes[idx]
            s = float(c_scores[idx])
            n = str(c_names[idx])
            best_idx = -1
            best_iou = 0.0
            for ci, cl in enumerate(clusters):
                iou = float(compute_iou_matrix(b[None, :], cl["fused"][None, :])[0, 0])
                if iou >= iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_idx = ci
            if best_idx >= 0:
                cl = clusters[best_idx]
                cl["boxes"].append(b)
                cl["scores"].append(s)
                w = np.asarray(cl["scores"], dtype=np.float32)[:, None]
                cl["fused"] = np.sum(np.asarray(cl["boxes"], dtype=np.float32) * w, axis=0) / float(np.sum(w))
            else:
                clusters.append({"boxes": [b], "scores": [s], "fused": b.copy(), "name": n})

        for cl in clusters:
            top_score = float(max(cl["scores"]))
            n_hits = len(cl["scores"])
            boosted = min(1.0, top_score * (1.0 + 0.05 * min(n_hits - 1, 3)))
            fused_boxes.append(cl["fused"])
            fused_scores.append(boosted)
            fused_cids.append(int(cls))
            fused_names.append(cl["name"])

    return (
        np.asarray(fused_boxes, dtype=np.float32),
        np.asarray(fused_scores, dtype=np.float32),
        np.asarray(fused_cids, dtype=np.int32),
        fused_names,
    )


def annotate_monitor_frame(
    frame_bgr: np.ndarray,
    boxes_with_labels: List[Tuple[Tuple[float, float, float, float], str]],
    tripwire_segment: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None,
    tripwire_label: str = "tripwire",
    timestamp_label: Optional[str] = None,
    face_boxes_with_labels: Optional[List[Tuple[Tuple[float, float, float, float], str]]] = None,
) -> np.ndarray:
    """Draw green person boxes, cyan face boxes, optional tripwire, and live timestamp HUD."""
    canvas = frame_bgr.copy()

    if tripwire_segment is not None:
        (x1, y1), (x2, y2) = tripwire_segment
        overlay = canvas.copy()
        cv2.line(overlay, (x1, y1), (x2, y2), (240, 175, 60), 14, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.28, canvas, 0.72, 0, canvas)
        cv2.line(canvas, (x1, y1), (x2, y2), (245, 195, 90), 2, cv2.LINE_AA)
        cv2.line(canvas, (x1, y1 - 10), (x1, y1 + 10), (245, 195, 90), 2, cv2.LINE_AA)
        cv2.line(canvas, (x2, y2 - 10), (x2, y2 + 10), (245, 195, 90), 2, cv2.LINE_AA)

        if tripwire_label:
            mx = (x1 + x2) // 2
            my = (y1 + y2) // 2
            (tw, th), _ = cv2.getTextSize(tripwire_label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.putText(
                canvas,
                tripwire_label,
                (mx - tw // 2, my + th // 2 - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    scale = max(1.0, float(canvas.shape[0]) / 720.0)
    box_thick = max(2, int(round(1.9 * scale)))
    font_scale = round(0.46 * scale, 2)
    font_thick = max(1, int(round(1.6 * scale)))
    pad_x = max(4, int(round(4.5 * scale)))
    pad_y = max(4, int(round(4.0 * scale)))

    def _draw_labeled_box(
        box: Tuple[float, float, float, float],
        label: str,
        box_color: Tuple[int, int, int],
        tag_below: bool = False,
    ) -> None:
        ix1, iy1, ix2, iy2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        cv2.rectangle(canvas, (ix1, iy1), (ix2, iy2), box_color, box_thick, cv2.LINE_AA)
        if not label:
            return
        (lw, lh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)
        tag_h = lh + baseline + pad_y + 2
        if tag_below and iy2 + tag_h < canvas.shape[0]:
            ty1, ty2 = iy2, iy2 + tag_h
            text_y = iy2 + lh + max(2, pad_y // 2)
        else:
            ty1 = max(0, iy1 - tag_h)
            ty2 = iy1 if iy1 >= tag_h else tag_h
            text_y = max(lh + 2, ty2 - pad_y)
        tag_x2 = min(canvas.shape[1] - 1, ix1 + lw + pad_x * 2)
        cv2.rectangle(canvas, (ix1, ty1), (tag_x2, ty2), box_color, -1)
        cv2.putText(
            canvas,
            label,
            (ix1 + pad_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (15, 25, 20),
            font_thick,
            cv2.LINE_AA,
        )

    for box, label in boxes_with_labels:
        _draw_labeled_box(box, label, (95, 235, 95), tag_below=False)

    for fbox, flabel in (face_boxes_with_labels or ()):
        _draw_labeled_box(fbox, flabel, (255, 205, 55), tag_below=True)

    if timestamp_label:
        # Cover DVR's drifted OSD zone in top-right with exact local wall-clock date/time
        ts_font = round(0.56 * scale, 2)
        ts_thick = max(1, int(round(1.5 * scale)))
        (tw, th), tb = cv2.getTextSize(timestamp_label, cv2.FONT_HERSHEY_SIMPLEX, ts_font, ts_thick)
        hud_x1 = max(0, min(int(canvas.shape[1] * 0.69), canvas.shape[1] - tw - pad_x * 3))
        hud_x2 = canvas.shape[1]
        hud_y2 = max(int(canvas.shape[0] * 0.048), th + tb + pad_y * 2)
        cv2.rectangle(canvas, (hud_x1, 0), (hud_x2, hud_y2), (16, 23, 36), -1)
        text_x = max(hud_x1 + pad_x, canvas.shape[1] - tw - pad_x * 2)
        text_y = max(th + 2, (hud_y2 + th) // 2 - 1)
        cv2.putText(
            canvas,
            timestamp_label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            ts_font,
            (240, 245, 255),
            ts_thick,
            cv2.LINE_AA,
        )

    return canvas
