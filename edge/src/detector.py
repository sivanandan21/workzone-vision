"""VEXDET RF-DETR ONNX inference adapter for edge person detection.

Enforces Apache-2.0 RF-DETR compatibility, BGR->RGB conversion, optional CLAHE
preprocessing, Laplacian blur evaluation, and class-agnostic deduplication.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Protocol, Tuple
import cv2
import numpy as np

from edge.src.config import ALLOWED_VEXDET_MODELS, VexdetEdgeConfig
from edge.src.vision_utils import (
    compute_blur_score,
    deduplicate_detections,
    enhance_cctv_frame,
    fuse_boxes_wbf,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class DetectionBatch:
    """Uniform edge detection container compatible with supervision.Detections."""

    boxes_xyxy: np.ndarray      # shape (N, 4) float32
    scores: np.ndarray          # shape (N,) float32
    class_ids: np.ndarray       # shape (N,) int32
    class_names: List[str]
    blur_score: float = 0.0

    def __len__(self) -> int:
        return len(self.boxes_xyxy)

    def to_supervision(self) -> Any:
        try:
            import supervision as sv
            return sv.Detections(
                xyxy=self.boxes_xyxy,
                confidence=self.scores,
                class_id=self.class_ids,
                data={"class_name": np.array(self.class_names, dtype=object)},
            )
        except ImportError:
            return self


class PersonDetectorBackend(Protocol):
    def detect(self, frame_bgr: np.ndarray) -> DetectionBatch:
        ...


class VexdetOnnxDetector:
    """Lightweight ONNX Runtime detector following the VEXDET RF-DETR ONNX contract."""

    def __init__(
        self,
        config: VexdetEdgeConfig,
        coco_person_class_id: int = 1,
        class_id_to_name: Optional[Dict[int, str]] = None,
    ) -> None:
        if config.model_name not in ALLOWED_VEXDET_MODELS:
            raise ValueError(f"Model '{config.model_name}' not in Apache-2.0 whitelist {ALLOWED_VEXDET_MODELS}")

        self.config = config
        self.coco_person_class_id = coco_person_class_id
        self.class_id_to_name = dict(class_id_to_name) if class_id_to_name else {}
        self._rfdetr_predictor = None
        self._ort_session = None
        self._input_name = "input"
        self._input_hw: Tuple[int, int] = config.input_size
        self.active_providers: List[str] = []
        self._infer_lock = threading.Lock()
        # Precompute per-channel uint8 -> normalized float32 LUTs for zero-allocation tensor prep
        lut_table = ((np.arange(256, dtype=np.float32)[:, None] / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)
        self._channel_luts: Tuple[np.ndarray, np.ndarray, np.ndarray] = (
            np.ascontiguousarray(lut_table[:, 0]),
            np.ascontiguousarray(lut_table[:, 1]),
            np.ascontiguousarray(lut_table[:, 2]),
        )

        onnx_file = Path(config.onnx_path)
        if not onnx_file.is_file():
            raise FileNotFoundError(
                f"VEXDET ONNX model not found at '{onnx_file}'. "
                "Export via `vexdet export` and place it at models/vexdet.onnx."
            )
        self._load_runtime(onnx_file)

    def _load_runtime(self, onnx_file: Path) -> None:
        # Prefer rfdetr.RFDETRInference if rfdetr[onnx] is installed; otherwise use onnxruntime directly.
        try:
            from rfdetr import RFDETRInference
            self._rfdetr_predictor = RFDETRInference(str(onnx_file))
            self.active_providers = ["rfdetr"]
            return
        except ImportError:
            pass

        import logging
        import os
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass
        available = ort.get_available_providers()
        providers: List[str] = []
        if "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        if "DmlExecutionProvider" in available:
            providers.append("DmlExecutionProvider")
        providers.append("CPUExecutionProvider")

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if providers == ["CPUExecutionProvider"]:
            # Hybrid CPUs degrade on excessive intra-op threads; cap for steadier transformer latency
            sess_options.intra_op_num_threads = min(6, max(1, os.cpu_count() or 4))
            sess_options.inter_op_num_threads = 1
        elif "DmlExecutionProvider" in providers:
            # DirectML requires disabled memory pattern and sequential execution for graph stability
            sess_options.enable_mem_pattern = False
            sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        self._ort_session = ort.InferenceSession(str(onnx_file), sess_options=sess_options, providers=providers)
        self.active_providers = list(self._ort_session.get_providers())
        logging.getLogger(__name__).info("VEXDET ORT active providers: %s", self.active_providers)
        input_meta = self._ort_session.get_inputs()[0]
        self._input_name = input_meta.name
        shape = input_meta.shape
        if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
            self._input_hw = (int(shape[2]), int(shape[3]))

    def preprocess_bgr(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
        """Convert BGR->RGB, evaluate Laplacian blur score, and apply optional CLAHE."""
        blur_sample = frame_bgr[::2, ::2] if (frame_bgr.shape[0] >= 120 and frame_bgr.shape[1] >= 120) else frame_bgr
        blur_score = compute_blur_score(blur_sample)
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if self.config.enable_clahe:
            frame_rgb = enhance_cctv_frame(
                frame_rgb,
                clip_limit=self.config.clahe_clip_limit,
                tile_grid=self.config.clahe_tile_grid,
            )
        return frame_rgb, blur_score

    def _prepare_tensor(self, frame_rgb: np.ndarray) -> np.ndarray:
        in_h, in_w = self._input_hw
        if frame_rgb.shape[0] != in_h or frame_rgb.shape[1] != in_w:
            resized = cv2.resize(frame_rgb, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
        else:
            resized = frame_rgb
        luts = getattr(self, "_channel_luts", None)
        if luts is None:
            arr = resized.astype(np.float32) / 255.0
            arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
            return np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32))
        nchw = np.empty((1, 3, in_h, in_w), dtype=np.float32)
        nchw[0, 0] = luts[0][resized[:, :, 0]]
        nchw[0, 1] = luts[1][resized[:, :, 1]]
        nchw[0, 2] = luts[2][resized[:, :, 2]]
        return nchw

    def _decode_onnx_outputs(
        self,
        outputs: List[np.ndarray],
        orig_h: int,
        orig_w: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
        if len(outputs) < 2:
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.int32),
                [],
            )

        raw_boxes = np.asarray(outputs[0])
        raw_logits = np.asarray(outputs[1])

        if raw_boxes.ndim == 3:
            raw_boxes = raw_boxes[0]
        if raw_logits.ndim == 3:
            raw_logits = raw_logits[0]

        # Apply sigmoid if logits are outside [0, 1]
        if raw_logits.size > 0 and (raw_logits.min() < 0.0 or raw_logits.max() > 1.0):
            probs = 1.0 / (1.0 + np.exp(-np.clip(raw_logits, -30.0, 30.0)))
        else:
            probs = raw_logits

        if probs.size == 0 or raw_boxes.size == 0:
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.int32),
                [],
            )

        class_ids = np.argmax(probs, axis=-1).astype(np.int32)
        scores = probs[np.arange(len(probs)), class_ids].astype(np.float32)

        allowed_names = {c.lower() for c in self.config.target_classes} | {
            k.lower() for k in self.config.custom_class_map.keys()
        }

        kept_boxes: List[List[float]] = []
        kept_scores: List[float] = []
        kept_cids: List[int] = []
        kept_names: List[str] = []

        is_coco_91 = int(raw_logits.shape[-1]) >= 80
        # For COCO RF-DETR in person-only mode, rescue queries where person >= thresh even if furniture/bag slightly tops argmax
        if (
            is_coco_91
            and not self.class_id_to_name
            and allowed_names == {"person"}
            and self.coco_person_class_id < int(probs.shape[-1])
        ):
            person_scores = probs[:, self.coco_person_class_id]
            rescue_mask = (class_ids != self.coco_person_class_id) & (person_scores >= self.config.confidence_threshold)
            if np.any(rescue_mask):
                class_ids = np.where(rescue_mask, self.coco_person_class_id, class_ids).astype(np.int32)
                scores = np.where(rescue_mask, person_scores, scores).astype(np.float32)

        high_mask = scores >= self.config.confidence_threshold
        ref_boxes = raw_boxes[high_mask] if np.any(high_mask) else raw_boxes
        # Normalized cxcywh boxes live around [0, 1] (unmatched queries can drift >1.5); pixel boxes are >> 4.0
        is_normalized = bool(np.percentile(np.abs(ref_boxes), 95) <= 2.5) if ref_boxes.size > 0 else True
        for box, score, cid in zip(raw_boxes, scores, class_ids):
            if float(score) < self.config.confidence_threshold:
                continue
            cid_int = int(cid)
            if cid_int in self.class_id_to_name:
                cname = self.class_id_to_name[cid_int]
            elif is_coco_91:
                cname = "person" if cid_int == self.coco_person_class_id else f"class_{cid_int}"
            else:
                cname = "person" if cid_int in (0, self.coco_person_class_id) else f"class_{cid_int}"
            if allowed_names and cname.lower() not in allowed_names:
                continue

            if is_normalized:
                cx, cy, bw, bh = [float(v) for v in box]
                x1 = np.clip((cx - bw / 2.0) * orig_w, 0.0, float(orig_w))
                y1 = np.clip((cy - bh / 2.0) * orig_h, 0.0, float(orig_h))
                x2 = np.clip((cx + bw / 2.0) * orig_w, 0.0, float(orig_w))
                y2 = np.clip((cy + bh / 2.0) * orig_h, 0.0, float(orig_h))
            else:
                x1, y1, x2, y2 = [float(v) for v in box]
                x1 = float(np.clip(x1, 0.0, float(orig_w)))
                y1 = float(np.clip(y1, 0.0, float(orig_h)))
                x2 = float(np.clip(x2, 0.0, float(orig_w)))
                y2 = float(np.clip(y2, 0.0, float(orig_h)))

            box_w = x2 - x1
            box_h = y2 - y1
            min_w = max(4.0, orig_w * 0.015) if orig_w >= 200 else 4.0
            min_h = max(8.0, orig_h * 0.020) if orig_h >= 200 else 8.0
            if box_w < min_w or box_h < min_h:
                continue
            if orig_h >= 200 and (box_w / max(box_h, 1.0)) > 4.5:
                continue

            kept_boxes.append([x1, y1, x2, y2])
            kept_scores.append(float(score))
            kept_cids.append(int(cid))
            kept_names.append(cname)

        if not kept_boxes:
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.int32),
                [],
            )

        return (
            np.asarray(kept_boxes, dtype=np.float32),
            np.asarray(kept_scores, dtype=np.float32),
            np.asarray(kept_cids, dtype=np.int32),
            kept_names,
        )

    def _run_single_pass(
        self,
        frame_rgb: np.ndarray,
        orig_h: int,
        orig_w: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
        if self._rfdetr_predictor is not None:
            with self._infer_lock:
                raw_dets = self._rfdetr_predictor.predict(frame_rgb, threshold=self.config.confidence_threshold)
            boxes = np.asarray(raw_dets.xyxy, dtype=np.float32)
            scores = np.asarray(raw_dets.confidence, dtype=np.float32)
            cids = np.asarray(raw_dets.class_id, dtype=np.int32)
            raw_names = (raw_dets.data or {}).get("class_name", ["person"] * len(boxes))
            names = [str(n) for n in raw_names]
            allowed = {c.lower() for c in self.config.target_classes} | {
                k.lower() for k in self.config.custom_class_map.keys()
            }
            mask = [i for i, n in enumerate(names) if n.lower() in allowed]
            if mask:
                return boxes[mask], scores[mask], cids[mask], [names[i] for i in mask]
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.int32),
                [],
            )

        tensor = self._prepare_tensor(frame_rgb)
        lock = getattr(self, "_infer_lock", None)
        if lock is not None:
            with lock:
                outputs = self._ort_session.run(None, {self._input_name: tensor})
        else:
            outputs = self._ort_session.run(None, {self._input_name: tensor})
        return self._decode_onnx_outputs(outputs, orig_h, orig_w)

    def detect(self, frame_bgr: np.ndarray) -> DetectionBatch:
        """Run VEXDET RF-DETR ONNX detection with 4:3 DVR un-squishing, low-light boost, and WBF."""
        orig_h, orig_w = frame_bgr.shape[:2]
        in_h, in_w = self._input_hw
        is_anamorphic_dvr = (
            self._rfdetr_predictor is None
            and orig_w == 960
            and orig_h == 1080
            and in_w == in_h
            and in_h >= 400
        )
        lb_h = 0
        lb_pad_y = 0
        if is_anamorphic_dvr:
            # 1080N DVR frames are 4:3 rooms squeezed into 960x1080; un-squish to exact 4:3 letterbox
            lb_h = max(2, int(round(in_w * 0.75)) & ~1)
            lb_pad_y = max(0, (in_h - lb_h) // 2)
            resized_4x3 = cv2.resize(frame_bgr, (in_w, lb_h), interpolation=cv2.INTER_LINEAR)
            work_bgr = np.full((in_h, in_w, 3), 114, dtype=np.uint8)
            work_bgr[lb_pad_y : lb_pad_y + lb_h, 0:in_w] = resized_4x3
            raw_luma = float(np.mean(resized_4x3[::4, ::4]))
            dec_h, dec_w = in_h, in_w
        elif self._rfdetr_predictor is None and (orig_h > in_h or orig_w > in_w):
            work_bgr = cv2.resize(frame_bgr, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
            raw_luma = float(np.mean(work_bgr[::4, ::4]))
            dec_h, dec_w = orig_h, orig_w
        else:
            work_bgr = frame_bgr
            raw_luma = float(np.mean(work_bgr[::4, ::4]))
            dec_h, dec_w = orig_h, orig_w

        frame_rgb, blur_score = self.preprocess_bgr(work_bgr)
        boxes, scores, cids, names = self._run_single_pass(frame_rgb, dec_h, dec_w)

        is_low_light = bool(self.config.enable_low_light_fusion and raw_luma < self.config.low_light_threshold)
        if self.config.enable_tta or is_low_light:
            aux_rgb = np.ascontiguousarray(np.fliplr(frame_rgb))
            if is_low_light:
                # Extra shadow-boosted flipped pass for low-light recall
                raw_rgb = np.ascontiguousarray(np.fliplr(cv2.cvtColor(work_bgr, cv2.COLOR_BGR2RGB)))
                aux_rgb = enhance_cctv_frame(raw_rgb, clip_limit=max(4.5, float(self.config.clahe_clip_limit)), tile_grid=self.config.clahe_tile_grid)

            f_boxes, f_scores, f_cids, f_names = self._run_single_pass(aux_rgb, dec_h, dec_w)
            if len(f_boxes) > 0:
                unflipped = f_boxes.copy()
                unflipped[:, 0] = float(dec_w) - f_boxes[:, 2]
                unflipped[:, 2] = float(dec_w) - f_boxes[:, 0]
                if len(boxes) > 0:
                    all_boxes = np.concatenate([boxes, unflipped], axis=0)
                    all_scores = np.concatenate([scores, f_scores], axis=0)
                    all_cids = np.concatenate([cids, f_cids], axis=0)
                    all_names = names + f_names
                    boxes, scores, cids, names = fuse_boxes_wbf(
                        all_boxes,
                        all_scores,
                        all_cids,
                        all_names,
                        iou_threshold=0.55,
                    )
                else:
                    boxes, scores, cids, names = unflipped, f_scores, f_cids, f_names

        if is_anamorphic_dvr and len(boxes) > 0:
            boxes = boxes.copy()
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]] * (float(orig_w) / float(in_w)), 0.0, float(orig_w))
            boxes[:, [1, 3]] = np.clip(
                (boxes[:, [1, 3]] - float(lb_pad_y)) * (float(orig_h) / float(lb_h)),
                0.0,
                float(orig_h),
            )
            valid_h = (boxes[:, 3] - boxes[:, 1]) >= max(8.0, orig_h * 0.020)
            if not np.all(valid_h):
                boxes = boxes[valid_h]
                scores = scores[valid_h]
                cids = cids[valid_h]
                names = [names[i] for i in range(len(names)) if valid_h[i]]

        boxes, scores, cids, names = deduplicate_detections(
            boxes=boxes,
            scores=scores,
            class_ids=cids,
            class_names=names,
            iou_threshold=self.config.dedup_iou_threshold,
        )

        return DetectionBatch(
            boxes_xyxy=boxes,
            scores=scores,
            class_ids=cids,
            class_names=names,
            blur_score=blur_score,
        )
