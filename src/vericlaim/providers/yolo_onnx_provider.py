"""Local CPU YOLOv8 ONNX Runtime vehicle-damage detector (VehiDE compatible)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from vericlaim.providers.base import VisionProvider

DEFAULT_VEHIDE_CLASSES: tuple[str, ...] = (
    "be_den",
    "mat_bo_phan",
    "mop_lom",
    "rach",
    "thung",
    "tray_son",
    "vo_kinh",
)

VEHIDE_LABEL_FR: dict[str, str] = {
    "be_den": "phare casse (be_den)",
    "mat_bo_phan": "piece manquante (mat_bo_phan)",
    "mop_lom": "enfoncement / bosse (mop_lom)",
    "rach": "dechirure carrosserie (rach)",
    "thung": "perforation / trou (thung)",
    "tray_son": "rayure peinture (tray_son)",
    "vo_kinh": "vitrage brise (vo_kinh)",
}

_HIGH_SEVERITY_CLASSES: frozenset[str] = frozenset(
    {
        "vo_kinh",
        "be_den",
        "mat_bo_phan",
        "thung",
        "glass_shatter",
        "lamp_broken",
        "severe_dent",
        "total_deformation",
    }
)

_ZONE_HINTS: dict[str, tuple[str, str]] = {
    "be_den": ("optique / phare", "front"),
    "vo_kinh": ("vitrage", "unspecified"),
    "mat_bo_phan": ("element carrosserie manquant", "unspecified"),
    "mop_lom": ("carrosserie (enfoncement)", "unspecified"),
    "tray_son": ("peinture / carrosserie", "unspecified"),
    "rach": ("carrosserie (dechirure)", "unspecified"),
    "thung": ("carrosserie (perforation)", "unspecified"),
    "bumper_damage": ("pare-chocs", "front"),
    "door_damage": ("portiere", "left_side"),
    "lamp_broken": ("optique / phare", "front"),
    "glass_shatter": ("vitrage", "unspecified"),
}


def format_vehide_label(raw_label: str) -> str:
    """Return readable French label for a VehiDE damage class."""
    return VEHIDE_LABEL_FR.get(raw_label, raw_label)


@dataclass(frozen=True)
class YOLODetection:
    """Single decoded bounding-box detection from YOLOv8 ONNX."""

    class_id: int
    label: str
    label_fr: str
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]
    area_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_id": self.class_id,
            "label": self.label,
            "label_fr": self.label_fr,
            "confidence": round(self.confidence, 4),
            "bbox_xyxy": list(self.bbox_xyxy),
            "area_ratio": round(self.area_ratio, 4),
        }


def load_yolo_classes(model_path: Path) -> tuple[str, ...]:
    """Load class names from companion JSON if present alongside the ONNX model."""
    classes_file = model_path.parent / "vehide_classes.json"
    if classes_file.exists():
        raw = json.loads(classes_file.read_text(encoding="utf-8"))
        if isinstance(raw, list) and all(isinstance(x, str) for x in raw):
            return tuple(raw)
    return DEFAULT_VEHIDE_CLASSES


def letterbox_image(
    image: np.ndarray,
    target_size: int = 640,
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize image preserving aspect ratio and pad to square target_size x target_size."""
    orig_h, orig_w = image.shape[:2]
    scale = min(target_size / orig_w, target_size / orig_h)
    new_w, new_h = round(orig_w * scale), round(orig_h * scale)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_w = (target_size - new_w) // 2
    pad_h = (target_size - new_h) // 2
    canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    canvas[pad_h : pad_h + new_h, pad_w : pad_w + new_w] = resized

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    nchw = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]
    return np.ascontiguousarray(nchw), scale, (pad_w, pad_h)


def decode_yolov8_output(
    output_tensor: np.ndarray,
    orig_shape: tuple[int, int],
    scale: float,
    pad_xy: tuple[int, int],
    classes: tuple[str, ...],
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
) -> list[YOLODetection]:
    """Decode raw YOLOv8 [1, 4+C, N] or [1, N, 4+C] tensor with NMS."""
    arr = np.squeeze(output_tensor, axis=0)
    if arr.ndim != 2:
        return []
    # YOLOv8 exports [4+C, N]; transpose to [N, 4+C]
    should_transpose = (arr.shape[0] == 4 + len(classes) and arr.shape[1] != 4 + len(classes)) or (
        arr.shape[0] < arr.shape[1] and arr.shape[0] < 100
    )
    if should_transpose:
        arr = arr.T

    if arr.shape[1] <= 4:
        return []

    boxes_xywh = arr[:, :4]
    class_scores = arr[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    confidences = np.max(class_scores, axis=1)

    mask = confidences >= conf_threshold
    if not np.any(mask):
        return []

    boxes_xywh = boxes_xywh[mask]
    class_ids = class_ids[mask]
    confidences = confidences[mask]

    orig_h, orig_w = orig_shape
    pad_w, pad_h = pad_xy
    img_area = max(1, orig_h * orig_w)

    nms_boxes: list[list[int]] = []
    xyxy_boxes: list[tuple[int, int, int, int]] = []
    for cx, cy, bw, bh in boxes_xywh:
        x1 = int(max(0, min(orig_w, round((cx - bw / 2 - pad_w) / scale))))
        y1 = int(max(0, min(orig_h, round((cy - bh / 2 - pad_h) / scale))))
        x2 = int(max(0, min(orig_w, round((cx + bw / 2 - pad_w) / scale))))
        y2 = int(max(0, min(orig_h, round((cy + bh / 2 - pad_h) / scale))))
        xyxy_boxes.append((x1, y1, x2, y2))
        nms_boxes.append([x1, y1, max(1, x2 - x1), max(1, y2 - y1)])

    indices = cv2.dnn.NMSBoxes(
        bboxes=nms_boxes,
        scores=confidences.tolist(),
        score_threshold=conf_threshold,
        nms_threshold=iou_threshold,
    )
    if len(indices) == 0:
        return []

    flat_indices = np.array(indices).reshape(-1).tolist()
    detections: list[YOLODetection] = []
    for idx in flat_indices:
        cid = int(class_ids[idx])
        label = classes[cid] if cid < len(classes) else f"class_{cid}"
        x1, y1, x2, y2 = xyxy_boxes[idx]
        area_ratio = max(0, x2 - x1) * max(0, y2 - y1) / img_area
        detections.append(
            YOLODetection(
                class_id=cid,
                label=label,
                label_fr=format_vehide_label(label),
                confidence=float(confidences[idx]),
                bbox_xyxy=(x1, y1, x2, y2),
                area_ratio=float(area_ratio),
            )
        )
    detections.sort(key=lambda d: d.confidence, reverse=True)
    return detections


def render_annotated_image(image_path: Path, detections: list[dict[str, Any]]) -> bytes:
    """Draw bounding boxes and readable labels onto an image and return PNG bytes."""
    raw_bytes = np.fromfile(str(image_path), dtype=np.uint8)
    image = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if image is None:
        return image_path.read_bytes()

    for det in detections:
        bbox = det.get("bbox_xyxy", [])
        if len(bbox) != 4:
            continue
        x1, y1, x2, y2 = (int(v) for v in bbox)
        label = str(det.get("label_fr") or det.get("label") or "damage")
        conf = float(det.get("confidence", 0.0))
        cv2.rectangle(image, (x1, y1), (x2, y2), (34, 48, 220), 3)
        caption = f"{label} ({conf:.2f})"
        cv2.putText(
            image,
            caption,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (34, 48, 220),
            2,
            cv2.LINE_AA,
        )

    ok, encoded = cv2.imencode(".png", image)
    return encoded.tobytes() if ok else image_path.read_bytes()


class YOLOv8VehiDEVisionProvider(VisionProvider):
    """Real local CPU vehicle-damage detector powered by ONNX Runtime and YOLOv8."""

    name = "yolov8_vehide_onnx"

    def __init__(
        self,
        model_path: Path,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        session: Any | None = None,
    ) -> None:
        self._model_path = model_path
        self._conf_threshold = conf_threshold
        self._iou_threshold = iou_threshold
        self._classes = load_yolo_classes(model_path)
        self._session = session

    def is_available(self) -> bool:
        return self._session is not None or self._model_path.exists()

    def _get_session(self) -> Any:
        if self._session is None:
            if not self._model_path.exists():
                raise FileNotFoundError(f"Modele ONNX introuvable: {self._model_path}")
            self._session = ort.InferenceSession(
                str(self._model_path),
                providers=["CPUExecutionProvider"],
            )
        return self._session

    def analyze_image(self, image_path: Path) -> dict[str, Any]:
        raw_bytes = np.fromfile(str(image_path), dtype=np.uint8)
        image = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Impossible de decoder l'image: {image_path.name}")

        session = self._get_session()
        input_meta = session.get_inputs()[0]
        input_shape = input_meta.shape
        target_size = (
            int(input_shape[2])
            if len(input_shape) >= 4 and isinstance(input_shape[2], int)
            else 640
        )

        tensor, scale, pad_xy = letterbox_image(image, target_size=target_size)
        outputs = session.run(None, {input_meta.name: tensor})
        detections = decode_yolov8_output(
            outputs[0],
            orig_shape=image.shape[:2],
            scale=scale,
            pad_xy=pad_xy,
            classes=self._classes,
            conf_threshold=self._conf_threshold,
            iou_threshold=self._iou_threshold,
        )

        if not detections:
            return {
                "zone": "aucun dommage detecte par YOLOv8",
                "zone_code": "unspecified",
                "damage_types": [],
                "severity": "none",
                "confidence": 0.78,
                "detections": [],
                "capability_note": (
                    "Detection locale YOLOv8n ONNX (VehiDE, mAP@0.5=42.1%) executee sur CPU : "
                    "aucun dommage au-dessus du seuil de confiance."
                ),
            }

        total_area = sum(d.area_ratio for d in detections)
        has_high_cls = any(d.label in _HIGH_SEVERITY_CLASSES for d in detections)
        if total_area > 0.18 or (has_high_cls and len(detections) >= 2):
            severity = "major"
        elif total_area > 0.05 or len(detections) >= 2 or has_high_cls:
            severity = "moderate"
        else:
            severity = "minor"

        top = detections[0]
        zone_label, zone_code = _ZONE_HINTS.get(
            top.label, ("zone detectee par YOLOv8", "unspecified")
        )
        damage_types_fr = sorted({d.label_fr for d in detections})

        return {
            "zone": zone_label,
            "zone_code": zone_code,
            "damage_types": damage_types_fr,
            "severity": severity,
            "confidence": round(top.confidence, 4),
            "detections": [d.to_dict() for d in detections],
            "capability_note": (
                f"Detection locale YOLOv8n ONNX (VehiDE, mAP@0.5=42.1%) sur CPU : "
                f"{len(detections)} zone(s) detectee(s) ({', '.join(damage_types_fr)})."
            ),
        }
