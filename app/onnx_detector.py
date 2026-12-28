from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from .config import ROOT, TREE_CLASS_NAME, TOY_CLASS_NAME

try:
    import yaml
except ImportError:
    yaml = None


class _CpuArray:
    def __init__(self, arr: np.ndarray):
        self._arr = arr

    def cpu(self):
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class _Boxes:
    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.xyxy = _CpuArray(xyxy)
        self.conf = _CpuArray(conf)
        self.cls = _CpuArray(cls)

    def __len__(self) -> int:
        return int(self.xyxy.numpy().shape[0])


class _ResultAdapter:
    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.boxes = _Boxes(xyxy, conf, cls)


class OnnxDetector:
    def __init__(self, onnx_path: Path | str, imgsz: int = 416) -> None:
        self.weights_path = Path(onnx_path)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        self.session = ort.InferenceSession(
            str(self.weights_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.output_name = self.session.get_outputs()[0].name

        shape = inp.shape
        if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
            self.imgsz = int(shape[2])
        else:
            self.imgsz = int(imgsz)

        self.names = self._load_names()
        self.tree_id, self.toy_id = self._resolve_ids()

    def _load_names(self) -> dict[int, str]:
        yaml_path = ROOT / "dataset" / "data.yaml"
        if yaml is not None and yaml_path.exists():
            try:
                data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
                names = data.get("names")
                if isinstance(names, list):
                    return {i: str(v) for i, v in enumerate(names)}
                if isinstance(names, dict):
                    return {int(k): str(v) for k, v in names.items()}
            except Exception:
                pass
        return {0: TOY_CLASS_NAME, 1: TREE_CLASS_NAME}

    def _resolve_ids(self) -> tuple[int, int]:
        names = self.names
        tree_id = next(
            (k for k, v in names.items() if v == TREE_CLASS_NAME),
            next((k for k, v in names.items() if "tree" in v.lower() and "toy" not in v.lower()), 1),
        )
        toy_id = next(
            (k for k, v in names.items() if v == TOY_CLASS_NAME),
            next((k for k, v in names.items() if "toy" in v.lower() or "ornament" in v.lower()), 0),
        )
        return int(tree_id), int(toy_id)

    def _letterbox(self, image: Image.Image) -> tuple[np.ndarray, float, float, float]:
        orig_w, orig_h = image.size
        scale = min(self.imgsz / orig_w, self.imgsz / orig_h)
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))

        resized = image.resize((new_w, new_h), Image.BILINEAR)
        canvas = Image.new("RGB", (self.imgsz, self.imgsz), (114, 114, 114))

        pad_x = (self.imgsz - new_w) // 2
        pad_y = (self.imgsz - new_h) // 2
        canvas.paste(resized, (pad_x, pad_y))

        arr = np.asarray(canvas, dtype=np.float32) / 255.0
        arr = arr.transpose(2, 0, 1)[None, ...]
        return arr, scale, float(pad_x), float(pad_y)

    @staticmethod
    def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> np.ndarray:
        if boxes.shape[0] == 0:
            return np.empty((0,), dtype=np.int64)

        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
        order = scores.argsort()[::-1]
        keep: list[int] = []

        while order.size > 0:
            i = int(order[0])
            keep.append(i)
            if order.size == 1:
                break

            rest = order[1:]
            xx1 = np.maximum(x1[i], x1[rest])
            yy1 = np.maximum(y1[i], y1[rest])
            xx2 = np.minimum(x2[i], x2[rest])
            yy2 = np.minimum(y2[i], y2[rest])

            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            union = areas[i] + areas[rest] - inter + 1e-7
            iou = inter / union
            order = rest[iou <= iou_thres]

        return np.array(keep, dtype=np.int64)

    def _scale_to_original(
        self,
        boxes_xyxy: np.ndarray,
        orig_w: int,
        orig_h: int,
        scale: float,
        pad_x: float,
        pad_y: float,
    ) -> np.ndarray:
        if boxes_xyxy.shape[0] == 0:
            return boxes_xyxy

        boxes = boxes_xyxy.astype(np.float32).copy()
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / scale
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / scale
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(orig_w))
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(orig_h))
        return boxes

    @staticmethod
    def _looks_like_end2end(cand: np.ndarray) -> bool:
        if cand.ndim != 2 or cand.shape[1] != 6 or cand.shape[0] == 0:
            return False

        x1, y1, x2, y2 = cand[:, 0], cand[:, 1], cand[:, 2], cand[:, 3]
        cls_col = cand[:, 5]

        xyxy_like = bool(np.mean((x2 >= x1 - 1e-3) & (y2 >= y1 - 1e-3)) > 0.9)
        int_cls = bool(
            np.all(np.isclose(cls_col, np.round(cls_col), atol=1e-3))
            and np.all((cls_col >= -1) & (cls_col < 100))
        )
        return xyxy_like and int_cls

    def _predict_end2end(
        self,
        cand: np.ndarray,
        confidence: float,
        orig_w: int,
        orig_h: int,
        scale: float,
        pad_x: float,
        pad_y: float,
    ):
        boxes = cand[:, :4].astype(np.float32)
        scores = cand[:, 4].astype(np.float32)
        class_ids = np.round(cand[:, 5]).astype(np.int64)

        if boxes.size and float(np.max(boxes)) <= 1.5:
            boxes = boxes * float(self.imgsz)

        mask = (
            (scores >= float(confidence))
            & (class_ids >= 0)
            & (class_ids < len(self.names))
        )
        boxes = boxes[mask]
        scores = scores[mask]
        class_ids = class_ids[mask]

        if boxes.shape[0] == 0:
            return _ResultAdapter(
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
            )

        boxes = self._scale_to_original(boxes, orig_w, orig_h, scale, pad_x, pad_y)
        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])

        return _ResultAdapter(
            boxes[valid].astype(np.float32),
            scores[valid].astype(np.float32),
            class_ids[valid].astype(np.int64),
        )

    def _predict_raw(
        self,
        raw: np.ndarray,
        confidence: float,
        iou: float,
        orig_w: int,
        orig_h: int,
        scale: float,
        pad_x: float,
        pad_y: float,
    ):
        if raw.shape[0] < raw.shape[1]:
            preds = raw.T
        else:
            preds = raw

        boxes_cxcywh = preds[:, :4].astype(np.float32)
        cls_scores = preds[:, 4:].astype(np.float32)

        class_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(cls_scores.shape[0]), class_ids]

        mask = scores >= float(confidence)
        if not np.any(mask):
            return _ResultAdapter(
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
            )

        boxes_cxcywh = boxes_cxcywh[mask]
        scores = scores[mask]
        class_ids = class_ids[mask]

        cx, cy, w, h = boxes_cxcywh[:, 0], boxes_cxcywh[:, 1], boxes_cxcywh[:, 2], boxes_cxcywh[:, 3]
        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        x2 = cx + w / 2.0
        y2 = cy + h / 2.0
        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

        boxes_xyxy = self._scale_to_original(boxes_xyxy, orig_w, orig_h, scale, pad_x, pad_y)
        keep = self._nms(boxes_xyxy, scores, float(iou))

        return _ResultAdapter(
            boxes_xyxy[keep].astype(np.float32),
            scores[keep].astype(np.float32),
            class_ids[keep].astype(np.int64),
        )

    def predict(
        self,
        image: Image.Image,
        confidence: float = 0.25,
        imgsz: int | None = None,
        iou: float = 0.65,
    ):
        orig_w, orig_h = image.size
        inp, scale, pad_x, pad_y = self._letterbox(image)

        raw = self.session.run([self.output_name], {self.input_name: inp})[0]
        if raw.ndim == 3:
            raw = raw[0]

        if raw.shape[1] == 6 and self._looks_like_end2end(raw):
            return self._predict_end2end(
                raw, confidence, orig_w, orig_h, scale, pad_x, pad_y
            )

        if raw.shape[0] == 6 and self._looks_like_end2end(raw.T):
            return self._predict_end2end(
                raw.T, confidence, orig_w, orig_h, scale, pad_x, pad_y
            )

        return self._predict_raw(
            raw, confidence, iou, orig_w, orig_h, scale, pad_x, pad_y
        )