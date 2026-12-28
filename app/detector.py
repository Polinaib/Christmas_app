from __future__ import annotations

import os
from pathlib import Path

from .config import ROOT, TREE_CLASS_NAME, TOY_CLASS_NAME

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs" / "settings"))


class Detector:
    def __init__(self, weights_path: Path, imgsz: int = 416) -> None:
        from ultralytics import YOLO

        self.weights_path = Path(weights_path)
        self.imgsz = int(imgsz)
        self.model = YOLO(str(self.weights_path))
        self.tree_id, self.toy_id = self._resolve_ids()

    @property
    def names(self) -> dict[int, str]:
        return {int(k): str(v) for k, v in self.model.names.items()}

    def _resolve_ids(self) -> tuple[int, int]:
        names = self.names
        tree_id = next(
            (k for k, v in names.items() if v == TREE_CLASS_NAME),
            next((k for k, v in names.items() if "tree" in v.lower() and "toy" not in v.lower()), 0),
        )
        toy_id = next(
            (k for k, v in names.items() if v == TOY_CLASS_NAME),
            next((k for k, v in names.items() if "toy" in v.lower() or "ornament" in v.lower()), 1),
        )
        return int(tree_id), int(toy_id)

    def predict(self, image, confidence: float = 0.25, imgsz: int | None = None, iou: float = 0.65):
        size = int(imgsz) if imgsz is not None else self.imgsz
        return self.model.predict(
            image,
            conf=float(confidence),
            iou=float(iou),
            imgsz=size,
            device="cpu",
            verbose=False,
        )[0]