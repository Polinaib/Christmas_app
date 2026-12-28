from __future__ import annotations

import base64
import gc
import logging
import os
from io import BytesIO
from pathlib import Path
from typing import Annotated

import uvicorn
from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image, ImageOps
from PIL.Image import open as open_image

from .analyzer import analyze, parse_result_boxes
from .config import (
    DEFAULT_CONFIDENCE,
    DEFAULT_IMGSZ,
    DEFAULT_IOU,
    ROOT,
    STATIC_DIR,
    TEMPLATES_DIR,
    find_weights,
)
from .schemas import DetectResponse, HealthResponse
from .visualizer import draw_annotations

CONFIG_DIR = ROOT / "runs" / "settings"
CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(CONFIG_DIR))

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_IMAGE_SIDE = 1024

logger = logging.getLogger("uvicorn.error")


def _get_detector_names(detector) -> dict[int, str]:
    if hasattr(detector, "names") and detector.names:
        return {int(k): str(v) for k, v in detector.names.items()}
    if hasattr(detector, "model") and hasattr(detector.model, "names"):
        return {int(k): str(v) for k, v in detector.model.names.items()}
    return {}


def create_app(weights: Path | None = None, imgsz: int = DEFAULT_IMGSZ) -> FastAPI:
    weights_path = weights or find_weights()

    if weights_path.suffix.lower() == ".onnx":
        from .onnx_detector import OnnxDetector
        detector = OnnxDetector(weights_path, imgsz=imgsz)
    else:
        from .detector import Detector
        detector = Detector(weights_path, imgsz=imgsz)

    app = FastAPI(
        title="Christmas Tree Density API",
        description="Детектирование новогодних игрушек и оценка плотности украшения ёлки",
        version="1.0.0",
    )
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

    @app.get("/")
    def index(request: Request):
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"imgsz": imgsz},
        )

    @app.get("/health", response_model=HealthResponse)
    def health():
        return {
            "status": "ok",
            "weights": str(weights_path),
            "imgsz": imgsz,
            "classes": {"tree": detector.tree_id, "toy": detector.toy_id},
            "names": _get_detector_names(detector),
        }

    @app.get("/.well-known/appspecific/com.chrome.devtools.json", include_in_schema=False)
    def chrome_devtools_probe():
        return {}

    @app.post("/detect", response_model=DetectResponse)
    def detect(
        photo: Annotated[bytes, Body(media_type="application/octet-stream")],
        confidence: Annotated[float, Query(ge=0.01, le=1.0)] = DEFAULT_CONFIDENCE,
        iou: Annotated[float, Query(ge=0.1, le=0.95)] = DEFAULT_IOU,
    ):
        if not photo:
            raise HTTPException(400, "Пустой файл изображения.")
        if len(photo) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Файл слишком большой (максимум 5 МБ).")

        logger.info("detect start: bytes=%s", len(photo))

        try:
            with open_image(BytesIO(photo), formats=("JPEG", "PNG")) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError):
            raise HTTPException(
                400, "Не удалось открыть фото. Выберите корректный JPG или PNG."
            ) from None

        photo = b""

        if max(image.size) > MAX_IMAGE_SIDE:
            ratio = MAX_IMAGE_SIDE / max(image.size)
            new_size = (
                max(1, int(image.width * ratio)),
                max(1, int(image.height * ratio)),
            )
            image = image.resize(new_size, Image.Resampling.LANCZOS)

        try:
            result = detector.predict(image, confidence=confidence, iou=iou, imgsz=imgsz)
            boxes = parse_result_boxes(result)
            report = analyze(
                boxes,
                image.size,
                detector.tree_id,
                detector.toy_id,
                image=image,
            )

            vis = draw_annotations(image, boxes, report, detector.tree_id, detector.toy_id)
            buf = BytesIO()
            vis.save(buf, format="JPEG", quality=85)

            out = {
                "count": report["toys_on_tree"],
                "confidence": confidence,
                "imgsz": imgsz,
                "analysis": report,
                "image": base64.b64encode(buf.getvalue()).decode("ascii"),
            }
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("detect failed")
            raise HTTPException(500, f"Ошибка обработки изображения: {exc}") from None
        finally:
            gc.collect()

        logger.info("detect done: toys=%s", out["count"])
        return out

    return app


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--student", action="store_true")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    parser.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    args = parser.parse_args()

    app = create_app(find_weights(prefer_student=args.student), imgsz=args.imgsz)
    uvicorn.run(app, host=args.host, port=args.port)