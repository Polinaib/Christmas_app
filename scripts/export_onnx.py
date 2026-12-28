from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_PT = ROOT / "weights" / "best.pt"
WEIGHTS_ONNX = ROOT / "weights" / "best.onnx"


def main() -> None:
    from ultralytics import YOLO

    if not WEIGHTS_PT.exists():
        raise FileNotFoundError(f"Не найден {WEIGHTS_PT}")

    model = YOLO(str(WEIGHTS_PT))
    exported = model.export(
        format="onnx",
        imgsz=416,
        opset=12,
        simplify=True,
        dynamic=False,
        half=False,
    )

    exported_path = Path(exported)
    if exported_path.resolve() != WEIGHTS_ONNX.resolve():
        shutil.copy2(exported_path, WEIGHTS_ONNX)

    print(f"ONNX сохранён: {WEIGHTS_ONNX}")
    print(f"Размер: {WEIGHTS_ONNX.stat().st_size / (1024 * 1024):.2f} МБ")


if __name__ == "__main__":
    main()