import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs" / "settings"))


def main() -> None:
    from ultralytics import YOLO

    data_yaml = ROOT / "dataset" / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"Не найден {data_yaml}")

    base_weights = ROOT / "weights" / "yolo26n.pt"
    if not base_weights.exists():
        candidates = list((ROOT / "weights").glob("*n.pt"))
        if not candidates:
            raise FileNotFoundError("Положите yolo26n.pt (или другую nano-модель) в weights/")
        base_weights = candidates[0]

    settings = dict(
        data=str(data_yaml),
        imgsz=416,
        batch=4,
        device="cpu",
        workers=0,
        plots=False,
        project=str(ROOT / "runs"),
    )

    model = YOLO(base_weights)
    model.train(
        **settings,
        epochs=100,
        seed=42,
        mosaic=0.35,
        scale=0.30,
        cos_lr=True,
        patience=30,
        name="student",
    )

    best = model.trainer.best
    test = YOLO(best).val(**settings, split="test", name="test")
    print(f"\nЛучшие веса: {best}")
    print(f"mAP50 на test: {test.box.map50:.3f}")


if __name__ == "__main__":
    main()