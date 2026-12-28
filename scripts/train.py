from pathlib import Path
import os
import shutil

ROOT = Path(__file__).resolve().parent.parent

CONFIG_DIR = ROOT / "runs" / "settings"
CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(CONFIG_DIR))


def main() -> None:
    from ultralytics import YOLO

    data_yaml = ROOT / "dataset" / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"Не найден {data_yaml}")

    base_weights = ROOT / "weights" / "yolo26n.pt"
    if not base_weights.exists():
        candidates = sorted((ROOT / "weights").glob("*n.pt"))
        if not candidates:
            raise FileNotFoundError(
                "Положите yolo26n.pt (или другую nano-модель) в weights/"
            )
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

    model = YOLO(str(base_weights))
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

    best = Path(str(model.trainer.best))

    test_metrics = YOLO(str(best)).val(**settings, split="test", name="test")

    target = ROOT / "weights" / "best.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, target)

    print(f"\nЛучшие веса: {best}")
    print(f"Скопировано в: {target}")
    print(f"mAP50 на test: {test_metrics.box.map50:.3f}")
    print(f"mAP50-95 на test: {test_metrics.box.map:.3f}")


if __name__ == "__main__":
    main()