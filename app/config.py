from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = ROOT / "templates"
STATIC_DIR = ROOT / "static"

DEFAULT_IMGSZ = 416
DEFAULT_CONFIDENCE = 0.25
DEFAULT_IOU = 0.65
SMALL_TOY_LINEAR_RATIO = 0.045  
LARGE_TOY_LINEAR_RATIO = 0.085   
COLOR_CLASSES = ("red", "gold", "silver", "blue", "green", "other")
TREE_CLASS_NAME = "christmas_tree"
TOY_CLASS_NAME = "christmas_tree_toy"

TREE_CENTER_TOLERANCE = 0.04      
SMALL_TOY_RATIO = 0.006           
LARGE_TOY_RATIO = 0.020           
LOW_DENSITY_BBOX = 3.0            
HIGH_DENSITY_BBOX = 22.0          
UNEVEN_CV_THRESHOLD = 0.55


def find_weights(prefer_student: bool = False) -> Path:
    """Ищет веса: сначала аргумент --student, потом weights/best.pt, потом runs."""
    candidates: list[Path] = []

    if prefer_student:
        candidates.extend(
            sorted(
                (ROOT / "runs").glob("student*/weights/best.pt"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
        )

    candidates.extend([
        ROOT / "weights" / "best.pt",
        ROOT / "weights" / "demo_best.pt",
        ROOT / "runs" / "student" / "weights" / "best.pt",
    ])
    candidates.extend(
        sorted(
            (ROOT / "runs").glob("**/weights/best.pt"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    )

    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(
        "Не найдены веса модели. Положите best.pt в weights/ или обучите модель."
    )