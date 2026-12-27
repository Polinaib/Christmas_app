from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"
EXPECTED_NAMES = {"christmas_tree", "christmas_tree_toy"}


def main() -> None:
    yaml_path = DATASET / "data.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"Не найден {yaml_path}")

    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    names = data.get("names")
    if isinstance(names, list):
        names = {i: n for i, n in enumerate(names)}
    names = {int(k): str(v) for k, v in (names or {}).items()}

    if set(names.values()) != EXPECTED_NAMES:
        raise ValueError(f"В data.yaml ожидались классы {EXPECTED_NAMES}, получено {set(names.values())}")
    print("Классы:", names)

    valid_ids = set(names.keys())
    total_objects = 0

    for split in ("train", "val", "test"):
        img_dir = DATASET / "images" / split
        lbl_dir = DATASET / "labels" / split

        if not img_dir.exists():
            print(f"[{split}] папка изображений отсутствует — пропуск")
            continue
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for cache in lbl_dir.glob("*.cache"):
            cache.unlink()

        imgs = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
        lbls = {p.stem: p for p in lbl_dir.glob("*.txt")}

        missing_labels = sorted(set(imgs) - set(lbls))
        orphan_labels = sorted(set(lbls) - set(imgs))

        errors: list[str] = []
        split_objects = 0

        for stem, lbl in lbls.items():
            for line_no, raw in enumerate(lbl.read_text(encoding="utf-8").splitlines(), start=1):
                raw = raw.strip()
                if not raw:
                    continue
                parts = raw.split()
                if len(parts) != 5:
                    errors.append(f"{lbl.name}:{line_no} — не 5 полей")
                    continue
                try:
                    cls_id = int(parts[0])
                    cx, cy, w, h = map(float, parts[1:])
                except ValueError:
                    errors.append(f"{lbl.name}:{line_no} — нечисловые значения")
                    continue
                if cls_id not in valid_ids:
                    errors.append(f"{lbl.name}:{line_no} — неизвестный класс {cls_id}")
                if not all(0.0 <= v <= 1.0 for v in (cx, cy, w, h)):
                    errors.append(f"{lbl.name}:{line_no} — координаты вне 0..1")
                if w <= 0 or h <= 0:
                    errors.append(f"{lbl.name}:{line_no} — нулевой размер")
                split_objects += 1

        total_objects += split_objects
        print(f"\n[{split}] изображений: {len(imgs)}, меток: {len(lbls)}, объектов: {split_objects}")
        if missing_labels:
            print("  без меток (считаются фоном):", missing_labels[:10])
        if orphan_labels:
            print("  лишние метки:", orphan_labels[:10])
        if errors:
            print("  ошибки:")
            for e in errors[:15]:
                print("   -", e)
        else:
            print("  ошибок в метках нет")

    print(f"\nВсего объектов в датасете: {total_objects}")


if __name__ == "__main__":
    main()