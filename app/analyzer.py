from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .config import (
    HIGH_DENSITY_BBOX,
    LARGE_TOY_LINEAR_RATIO,
    LOW_DENSITY_BBOX,
    SMALL_TOY_LINEAR_RATIO,
    TREE_CENTER_TOLERANCE,
    UNEVEN_CV_THRESHOLD,
)

COLOR_RU = {
    "red": "красный",
    "gold": "золотой",
    "silver": "серебристый",
    "blue": "синий",
    "green": "зелёный",
    "other": "другой",
}


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls: int

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0


def parse_result_boxes(result) -> list[Box]:
    out: list[Box] = []
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return out

    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    clss = boxes.cls.cpu().numpy().astype(int)

    for (x1, y1, x2, y2), conf, cls_id in zip(xyxy, confs, clss):
        out.append(Box(float(x1), float(y1), float(x2), float(y2), float(conf), int(cls_id)))
    return out


def _pick_main_tree(tree_boxes: list[Box]) -> Box | None:
    if not tree_boxes:
        return None
    return max(tree_boxes, key=lambda b: (round(b.area, 1), b.conf))


def _rgb_to_hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    maxc = np.max(rgb, axis=-1)
    minc = np.min(rgb, axis=-1)
    v = maxc
    deltac = maxc - minc
    s = np.where(maxc > 1e-6, deltac / np.maximum(maxc, 1e-6), 0.0)

    h = np.zeros_like(maxc)
    mask = deltac > 1e-6
    rc = np.where(mask, (maxc - r) / np.maximum(deltac, 1e-6), 0.0)
    gc = np.where(mask, (maxc - g) / np.maximum(deltac, 1e-6), 0.0)
    bc = np.where(mask, (maxc - b) / np.maximum(deltac, 1e-6), 0.0)

    h = np.where(mask & (r == maxc), bc - gc, h)
    h = np.where(mask & (g == maxc), 2.0 + rc - bc, h)
    h = np.where(mask & (b == maxc), 4.0 + gc - rc, h)
    h = (h / 6.0) % 1.0
    return h, s, v


def classify_toy_color(image: Image.Image | None, box: Box) -> str:
    if image is None or box.width < 6 or box.height < 6:
        return "other"

    # Центральная часть рамки, чтобы не захватить хвою по краям
    mx = box.width * 0.25
    my = box.height * 0.25
    x1 = max(0, int(box.x1 + mx))
    y1 = max(0, int(box.y1 + my))
    x2 = min(image.width, int(box.x2 - mx))
    y2 = min(image.height, int(box.y2 - my))
    if x2 <= x1 or y2 <= y1:
        return "other"

    crop = np.asarray(image.crop((x1, y1, x2, y2)), dtype=np.float32) / 255.0
    if crop.size == 0:
        return "other"

    h, s, v = _rgb_to_hsv(crop)
    valid = v >= 0.14

    counts = {k: 0 for k in ("red", "gold", "silver", "blue", "green", "other")}

    # Красный / бордовый
    red_mask = valid & ((h <= 0.06) | (h >= 0.93)) & (s >= 0.30)
    # Золотой / жёлтый / оранжевый
    gold_mask = valid & (h > 0.06) & (h <= 0.20) & (s >= 0.20) & (v >= 0.22)
    # Зелёный (игрушка; хвою стараемся отсечь центральным кропом)
    green_mask = valid & (h > 0.20) & (h <= 0.45) & (s >= 0.28)
    # Синий / голубой
    blue_mask = valid & (h > 0.52) & (h <= 0.75) & (s >= 0.25)
    # Серебристый / белый: низкая насыщенность и достаточная яркость
    silver_mask = valid & (s < 0.22) & (v >= 0.42)

    counts["red"] = int(red_mask.sum())
    counts["gold"] = int(gold_mask.sum())
    counts["green"] = int(green_mask.sum())
    counts["blue"] = int(blue_mask.sum())
    counts["silver"] = int(silver_mask.sum())

    total_classified = (
        counts["red"] + counts["gold"] + counts["green"]
        + counts["blue"] + counts["silver"]
    )
    counts["other"] = max(0, int(valid.sum()) - total_classified)

    # Если зелёных пикселей явно больше половины, скорее всего, это хвоя,
    # а не зелёная игрушка — игнорируем их при выборе
    if counts["green"] > 0.55 * max(1, int(valid.sum())):
        counts["green"] = 0

    return max(counts, key=counts.get)


def analyze(
    boxes: list[Box],
    image_size: tuple[int, int],
    tree_id: int,
    toy_id: int,
    image: Image.Image | None = None,
) -> dict:
    w_img, h_img = image_size

    trees = [b for b in boxes if b.cls == tree_id]
    toys = [b for b in boxes if b.cls == toy_id]

    main_tree = _pick_main_tree(trees)
    tree_detected = main_tree is not None

    if main_tree is not None:
        tx1, ty1, tx2, ty2 = main_tree.x1, main_tree.y1, main_tree.x2, main_tree.y2
        tree_conf = main_tree.conf
        fallback = False
    else:
        tx1, ty1, tx2, ty2 = 0.0, 0.0, float(w_img), float(h_img)
        tree_conf = 0.0
        fallback = True

    tree_w = max(1.0, tx2 - tx1)
    tree_h = max(1.0, ty2 - ty1)
    tree_area_bbox = tree_w * tree_h
    tree_area_crown = 0.5 * tree_area_bbox

    margin_x = tree_w * TREE_CENTER_TOLERANCE
    margin_y = tree_h * TREE_CENTER_TOLERANCE
    valid_toys = [
        t for t in toys
        if (tx1 - margin_x <= t.cx <= tx2 + margin_x)
        and (ty1 - margin_y <= t.cy <= ty2 + margin_y)
    ]

    toy_area_total = float(sum(t.area for t in valid_toys))
    density_bbox = toy_area_total / tree_area_bbox * 100.0
    density_crown = toy_area_total / max(1.0, tree_area_crown) * 100.0

    # Размерный состав: линейный размер / ширина ёлки
    ref_len = tree_w if tree_detected else float(min(w_img, h_img))
    small = medium = large = 0
    rel_areas: list[float] = []
    rel_sizes: list[float] = []

    for t in valid_toys:
        rel_area = t.area / tree_area_bbox * 100.0
        rel_areas.append(rel_area)

        d = math.sqrt(max(1.0, t.area))
        rel_size = d / max(1.0, ref_len) * 100.0
        rel_sizes.append(rel_size)

        if rel_size < SMALL_TOY_LINEAR_RATIO * 100.0:
            small += 1
        elif rel_size > LARGE_TOY_LINEAR_RATIO * 100.0:
            large += 1
        else:
            medium += 1

    avg_rel_area = float(np.mean(rel_areas)) if rel_areas else 0.0
    avg_rel_size = float(np.mean(rel_sizes)) if rel_sizes else 0.0

    # Цветовой анализ
    color_counter = {k: 0 for k in ("red", "gold", "silver", "blue", "green", "other")}
    for t in valid_toys:
        c = classify_toy_color(image, t)
        color_counter[c] = color_counter.get(c, 0) + 1

    if valid_toys:
        dominant_color = max(color_counter, key=color_counter.get)
        dominant_share = color_counter[dominant_color] / len(valid_toys) * 100.0
    else:
        dominant_color = "other"
        dominant_share = 0.0

    # Ярусы
    tier_counts = [0, 0, 0]
    tier_areas = [0.0, 0.0, 0.0]

    for t in valid_toys:
        rel_y = (t.cy - ty1) / tree_h
        if rel_y < 1 / 3:
            idx = 0
        elif rel_y < 2 / 3:
            idx = 1
        else:
            idx = 2
        tier_counts[idx] += 1
        tier_areas[idx] += t.area

    crown_tier_areas = [
        tree_area_crown * (1 / 9),
        tree_area_crown * (3 / 9),
        tree_area_crown * (5 / 9),
    ]
    tier_densities = [
        tier_areas[i] / max(1.0, crown_tier_areas[i]) * 100.0
        for i in range(3)
    ]

    if valid_toys:
        arr = np.array(tier_densities, dtype=float)
        mean_d = float(arr.mean())
        std_d = float(arr.std())
        cv = std_d / mean_d if mean_d > 1e-6 else 0.0
    else:
        cv = 0.0

    tier_names = ["верх", "середина", "низ"]
    dominant_idx = int(np.argmax(tier_areas)) if valid_toys else 0
    dominant_tier_share = (tier_areas[dominant_idx] / max(1e-6, toy_area_total)) if valid_toys else 0.0

    if not tree_detected:
        risk_level = "no_tree"
        status = "Ёлка не обнаружена, расчёт выполнен по площади кадра"
    elif len(valid_toys) == 0:
        risk_level = "no_toys"
        status = "Игрушки на ёлке не обнаружены"
    elif density_bbox < LOW_DENSITY_BBOX:
        risk_level = "low"
        status = "Низкая плотность украшения"
    elif density_bbox > HIGH_DENSITY_BBOX:
        risk_level = "overload"
        status = "Высокая плотность украшения (возможен перегруз)"
    elif cv > UNEVEN_CV_THRESHOLD or dominant_tier_share > 0.70:
        risk_level = "uneven"
        status = f"Неравномерное украшение: смещение к зоне «{tier_names[dominant_idx]}»"
    else:
        risk_level = "ok"
        status = "Сбалансированное равномерное украшение"

    return {
        "tree_detected": tree_detected,
        "tree_box": (
            {
                "x1": round(tx1, 1),
                "y1": round(ty1, 1),
                "x2": round(tx2, 1),
                "y2": round(ty2, 1),
                "confidence": round(tree_conf, 3),
            }
            if tree_detected else None
        ),
        "fallback_to_image_area": fallback,
        "image_size": [int(w_img), int(h_img)],
        "toys_total_detected": len(toys),
        "toys_on_tree": len(valid_toys),
        "toy_area_px": round(toy_area_total, 1),
        "tree_area_bbox_px": round(tree_area_bbox, 1),
        "tree_area_crown_px": round(tree_area_crown, 1),
        "density_bbox_percent": round(density_bbox, 2),
        "density_crown_percent": round(density_crown, 2),
        "uniformity_cv": round(cv, 3),
        "size_stats": {
            "small": small,
            "medium": medium,
            "large": large,
            "avg_toy_area_percent": round(avg_rel_area, 2),
            "avg_toy_size_percent": round(avg_rel_size, 2),
        },
        "color_stats": {
            "by_color": color_counter,
            "dominant_color": dominant_color,
            "dominant_color_ru": COLOR_RU.get(dominant_color, "другой"),
            "dominant_color_share": round(dominant_share, 1),
        },
        "tiers": {
            "top": {
                "count": tier_counts[0],
                "toy_area_px": round(tier_areas[0], 1),
                "tier_density_percent": round(tier_densities[0], 2),
            },
            "middle": {
                "count": tier_counts[1],
                "toy_area_px": round(tier_areas[1], 1),
                "tier_density_percent": round(tier_densities[1], 2),
            },
            "bottom": {
                "count": tier_counts[2],
                "toy_area_px": round(tier_areas[2], 1),
                "tier_density_percent": round(tier_densities[2], 2),
            },
        },
        "status": status,
        "risk_level": risk_level,
    }