from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .config import (
    HIGH_DENSITY_BBOX,
    LARGE_TOY_RATIO,
    LOW_DENSITY_BBOX,
    SMALL_TOY_RATIO,
    TREE_CENTER_TOLERANCE,
    UNEVEN_CV_THRESHOLD,
)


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


def boxes_from_yolo(result) -> tuple[list[Box], list[Box]]:
    return [], []


def parse_result_boxes(result) -> list[Box]:
    boxes_out: list[Box] = []
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return boxes_out

    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    clss = boxes.cls.cpu().numpy().astype(int)

    for (x1, y1, x2, y2), conf, cls_id in zip(xyxy, confs, clss):
        boxes_out.append(
            Box(float(x1), float(y1), float(x2), float(y2), float(conf), int(cls_id))
        )
    return boxes_out


def _pick_main_tree(tree_boxes: list[Box]) -> Box | None:
    if not tree_boxes:
        return None
    # самая большая по площади, при близкой площади — с большей уверенностью
    return max(tree_boxes, key=lambda b: (round(b.area, 1), b.conf))


def analyze(
    boxes: list[Box],
    image_size: tuple[int, int],
    tree_id: int,
    toy_id: int,
) -> dict:
    w_img, h_img = image_size
    image_area = float(w_img * h_img)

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
    # Оценка площади треугольной кроны в bbox
    tree_area_crown = 0.5 * tree_area_bbox

    # Оставляем игрушки, центр которых внутри bbox ёлки с небольшим допуском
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

    # Размерные группы относительно площади bbox ёлки
    small = medium = large = 0
    rel_areas: list[float] = []
    for t in valid_toys:
        rel = t.area / tree_area_bbox
        rel_areas.append(rel * 100.0)
        if rel < SMALL_TOY_RATIO:
            small += 1
        elif rel > LARGE_TOY_RATIO:
            large += 1
        else:
            medium += 1

    avg_rel = float(np.mean(rel_areas)) if rel_areas else 0.0

    # Ярусы: 3 равные по высоте зоны в bbox ёлки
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

    # Площади ярусов внутри треугольника (доли конуса: 1/9, 3/9, 5/9)
    crown_tier_areas = [
        tree_area_crown * (1 / 9),
        tree_area_crown * (3 / 9),
        tree_area_crown * (5 / 9),
    ]
    tier_densities = [
        tier_areas[i] / max(1.0, crown_tier_areas[i]) * 100.0
        for i in range(3)
    ]

    # Коэффициент вариации по плотностям ярусов
    if valid_toys:
        arr = np.array(tier_densities, dtype=float)
        mean_d = float(arr.mean())
        std_d = float(arr.std())
        cv = std_d / mean_d if mean_d > 1e-6 else 0.0
    else:
        cv = 0.0

    # Статус
    risk_level = "ok"
    tier_names = ["верх", "середина", "низ"]

    if not tree_detected:
        risk_level = "no_tree"
    if len(valid_toys) == 0:
        risk_level = "no_toys"
        status = "Игрушки на ёлке не обнаружены"
    else:
        dominant_idx = int(np.argmax(tier_areas))
        dominant_share = tier_areas[dominant_idx] / max(1e-6, toy_area_total)
        if density_bbox < LOW_DENSITY_BBOX:
            risk_level = "low"
            status = "Низкая плотность украшения"
        elif density_bbox > HIGH_DENSITY_BBOX:
            risk_level = "overload"
            status = "Высокая плотность украшения (возможен перегруз)"
        elif cv > UNEVEN_CV_THRESHOLD or dominant_share > 0.70:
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
            "avg_toy_area_percent": round(avg_rel, 2),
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