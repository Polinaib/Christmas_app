from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont

from .config import ROOT

EVERGREEN = (31, 59, 46)
CRANBERRY = (122, 31, 43)
VANILLA = (242, 228, 209)
CINNAMON = (139, 78, 47)
GOLD = (214, 163, 84)


def _font(size: int):
    candidates = [
        ROOT / "Ultralytics" / "Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for path in candidates:
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size)
            except OSError:
                pass
    return ImageFont.load_default()


def _dashed_line(draw: ImageDraw.ImageDraw, p1, p2, fill, width=2, dash=10, gap=7):
    x1, y1 = p1
    x2, y2 = p2
    length = max(1.0, ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5)
    dx = (x2 - x1) / length
    dy = (y2 - y1) / length
    pos = 0.0
    while pos < length:
        end = min(length, pos + dash)
        draw.line(
            [(x1 + dx * pos, y1 + dy * pos), (x1 + dx * end, y1 + dy * end)],
            fill=fill,
            width=width,
        )
        pos += dash + gap


def _label(draw: ImageDraw.ImageDraw, xy, text: str, bg, fg, font):
    x, y = xy
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad = 4
    draw.rounded_rectangle(
        [x, y - th - pad * 2, x + tw + pad * 2, y],
        radius=4,
        fill=bg,
    )
    draw.text((x + pad, y - th - pad), text, fill=fg, font=font)


def draw_annotations(
    image: Image.Image,
    boxes: list,
    analysis: dict,
    tree_id: int,
    toy_id: int,
) -> Image.Image:
    vis = image.convert("RGB").copy()
    draw = ImageDraw.Draw(vis)
    font_main = _font(16)
    font_small = _font(12)

    # Рамки
    for b in boxes:
        if b.cls == tree_id:
            color = EVERGREEN
            width = 4
            tag = f"christmas_tree {b.conf:.2f}"
            bg, fg = EVERGREEN, VANILLA
        elif b.cls == toy_id:
            color = CRANBERRY
            width = 2
            tag = f"{b.conf:.2f}"
            bg, fg = CRANBERRY, VANILLA
        else:
            continue

        draw.rectangle([b.x1, b.y1, b.x2, b.y2], outline=color, width=width)
        _label(draw, (b.x1, max(18, b.y1)), tag, bg, fg, font_small)

    # Ярусы и подпись плотности
    tbox = analysis.get("tree_box")
    if tbox:
        tx1, ty1, tx2, ty2 = tbox["x1"], tbox["y1"], tbox["x2"], tbox["y2"]
        h = ty2 - ty1
        for frac, name in ((1 / 3, "верх / mid"), (2 / 3, "середина / низ")):
            y = ty1 + h * frac
            _dashed_line(draw, (tx1, y), (tx2, y), VANILLA, width=2)
            _dashed_line(draw, (tx1, y + 1), (tx2, y + 1), CINNAMON, width=1)

        summary = (
            f"Density: {analysis['density_bbox_percent']:.1f}% (bbox) | "
            f"{analysis['density_crown_percent']:.1f}% (crown) | "
            f"CV: {analysis['uniformity_cv']:.2f}"
        )
        _label(draw, (tx1, max(34, ty1 - 6)), summary, EVERGREEN, VANILLA, font_main)

    return vis