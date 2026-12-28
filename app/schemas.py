from typing import Literal
from pydantic import BaseModel, Field


class TreeBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float


class SizeStats(BaseModel):
    small: int
    medium: int
    large: int
    avg_toy_area_percent: float
    avg_toy_size_percent: float = 0.0


class ColorStats(BaseModel):
    by_color: dict[str, int]
    dominant_color: str
    dominant_color_ru: str
    dominant_color_share: float


class TierStats(BaseModel):
    count: int
    toy_area_px: float
    tier_density_percent: float


class Tiers(BaseModel):
    top: TierStats
    middle: TierStats
    bottom: TierStats


class AnalysisReport(BaseModel):
    tree_detected: bool
    tree_box: TreeBox | None
    fallback_to_image_area: bool
    image_size: list[int]
    toys_total_detected: int
    toys_on_tree: int
    toy_area_px: float
    tree_area_bbox_px: float
    tree_area_crown_px: float
    density_bbox_percent: float = Field(
        description="Суммарная площадь игрушек / площадь bbox ёлки"
    )
    density_crown_percent: float = Field(
        description="Суммарная площадь игрушек / оценка площади конуса (0.5*w*h)"
    )
    uniformity_cv: float
    size_stats: SizeStats
    color_stats: ColorStats
    tiers: Tiers
    status: str
    risk_level: Literal["ok", "low", "uneven", "overload", "no_toys", "no_tree"]


class DetectResponse(BaseModel):
    count: int
    confidence: float
    imgsz: int
    analysis: AnalysisReport
    image: str


class HealthResponse(BaseModel):
    status: str
    weights: str
    imgsz: int
    classes: dict[str, int]
    names: dict[int, str]