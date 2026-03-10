"""Data models for ad quality pipeline."""

from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np


def _to_native(obj):
    """Recursively convert numpy types to Python native types."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_native(v) for v in obj]
    return obj


@dataclass
class Layer1Scores:
    """Layer 1: deterministic scores from traditional CV operators."""

    sharpness: float = 0.0  # 清晰度 0-100
    color_harmony: float = 0.0  # 色彩和谐度 0-100
    lighting_quality: float = 0.0  # 光影质量 0-100
    composition: float = 0.0  # 构图 0-100
    copy_readability: float = 0.0  # 文案可读性 0-100 (需要叠加文案区域时才有意义)

    # 详细信息
    sharpness_detail: dict = field(default_factory=dict)
    color_detail: dict = field(default_factory=dict)
    lighting_detail: dict = field(default_factory=dict)
    composition_detail: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return _to_native(asdict(self))

    def summary_text(self) -> str:
        return (
            f"sharpness={self.sharpness:.1f}, "
            f"color_harmony={self.color_harmony:.1f}, "
            f"lighting_quality={self.lighting_quality:.1f}, "
            f"composition={self.composition:.1f}, "
            f"copy_readability={self.copy_readability:.1f}"
        )


@dataclass
class Layer2Result:
    """Layer 2: MLLM semantic analysis result."""

    visual_elements: list = field(default_factory=list)
    style: dict = field(default_factory=dict)
    copy_analysis: dict = field(default_factory=dict)
    product_match: dict = field(default_factory=dict)
    aesthetic_evaluation: dict = field(default_factory=dict)
    overall_score: float = 0.0
    issues: list = field(default_factory=list)
    suggestions: list = field(default_factory=list)
    raw_response: Optional[str] = None

    def to_dict(self) -> dict:
        d = _to_native(asdict(self))
        d.pop("raw_response", None)
        return d


@dataclass
class PipelineResult:
    """Combined result from both layers."""

    layer1: Layer1Scores = field(default_factory=Layer1Scores)
    layer2: Layer2Result = field(default_factory=Layer2Result)

    def to_dict(self) -> dict:
        # Build combined aesthetic report merging L1 scores with L2 qualitative feedback
        aesthetic_report = {}
        l1 = self.layer1
        l2_eval = self.layer2.aesthetic_evaluation if self.layer2.aesthetic_evaluation else {}
        for dim in ("sharpness", "color_harmony", "lighting_quality", "composition", "copy_readability"):
            entry = {"score": getattr(l1, dim, 0.0)}
            if dim in l2_eval:
                entry["comment"] = l2_eval[dim].get("comment", "")
                entry["level"] = l2_eval[dim].get("level", "")
            aesthetic_report[dim] = entry

        return {
            "aesthetic_report": aesthetic_report,
            "layer1_scores": self.layer1.to_dict(),
            "layer2_analysis": self.layer2.to_dict(),
        }
