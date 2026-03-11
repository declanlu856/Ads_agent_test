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


# ---------------------------------------------------------------------------
#  Layer 1: Traditional CV (image only)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
#  Layer 2: MLLM analysis results (image — kept for backward compatibility)
# ---------------------------------------------------------------------------

@dataclass
class Layer2Result:
    """Layer 2: MLLM semantic analysis result (image)."""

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


# ---------------------------------------------------------------------------
#  Dimension score: reusable scored-dimension structure
# ---------------------------------------------------------------------------

@dataclass
class DimensionScore:
    """A single scored dimension with comment."""
    name: str = ""
    score: float = 0.0  # 0-100
    comment: str = ""
    level: str = ""  # good / acceptable / poor
    sub_scores: dict = field(default_factory=dict)  # optional sub-metrics

    def to_dict(self) -> dict:
        return _to_native(asdict(self))


# ---------------------------------------------------------------------------
#  Text Ad Report
# ---------------------------------------------------------------------------

@dataclass
class TextReport:
    """MLLM analysis report for text-only ad copy."""

    # 各维度评分
    dimensions: dict = field(default_factory=dict)  # name -> DimensionScore.to_dict()
    overall_score: float = 0.0
    issues: list = field(default_factory=list)
    suggestions: list = field(default_factory=list)
    raw_response: Optional[str] = None

    def to_dict(self) -> dict:
        d = _to_native(asdict(self))
        d.pop("raw_response", None)
        return d


# ---------------------------------------------------------------------------
#  Image Ad Report
# ---------------------------------------------------------------------------

@dataclass
class ImageReport:
    """MLLM analysis report for image ad."""

    # 各维度评分
    dimensions: dict = field(default_factory=dict)  # name -> DimensionScore.to_dict()
    visual_elements: list = field(default_factory=list)
    style: dict = field(default_factory=dict)
    overall_score: float = 0.0
    issues: list = field(default_factory=list)
    suggestions: list = field(default_factory=list)
    raw_response: Optional[str] = None

    def to_dict(self) -> dict:
        d = _to_native(asdict(self))
        d.pop("raw_response", None)
        return d


# ---------------------------------------------------------------------------
#  Video Ad Report
# ---------------------------------------------------------------------------

@dataclass
class VideoReport:
    """MLLM analysis report for video ad."""

    # 四大分析层
    visual_content: dict = field(default_factory=dict)     # 视觉内容层
    temporal_structure: dict = field(default_factory=dict)  # 时序结构层
    audio_layer: dict = field(default_factory=dict)         # 音频层
    emotion_perception: dict = field(default_factory=dict)  # 情感与感知层

    overall_score: float = 0.0
    issues: list = field(default_factory=list)
    suggestions: list = field(default_factory=list)

    # 中间产物（可选保留用于调试）
    keyframe_descriptions: list = field(default_factory=list)
    transcript: str = ""
    raw_response: Optional[str] = None

    def to_dict(self) -> dict:
        d = _to_native(asdict(self))
        d.pop("raw_response", None)
        d.pop("keyframe_descriptions", None)
        d.pop("transcript", None)
        return d


# ---------------------------------------------------------------------------
#  Pipeline Result (unified)
# ---------------------------------------------------------------------------

@dataclass
class PipelineResult:
    """Combined result from all layers."""

    layer1: Optional[Layer1Scores] = None
    # Legacy image MLLM result (backward compat)
    layer2: Optional[Layer2Result] = None

    # Independent reports
    text_report: Optional[TextReport] = None
    image_report: Optional[ImageReport] = None
    video_report: Optional[VideoReport] = None

    def to_dict(self) -> dict:
        """Generate a unified report structured by sections."""
        report = {}
        section_scores = []

        # ── Section 1: 文案分析报告 ──
        if self.text_report:
            section = {
                "section": "文案分析报告",
                "overall_score": self.text_report.overall_score,
                "dimensions": self.text_report.dimensions,
                "issues": self.text_report.issues,
                "suggestions": self.text_report.suggestions,
            }
            report["text_report"] = section
            section_scores.append(("文案", self.text_report.overall_score))

        # ── Section 2: 图片分析报告 ──
        if self.image_report:
            section = {
                "section": "图片分析报告",
                "overall_score": self.image_report.overall_score,
                "dimensions": self.image_report.dimensions,
                "visual_elements": self.image_report.visual_elements,
                "style": self.image_report.style,
                "issues": self.image_report.issues,
                "suggestions": self.image_report.suggestions,
            }
            # Attach Layer 1 traditional CV scores if available
            if self.layer1:
                section["traditional_cv_scores"] = self.layer1.to_dict()
            report["image_report"] = section
            section_scores.append(("图片", self.image_report.overall_score))

        # ── Section 3: 视频分析报告 ──
        if self.video_report:
            section = {
                "section": "视频分析报告",
                "overall_score": self.video_report.overall_score,
                "visual_content": self.video_report.visual_content,
                "temporal_structure": self.video_report.temporal_structure,
                "audio_layer": self.video_report.audio_layer,
                "emotion_perception": self.video_report.emotion_perception,
                "issues": self.video_report.issues,
                "suggestions": self.video_report.suggestions,
            }
            report["video_report"] = section
            section_scores.append(("视频", self.video_report.overall_score))

        # ── Summary: 综合总览 ──
        if section_scores:
            avg_score = sum(s for _, s in section_scores) / len(section_scores)
            report["summary"] = {
                "section": "综合总览",
                "sections_analyzed": [name for name, _ in section_scores],
                "section_scores": {name: score for name, score in section_scores},
                "overall_score": round(avg_score, 1),
                "all_issues": self._collect_all("issues"),
                "all_suggestions": self._collect_all("suggestions"),
            }

        return report

    def _collect_all(self, field_name: str) -> list:
        """Collect issues or suggestions from all available reports."""
        items = []
        for label, rpt in [
            ("文案", self.text_report),
            ("图片", self.image_report),
            ("视频", self.video_report),
        ]:
            if rpt is None:
                continue
            for item in getattr(rpt, field_name, []):
                items.append({"source": label, "content": item})
        return items

    def to_report_text(self) -> str:
        """Generate a human-readable text report."""
        lines = []
        lines.append("=" * 60)
        lines.append("          广告素材质量评估报告")
        lines.append("=" * 60)

        # ── Text ──
        if self.text_report:
            lines.append("")
            lines.append("─" * 60)
            lines.append("  📝 板块一：文案分析报告")
            lines.append("─" * 60)
            lines.append(f"  综合评分: {self.text_report.overall_score}/100")
            lines.append("")
            for name, dim in self.text_report.dimensions.items():
                score = dim.get("score", 0)
                level = dim.get("level", "")
                comment = dim.get("comment", "")
                lines.append(f"  [{name}] {score}/100 ({level})")
                if comment:
                    lines.append(f"    {comment}")
                sub = dim.get("sub_scores", {})
                for sk, sv in sub.items():
                    if isinstance(sv, (int, float)):
                        lines.append(f"      - {sk}: {sv}")
            if self.text_report.issues:
                lines.append("")
                lines.append("  问题:")
                for issue in self.text_report.issues:
                    lines.append(f"    ⚠ {issue}")
            if self.text_report.suggestions:
                lines.append("  建议:")
                for sug in self.text_report.suggestions:
                    lines.append(f"    → {sug}")

        # ── Image ──
        if self.image_report:
            lines.append("")
            lines.append("─" * 60)
            lines.append("  🖼 板块二：图片分析报告")
            lines.append("─" * 60)
            lines.append(f"  综合评分: {self.image_report.overall_score}/100")
            if self.layer1:
                lines.append(f"  传统CV指标: {self.layer1.summary_text()}")
            lines.append("")
            for name, dim in self.image_report.dimensions.items():
                score = dim.get("score", 0)
                level = dim.get("level", "")
                comment = dim.get("comment", "")
                lines.append(f"  [{name}] {score}/100 ({level})")
                if comment:
                    lines.append(f"    {comment}")
                sub = dim.get("sub_scores", {})
                for sk, sv in sub.items():
                    if isinstance(sv, (int, float)):
                        lines.append(f"      - {sk}: {sv}")
            if self.image_report.issues:
                lines.append("")
                lines.append("  问题:")
                for issue in self.image_report.issues:
                    lines.append(f"    ⚠ {issue}")
            if self.image_report.suggestions:
                lines.append("  建议:")
                for sug in self.image_report.suggestions:
                    lines.append(f"    → {sug}")

        # ── Video ──
        if self.video_report:
            lines.append("")
            lines.append("─" * 60)
            lines.append("  🎬 板块三：视频分析报告")
            lines.append("─" * 60)
            lines.append(f"  综合评分: {self.video_report.overall_score}/100")
            lines.append("")
            for layer_name, layer_label in [
                ("visual_content", "视觉内容层"),
                ("temporal_structure", "时序结构层"),
                ("audio_layer", "音频层"),
                ("emotion_perception", "情感与感知层"),
            ]:
                layer_data = getattr(self.video_report, layer_name, {})
                if not layer_data:
                    continue
                score = layer_data.get("score", 0)
                level = layer_data.get("level", "")
                comment = layer_data.get("comment", "")
                lines.append(f"  【{layer_label}】 {score}/100 ({level})")
                if comment:
                    lines.append(f"    {comment}")
                for sk, sv in layer_data.get("sub_scores", {}).items():
                    if isinstance(sv, dict):
                        lines.append(f"      - {sk}: {sv.get('score', 0)}/100  {sv.get('comment', '')}")
                    elif isinstance(sv, (int, float)):
                        lines.append(f"      - {sk}: {sv}")
            if self.video_report.issues:
                lines.append("")
                lines.append("  问题:")
                for issue in self.video_report.issues:
                    lines.append(f"    ⚠ {issue}")
            if self.video_report.suggestions:
                lines.append("  建议:")
                for sug in self.video_report.suggestions:
                    lines.append(f"    → {sug}")

        # ── Summary ──
        section_scores = []
        if self.text_report:
            section_scores.append(("文案", self.text_report.overall_score))
        if self.image_report:
            section_scores.append(("图片", self.image_report.overall_score))
        if self.video_report:
            section_scores.append(("视频", self.video_report.overall_score))

        if section_scores:
            avg = sum(s for _, s in section_scores) / len(section_scores)
            lines.append("")
            lines.append("=" * 60)
            lines.append("  综合总览")
            lines.append("=" * 60)
            for name, score in section_scores:
                bar = "█" * int(score / 5) + "░" * (20 - int(score / 5))
                lines.append(f"  {name}: {bar} {score}/100")
            lines.append(f"")
            lines.append(f"  总体评分: {avg:.1f}/100")
            lines.append("=" * 60)

        return "\n".join(lines)


# ---------------------------------------------------------------------------
#  Decision Agent models
# ---------------------------------------------------------------------------

@dataclass
class AdCandidate:
    """A candidate ad to be evaluated by the decision agent."""
    ad_id: str = ""
    pipeline_result: Optional[PipelineResult] = None
    metadata: dict = field(default_factory=dict)  # campaign, audience, etc.


@dataclass
class HistoricalExample:
    """A historical ad with observed ROAS for in-context learning."""
    ad_id: str = ""
    pipeline_result: Optional[PipelineResult] = None
    roas: float = 0.0
    metadata: dict = field(default_factory=dict)


@dataclass
class DecisionResult:
    """Output of the decision agent."""
    rankings: list = field(default_factory=list)       # [{ad_id, rank, predicted_roas_tier, score_summary, reasoning}]
    best_ad_id: str = ""
    overall_reasoning: str = ""
    dimension_importance: dict = field(default_factory=dict)  # dimension -> importance weight
    raw_response: Optional[str] = None

    def to_dict(self) -> dict:
        d = _to_native(asdict(self))
        d.pop("raw_response", None)
        return d

    def to_report_text(self) -> str:
        lines = []
        lines.append("=" * 60)
        lines.append("          广告决策分析报告")
        lines.append("=" * 60)

        # Dimension importance
        if self.dimension_importance:
            lines.append("")
            lines.append("  关键维度重要性（从历史数据学习）:")
            sorted_dims = sorted(self.dimension_importance.items(), key=lambda x: x[1], reverse=True)
            for dim, weight in sorted_dims:
                bar_len = int(weight * 10) if isinstance(weight, float) and weight <= 1 else int(weight / 10)
                bar_len = max(1, min(20, bar_len))
                bar = "█" * bar_len + "░" * (10 - bar_len)
                lines.append(f"    {dim}: {bar} {weight}")

        # Rankings
        lines.append("")
        lines.append("─" * 60)
        lines.append("  排名")
        lines.append("─" * 60)
        for item in self.rankings:
            ad_id = item.get("ad_id", "?")
            rank = item.get("rank", "?")
            tier = item.get("predicted_roas_tier", "?")
            reasoning = item.get("reasoning", "")
            medal = {1: "🥇", 2: "🥈", 3: "🥉"}.get(rank, f"#{rank}")
            lines.append(f"  {medal} {ad_id}  (预测ROAS: {tier})")
            if reasoning:
                lines.append(f"      {reasoning}")
            scores = item.get("score_summary", {})
            if scores:
                parts = [f"{k}={v}" for k, v in scores.items()]
                lines.append(f"      关键指标: {', '.join(parts)}")
            lines.append("")

        # Best pick
        lines.append("─" * 60)
        lines.append(f"  推荐投放: {self.best_ad_id}")
        lines.append("─" * 60)
        if self.overall_reasoning:
            lines.append(f"  {self.overall_reasoning}")

        lines.append("=" * 60)
        return "\n".join(lines)
