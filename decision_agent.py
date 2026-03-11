"""
Decision Agent — compare multiple ads and pick the best one for ROAS.

Uses in-context learning: you provide historical ad reports + their ROAS,
the agent learns the pattern, then ranks new candidate ads.

Usage:
    python decision_agent.py --candidates ad_a.json ad_b.json \
        --history history.json --model gpt-4o
"""

import argparse
import json
import os
import sys
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI

from models import (
    AdCandidate,
    DecisionResult,
    HistoricalExample,
    PipelineResult,
    TextReport,
    ImageReport,
    VideoReport,
)

load_dotenv()


# ---------------------------------------------------------------------------
#  Prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """你是一位资深的广告投放决策专家。你擅长根据广告素材的质量评估指标来预测广告的 ROAS（广告支出回报率）。

你将收到：
1. **历史数据**：已投放广告的质量评分 + 实际 ROAS，作为学习参考。
2. **候选广告**：待投放广告的质量评分，需要你排名并预测。

请按以下步骤思考：
1. 先分析历史数据，找出哪些维度和指标与高 ROAS 相关性最强。
2. 总结出「高 ROAS 广告」的共同特征模式。
3. 用这些模式评估每个候选广告。
4. 给出排名、预测和理由。

请输出 **严格合法的 JSON**（不要包含 markdown 代码块标记）。"""


def _format_scores_compact(report_dict: dict) -> str:
    """Extract a compact score summary from a pipeline report dict."""
    parts = []

    # Text report
    tr = report_dict.get("text_report")
    if tr:
        parts.append(f"文案综合={tr.get('overall_score', 'N/A')}")
        dims = tr.get("dimensions", {})
        for name, dim in dims.items():
            score = dim.get("score", 0) if isinstance(dim, dict) else 0
            parts.append(f"  text.{name}={score}")
            sub = dim.get("sub_scores", {}) if isinstance(dim, dict) else {}
            for sk, sv in sub.items():
                if isinstance(sv, (int, float)):
                    parts.append(f"    text.{name}.{sk}={sv}")

    # Image report
    ir = report_dict.get("image_report")
    if ir:
        parts.append(f"图片综合={ir.get('overall_score', 'N/A')}")
        dims = ir.get("dimensions", {})
        for name, dim in dims.items():
            score = dim.get("score", 0) if isinstance(dim, dict) else 0
            parts.append(f"  image.{name}={score}")
            sub = dim.get("sub_scores", {}) if isinstance(dim, dict) else {}
            for sk, sv in sub.items():
                if isinstance(sv, (int, float)):
                    parts.append(f"    image.{name}.{sk}={sv}")

    # Video report
    vr = report_dict.get("video_report")
    if vr:
        parts.append(f"视频综合={vr.get('overall_score', 'N/A')}")
        for layer_key in ("visual_content", "temporal_structure", "audio_layer", "emotion_perception"):
            layer = vr.get(layer_key, {})
            if not layer:
                continue
            parts.append(f"  video.{layer_key}={layer.get('score', 'N/A')}")
            for sk, sv in layer.get("sub_scores", {}).items():
                if isinstance(sv, dict):
                    parts.append(f"    video.{layer_key}.{sk}={sv.get('score', 'N/A')}")
                elif isinstance(sv, (int, float)):
                    parts.append(f"    video.{layer_key}.{sk}={sv}")

    return "\n".join(parts) if parts else "（无评分数据）"


def _build_user_prompt(
    candidates: list[dict],
    historical: list[dict],
) -> str:
    """Build the user prompt with ICL examples and candidates.

    Args:
        candidates: list of {ad_id, report_dict, metadata?}
        historical: list of {ad_id, report_dict, roas, metadata?}
    """
    # Historical examples
    hist_block = ""
    if historical:
        hist_block = "## 历史广告数据（已投放，有实际 ROAS）\n\n"
        for i, ex in enumerate(historical, 1):
            ad_id = ex.get("ad_id", f"History-{i}")
            roas = ex.get("roas", "N/A")
            meta = ex.get("metadata", {})
            meta_str = f"  元数据: {json.dumps(meta, ensure_ascii=False)}\n" if meta else ""
            scores = _format_scores_compact(ex.get("report", {}))
            hist_block += f"""### 历史广告 {i}: {ad_id}  |  实际 ROAS = {roas}
{meta_str}
{scores}

"""
    else:
        hist_block = "## 历史广告数据\n\n（无历史数据，请仅根据广告质量指标进行分析）\n\n"

    # Candidates
    cand_block = "## 候选广告（待排名）\n\n"
    for i, cand in enumerate(candidates, 1):
        ad_id = cand.get("ad_id", f"Candidate-{i}")
        meta = cand.get("metadata", {})
        meta_str = f"  元数据: {json.dumps(meta, ensure_ascii=False)}\n" if meta else ""
        scores = _format_scores_compact(cand.get("report", {}))
        cand_block += f"""### 候选广告 {i}: {ad_id}
{meta_str}
{scores}

"""

    # Output schema
    output_schema = """## 输出要求

请输出以下 JSON 格式：

{
  "dimension_importance": {
    "text.persuasiveness": 0.9,
    "text.attractiveness": 0.85,
    "image.creative_effectiveness": 0.8,
    "video.emotion_perception": 0.75,
    ...
  },
  "learned_patterns": "从历史数据中学到的高 ROAS 广告特征总结",
  "rankings": [
    {
      "ad_id": "Ad-A",
      "rank": 1,
      "predicted_roas_tier": "high",
      "score_summary": {"text.persuasiveness": 85, "image.creative_effectiveness": 78},
      "strengths": ["优势1", "优势2"],
      "weaknesses": ["不足1"],
      "reasoning": "该广告在说服力和创意效果上表现突出，与历史高 ROAS 广告模式匹配..."
    },
    ...
  ],
  "best_ad_id": "Ad-A",
  "overall_reasoning": "综合分析理由..."
}

注意：
- dimension_importance 中的值为 0-1 的重要性权重，基于历史数据推断
- predicted_roas_tier: "high" / "medium" / "low"
- rankings 按预测 ROAS 从高到低排列
- 每个广告的 reasoning 必须引用具体的维度分数

请直接输出 JSON，不要包含任何 markdown 标记。"""

    return f"{hist_block}\n{cand_block}\n{output_schema}"


# ---------------------------------------------------------------------------
#  Public API
# ---------------------------------------------------------------------------

def evaluate(
    candidates: list[AdCandidate],
    historical_examples: list[HistoricalExample],
    *,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: str = "gpt-4o",
) -> DecisionResult:
    """Compare candidate ads using in-context learning from historical ROAS data.

    Args:
        candidates: list of AdCandidate objects to rank.
        historical_examples: list of HistoricalExample objects (ad + ROAS) for ICL.
        base_url: OpenAI-compatible API base URL.
        api_key: API key.
        model: model name.

    Returns:
        DecisionResult with rankings and reasoning.
    """
    client_kwargs = {}
    if base_url:
        client_kwargs["base_url"] = base_url
    if api_key:
        client_kwargs["api_key"] = api_key
    client = OpenAI(**client_kwargs)

    # Serialize candidates
    cand_dicts = []
    for c in candidates:
        report = c.pipeline_result.to_dict() if c.pipeline_result else {}
        cand_dicts.append({"ad_id": c.ad_id, "report": report, "metadata": c.metadata})

    # Serialize historical examples
    hist_dicts = []
    for h in historical_examples:
        report = h.pipeline_result.to_dict() if h.pipeline_result else {}
        hist_dicts.append({"ad_id": h.ad_id, "report": report, "roas": h.roas, "metadata": h.metadata})

    user_prompt = _build_user_prompt(cand_dicts, hist_dicts)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=4000,
        temperature=0.3,
    )

    raw = response.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()

    data = json.loads(raw)

    return DecisionResult(
        rankings=data.get("rankings", []),
        best_ad_id=data.get("best_ad_id", ""),
        overall_reasoning=data.get("overall_reasoning", ""),
        dimension_importance=data.get("dimension_importance", {}),
        raw_response=raw,
    )


def compare_two(
    ad_a: PipelineResult,
    ad_b: PipelineResult,
    historical_examples: list[HistoricalExample],
    *,
    ad_a_id: str = "Ad-A",
    ad_b_id: str = "Ad-B",
    **kwargs,
) -> DecisionResult:
    """Convenience wrapper for A/B comparison."""
    candidates = [
        AdCandidate(ad_id=ad_a_id, pipeline_result=ad_a),
        AdCandidate(ad_id=ad_b_id, pipeline_result=ad_b),
    ]
    return evaluate(candidates, historical_examples, **kwargs)


# ---------------------------------------------------------------------------
#  Load from JSON files
# ---------------------------------------------------------------------------

def _load_pipeline_result_from_dict(d: dict) -> PipelineResult:
    """Reconstruct a PipelineResult from its to_dict() output."""
    result = PipelineResult()

    tr = d.get("text_report")
    if tr:
        result.text_report = TextReport(
            dimensions=tr.get("dimensions", {}),
            overall_score=float(tr.get("overall_score", 0)),
            issues=tr.get("issues", []),
            suggestions=tr.get("suggestions", []),
        )

    ir = d.get("image_report")
    if ir:
        result.image_report = ImageReport(
            dimensions=ir.get("dimensions", {}),
            visual_elements=ir.get("visual_elements", []),
            style=ir.get("style", {}),
            overall_score=float(ir.get("overall_score", 0)),
            issues=ir.get("issues", []),
            suggestions=ir.get("suggestions", []),
        )

    vr = d.get("video_report")
    if vr:
        result.video_report = VideoReport(
            visual_content=vr.get("visual_content", {}),
            temporal_structure=vr.get("temporal_structure", {}),
            audio_layer=vr.get("audio_layer", {}),
            emotion_perception=vr.get("emotion_perception", {}),
            overall_score=float(vr.get("overall_score", 0)),
            issues=vr.get("issues", []),
            suggestions=vr.get("suggestions", []),
        )

    return result


def load_candidates_from_files(file_paths: list[str]) -> list[AdCandidate]:
    """Load AdCandidate list from JSON result files.

    Each JSON file should be the output of pipeline's to_dict().
    The ad_id is derived from the filename.
    """
    candidates = []
    for fp in file_paths:
        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)
        ad_id = os.path.splitext(os.path.basename(fp))[0]
        pr = _load_pipeline_result_from_dict(data)
        candidates.append(AdCandidate(ad_id=ad_id, pipeline_result=pr))
    return candidates


def load_history_from_file(file_path: str) -> list[HistoricalExample]:
    """Load historical examples from a JSON file.

    Expected format:
    [
      {
        "ad_id": "历史广告1",
        "roas": 3.5,
        "report": { ... pipeline to_dict() output ... },
        "metadata": { ... optional ... }
      },
      ...
    ]
    """
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    examples = []
    for item in data:
        pr = _load_pipeline_result_from_dict(item.get("report", {}))
        examples.append(HistoricalExample(
            ad_id=item.get("ad_id", ""),
            pipeline_result=pr,
            roas=float(item.get("roas", 0)),
            metadata=item.get("metadata", {}),
        ))
    return examples


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Ad Decision Agent — compare ads by predicted ROAS")
    parser.add_argument(
        "--candidates", nargs="+", required=True,
        help="Paths to candidate ad JSON files (pipeline output)",
    )
    parser.add_argument(
        "--history", required=True,
        help="Path to historical examples JSON file",
    )
    parser.add_argument("--model", default="gpt-4o", help="Model name")
    parser.add_argument("--base-url", default=None, help="API base URL")
    parser.add_argument("--api-key", default=None, help="API key")
    parser.add_argument("--output", "-o", default=None, help="Output JSON file")

    args = parser.parse_args()

    # Validate files
    for fp in args.candidates:
        if not os.path.exists(fp):
            print(f"Error: candidate file not found: {fp}")
            sys.exit(1)
    if not os.path.exists(args.history):
        print(f"Error: history file not found: {args.history}")
        sys.exit(1)

    base_url = args.base_url or os.getenv("OPENAI_BASE_URL")
    api_key = args.api_key or os.getenv("OPENAI_API_KEY")

    print("[Decision] Loading candidates...")
    candidates = load_candidates_from_files(args.candidates)
    print(f"[Decision] Loaded {len(candidates)} candidates: {[c.ad_id for c in candidates]}")

    print("[Decision] Loading historical examples...")
    history = load_history_from_file(args.history)
    print(f"[Decision] Loaded {len(history)} historical examples.")

    print("[Decision] Running decision agent...")
    result = evaluate(
        candidates, history,
        base_url=base_url, api_key=api_key, model=args.model,
    )

    # Print report
    print("\n" + result.to_report_text())

    # JSON output
    output_json = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(output_json)
        print(f"\nJSON saved to {args.output}")
    else:
        print("\n[JSON]\n" + output_json)


if __name__ == "__main__":
    main()
