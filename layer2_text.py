"""
Layer 2 — Text: MLLM analysis for ad copy text only.

Evaluates ad copy independently (no image/video context needed).
Produces a scored report with per-dimension ratings.
"""

import json
from typing import Optional

from openai import OpenAI

from models import TextReport


SYSTEM_PROMPT = """你是一位资深的广告文案评审专家。你需要对广告文案进行全面、独立的评估。

请用 Chain-of-Thought 的方式逐步分析，最后输出 **严格合法的 JSON**（不要包含 markdown 代码块标记）。"""


def _build_user_prompt(ad_copy: str, context: Optional[str] = None) -> str:
    ctx_block = ""
    if context:
        ctx_block = f"\n## 补充背景信息\n\n{context}\n"

    return f"""## 广告文案

{ad_copy}
{ctx_block}
---

请按以下维度逐步分析这段广告文案，并输出 JSON。每个维度给出 score (0-100)、comment (评价文字)、level ("good" / "acceptable" / "poor")。

### 分析维度

1. **attractiveness** — 吸引力：文案是否能在第一时间抓住受众注意力
   - hook_strength: 开头/标题的钩子强度
   - emotional_appeal: 情感共鸣度
   - curiosity_gap: 是否制造了好奇心缺口

2. **clarity** — 清晰度：信息传达是否清楚明确
   - message_focus: 核心信息是否突出
   - readability: 语言是否易读易懂
   - logical_flow: 逻辑是否通顺

3. **persuasiveness** — 说服力：文案是否有效促使行动
   - value_proposition: 价值主张是否明确有力
   - cta_effectiveness: CTA（行动号召）是否清晰有力
   - urgency: 是否创造了紧迫感或稀缺性

4. **brand_consistency** — 品牌一致性：是否符合品牌调性
   - tone_of_voice: 语调是否统一、专业
   - brand_alignment: 与品牌形象是否匹配
   - differentiation: 是否体现了差异化

5. **language_quality** — 语言质量：文案的文字功底
   - grammar_spelling: 语法、拼写是否正确
   - conciseness: 是否简洁无冗余
   - creativity: 用词是否有创意和记忆点

### 输出格式

{{
  "dimensions": {{
    "attractiveness": {{"score": 0, "comment": "", "level": "", "sub_scores": {{"hook_strength": 0, "emotional_appeal": 0, "curiosity_gap": 0}}}},
    "clarity": {{"score": 0, "comment": "", "level": "", "sub_scores": {{"message_focus": 0, "readability": 0, "logical_flow": 0}}}},
    "persuasiveness": {{"score": 0, "comment": "", "level": "", "sub_scores": {{"value_proposition": 0, "cta_effectiveness": 0, "urgency": 0}}}},
    "brand_consistency": {{"score": 0, "comment": "", "level": "", "sub_scores": {{"tone_of_voice": 0, "brand_alignment": 0, "differentiation": 0}}}},
    "language_quality": {{"score": 0, "comment": "", "level": "", "sub_scores": {{"grammar_spelling": 0, "conciseness": 0, "creativity": 0}}}}
  }},
  "overall_score": 0,
  "issues": ["问题1", "问题2"],
  "suggestions": ["建议1", "建议2"]
}}

请直接输出 JSON，不要包含任何 markdown 标记。"""


def evaluate(
    ad_copy: str,
    *,
    context: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: str = "gpt-4o",
) -> TextReport:
    """Run MLLM evaluation on ad copy text only.

    Args:
        ad_copy: the ad copy text.
        context: optional extra context (product info, target audience, etc.).
        base_url: OpenAI-compatible API base URL.
        api_key: API key.
        model: model name.

    Returns:
        TextReport with scored dimensions.
    """
    client_kwargs = {}
    if base_url:
        client_kwargs["base_url"] = base_url
    if api_key:
        client_kwargs["api_key"] = api_key
    client = OpenAI(**client_kwargs)

    user_prompt = _build_user_prompt(ad_copy, context)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=3000,
        temperature=0.3,
    )

    raw = response.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()

    data = json.loads(raw)

    return TextReport(
        dimensions=data.get("dimensions", {}),
        overall_score=float(data.get("overall_score", 0)),
        issues=data.get("issues", []),
        suggestions=data.get("suggestions", []),
        raw_response=raw,
    )
