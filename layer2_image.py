"""
Layer 2 — Image: MLLM analysis for image ad (independent report).

Evaluates the ad image independently. If ad copy is also available,
use the original layer2_mllm.py for the combined image+copy analysis.
This module focuses on the *image itself* as a standalone asset.
"""

import base64
import json
from pathlib import Path
from typing import Optional

from openai import OpenAI

from models import ImageReport, Layer1Scores


SYSTEM_PROMPT = """你是一位资深的广告视觉评审专家。你需要对广告图片进行全面、独立的视觉评估。

请用 Chain-of-Thought 的方式逐步分析，最后输出 **严格合法的 JSON**（不要包含 markdown 代码块标记）。"""


def _build_user_prompt(layer1: Optional[Layer1Scores] = None) -> str:
    l1_block = ""
    if layer1:
        l1_block = f"""
## 传统图像分析指标（Layer 1, 0-100）

{layer1.summary_text()}
"""

    return f"""{l1_block}
---

请按以下维度逐步分析这张广告图片，并输出 JSON。每个维度给出 score (0-100)、comment (评价文字)、level ("good" / "acceptable" / "poor")。

### 分析维度

1. **visual_quality** — 画面质量：图片整体的技术质量
   - sharpness: 清晰度与锐度
   - resolution_adequacy: 分辨率是否满足投放需求
   - noise_artifacts: 噪点/压缩伪影程度

2. **color_design** — 色彩设计：色彩运用的专业性
   - palette_harmony: 配色和谐度
   - brand_color_usage: 品牌色运用是否合理
   - contrast_vibrancy: 对比度和鲜艳度是否恰当

3. **composition_layout** — 构图与布局：视觉结构合理性
   - visual_hierarchy: 视觉层级是否清晰
   - balance_symmetry: 画面平衡感
   - focal_point: 视觉焦点是否突出
   - whitespace_usage: 留白运用是否合理

4. **brand_elements** — 品牌元素呈现：品牌标识的展示效果
   - logo_visibility: Logo 可见度和位置
   - brand_consistency: 品牌视觉一致性
   - product_prominence: 产品/服务展示的突出程度

5. **creative_effectiveness** — 创意效果：广告图片的创意表现力
   - originality: 创意的新颖度
   - emotional_impact: 情感冲击力
   - message_clarity: 视觉传达的信息是否清晰
   - target_relevance: 与目标受众的相关性

### 额外输出

- **visual_elements**: 主要视觉元素列表，每个含 element, position, role
- **style**: 整体风格 (overall_style, color_palette, mood)

### 输出格式

{{
  "dimensions": {{
    "visual_quality": {{"score": 0, "comment": "", "level": "", "sub_scores": {{"sharpness": 0, "resolution_adequacy": 0, "noise_artifacts": 0}}}},
    "color_design": {{"score": 0, "comment": "", "level": "", "sub_scores": {{"palette_harmony": 0, "brand_color_usage": 0, "contrast_vibrancy": 0}}}},
    "composition_layout": {{"score": 0, "comment": "", "level": "", "sub_scores": {{"visual_hierarchy": 0, "balance_symmetry": 0, "focal_point": 0, "whitespace_usage": 0}}}},
    "brand_elements": {{"score": 0, "comment": "", "level": "", "sub_scores": {{"logo_visibility": 0, "brand_consistency": 0, "product_prominence": 0}}}},
    "creative_effectiveness": {{"score": 0, "comment": "", "level": "", "sub_scores": {{"originality": 0, "emotional_impact": 0, "message_clarity": 0, "target_relevance": 0}}}}
  }},
  "visual_elements": [...],
  "style": {{"overall_style": "", "color_palette": [], "mood": ""}},
  "overall_score": 0,
  "issues": ["问题1", "问题2"],
  "suggestions": ["建议1", "建议2"]
}}

请直接输出 JSON，不要包含任何 markdown 标记。"""


def _encode_image(image_path: str) -> tuple[str, str]:
    suffix = Path(image_path).suffix.lower()
    media_type = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }.get(suffix, "image/jpeg")

    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return b64, media_type


def evaluate(
    image_path: str,
    *,
    layer1: Optional[Layer1Scores] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: str = "gpt-4o",
) -> ImageReport:
    """Run MLLM evaluation on ad image only.

    Args:
        image_path: path to the ad image.
        layer1: optional Layer1Scores from traditional analysis.
        base_url: OpenAI-compatible API base URL.
        api_key: API key.
        model: model name.

    Returns:
        ImageReport with scored dimensions.
    """
    client_kwargs = {}
    if base_url:
        client_kwargs["base_url"] = base_url
    if api_key:
        client_kwargs["api_key"] = api_key
    client = OpenAI(**client_kwargs)

    b64_image, media_type = _encode_image(image_path)
    user_prompt = _build_user_prompt(layer1)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{media_type};base64,{b64_image}",
                            "detail": "high",
                        },
                    },
                ],
            },
        ],
        max_tokens=3000,
        temperature=0.3,
    )

    raw = response.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()

    data = json.loads(raw)

    return ImageReport(
        dimensions=data.get("dimensions", {}),
        visual_elements=data.get("visual_elements", []),
        style=data.get("style", {}),
        overall_score=float(data.get("overall_score", 0)),
        issues=data.get("issues", []),
        suggestions=data.get("suggestions", []),
        raw_response=raw,
    )
