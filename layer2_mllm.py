"""
Layer 2: MLLM semantic analysis — one API call with CoT prompt.

Input:  ad image + ad copy text + Layer 1 scores
Output: structured JSON with semantic evaluation
"""

import base64
import json
from pathlib import Path

from typing import Optional

from openai import OpenAI

from models import Layer1Scores, Layer2Result


SYSTEM_PROMPT = """你是一位资深的广告创意评审专家。你需要结合广告图片、广告文案以及传统图像分析的量化指标，对广告素材进行全面评估。

请用 Chain-of-Thought 的方式逐步分析，最后输出 **严格合法的 JSON**（不要包含 markdown 代码块标记）。"""


def _build_user_prompt(ad_copy: str, layer1: Layer1Scores) -> str:
    return f"""## 广告文案（单独提供，非从图片中提取）

{ad_copy}

## 传统图像分析指标（Layer 1, 0-100）

{layer1.summary_text()}

---

请按以下维度逐步分析这张广告，并输出 JSON：

### 分析维度

1. **visual_elements** — 图片中的主要视觉元素列表，每个元素包含：
   - element: 元素描述
   - position: 大致位置
   - role: 在广告中的作用（主体/背景/装饰/CTA等）

2. **style** — 整体风格判断：
   - overall_style: 风格描述（扁平/写实/插画/摄影等）
   - color_palette: 主色调列表
   - mood: 情绪氛围

3. **copy_analysis** — 文案质量评估：
   - attractiveness: 吸引力评分 (0-100) 和理由
   - clarity: 清晰度评分 (0-100) 和理由
   - faithfulness: 与产品/图片的忠实度评分 (0-100) 和理由

4. **product_match** — 产品与素材匹配度：
   - detected_product: 识别出的产品/服务
   - image_copy_consistency: 图文一致性评分 (0-100) 和理由
   - target_audience: 推测目标受众

5. **aesthetic_evaluation** — 针对 Layer 1 每个美学维度的定性评价：
   - sharpness: 对清晰度的评价和问题说明（结合量化分数和视觉观感）
   - color_harmony: 对色彩和谐度的评价
   - lighting_quality: 对光影质量的评价
   - composition: 对构图的评价
   - copy_readability: 对文案可读性/图片适合叠加文字程度的评价
   每个维度包含 comment (评价文字) 和 level ("good" / "acceptable" / "poor")

6. **overall_score** — 综合评分 (0-100)，综合 Layer 1 量化指标和以上语义分析

7. **issues** — 发现的问题列表（字符串数组）

8. **suggestions** — 改进建议列表（字符串数组）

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
    ad_copy: str,
    layer1: Layer1Scores,
    *,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: str = "gpt-4o",
) -> Layer2Result:
    """Run MLLM evaluation.

    Args:
        image_path: path to the ad image.
        ad_copy: the ad copy text (separate input, NOT extracted from image).
        layer1: Layer1Scores from traditional analysis.
        base_url: OpenAI-compatible API base URL.
        api_key: API key.
        model: model name.

    Returns:
        Layer2Result with semantic analysis.
    """
    client_kwargs = {}
    if base_url:
        client_kwargs["base_url"] = base_url
    if api_key:
        client_kwargs["api_key"] = api_key
    client = OpenAI(**client_kwargs)

    b64_image, media_type = _encode_image(image_path)
    user_prompt = _build_user_prompt(ad_copy, layer1)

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

    # Strip markdown code block if present
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()

    data = json.loads(raw)

    return Layer2Result(
        visual_elements=data.get("visual_elements", []),
        style=data.get("style", {}),
        copy_analysis=data.get("copy_analysis", {}),
        product_match=data.get("product_match", {}),
        aesthetic_evaluation=data.get("aesthetic_evaluation", {}),
        overall_score=float(data.get("overall_score", 0)),
        issues=data.get("issues", []),
        suggestions=data.get("suggestions", []),
        raw_response=raw,
    )
