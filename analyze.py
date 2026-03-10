import base64
import json
import sys
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

PROMPT = """请分析这张广告图片，输出以下信息（JSON格式）：

1. **product** - 产品类型和名称
2. **copy** - 广告文案内容，包含：
   - title: 标题
   - subtitle: 副标题
   - cta: Call-to-Action 按钮/文案
3. **visual_elements** - 主要视觉元素列表，每个元素包含：
   - element: 元素描述
   - position: 位置（左上/居中/右下等）
4. **style** - 整体风格和色调，包含：
   - overall_style: 整体风格
   - color_palette: 主要色调列表
   - mood: 情绪/氛围

请只输出合法的 JSON，不要包含 markdown 代码块标记。"""


def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def get_media_type(image_path: str) -> str:
    suffix = Path(image_path).suffix.lower()
    return {
        ".jpg": "image/jpg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }.get(suffix, "image/jpeg")


def analyze_image(image_path: str) -> dict:
    client = OpenAI(
        base_url="https://api.mcphub.com/v1",
    api_key="mcp_ztUmcmCCuCJJDp-ir2hy6VeFvTAmy2lmYyPa909DVSE",)

    base64_image = encode_image(image_path)
    media_type = get_media_type(image_path)

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{media_type};base64,{base64_image}",
                            "detail": "high",
                        },
                    },
                ],
            }
        ],
        max_tokens=2000,
        temperature=0.2,
    )

    raw = response.choices[0].message.content.strip()
    # Handle potential markdown code block wrapping
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()

    return json.loads(raw)


def main():
    if len(sys.argv) < 2:
        print("用法: python analyze.py <图片路径>")
        print("示例: python analyze.py ad_sample.png")
        sys.exit(1)

    image_path = sys.argv[1]
    if not os.path.exists(image_path):
        print(f"错误: 文件不存在 - {image_path}")
        sys.exit(1)

    print(f"正在分析图片: {image_path} ...")
    result = analyze_image(image_path)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
