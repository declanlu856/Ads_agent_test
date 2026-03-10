"""
Ad Quality Pipeline — two-layer evaluation.

Usage:
    python pipeline.py <image_path> <ad_copy_text>
    python pipeline.py <image_path> --copy-file <copy_file_path>
"""

import argparse
import json
import os
import sys
from typing import Optional

from dotenv import load_dotenv

import layer1_traditional
import layer2_mllm
from models import PipelineResult

load_dotenv()


def run(
    image_path: str,
    ad_copy: str,
    *,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: str = "gpt-4o",
    skip_layer2: bool = False,
) -> PipelineResult:
    """Run the full two-layer pipeline.

    Args:
        image_path: path to the ad image.
        ad_copy: ad copy text (separate from image).
        base_url: OpenAI-compatible API base URL.
        api_key: API key.
        model: MLLM model name.
        skip_layer2: if True, only run Layer 1.

    Returns:
        PipelineResult with scores and analysis.
    """
    result = PipelineResult()

    # --- Layer 1: Traditional CV ---
    print("[Layer 1] Running traditional image analysis...")
    result.layer1 = layer1_traditional.evaluate(image_path)
    print(f"[Layer 1] Done: {result.layer1.summary_text()}")

    # --- Layer 2: MLLM ---
    if not skip_layer2:
        print("[Layer 2] Running MLLM semantic analysis...")
        result.layer2 = layer2_mllm.evaluate(
            image_path,
            ad_copy,
            result.layer1,
            base_url=base_url,
            api_key=api_key,
            model=model,
        )
        print(f"[Layer 2] Done: overall_score={result.layer2.overall_score}")

    return result


def main():
    parser = argparse.ArgumentParser(description="Ad Quality Evaluation Pipeline")
    parser.add_argument("image", help="Path to the ad image file")
    parser.add_argument("copy", nargs="?", default=None, help="Ad copy text")
    parser.add_argument("--copy-file", "-f", help="Path to a file containing the ad copy")
    parser.add_argument("--model", default="gpt-4o", help="MLLM model name (default: gpt-4o)")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible API base URL")
    parser.add_argument("--api-key", default=None, help="API key")
    parser.add_argument("--layer1-only", action="store_true", help="Only run Layer 1")
    parser.add_argument("--output", "-o", default=None, help="Output JSON file path")

    args = parser.parse_args()

    if not os.path.exists(args.image):
        print(f"Error: image not found: {args.image}")
        sys.exit(1)

    # Resolve ad copy
    if args.copy_file:
        with open(args.copy_file, "r", encoding="utf-8") as f:
            ad_copy = f.read().strip()
    elif args.copy:
        ad_copy = args.copy
    else:
        print("Error: please provide ad copy via positional argument or --copy-file")
        sys.exit(1)

    # API config
    base_url = args.base_url or os.getenv("OPENAI_BASE_URL")
    api_key = args.api_key or os.getenv("OPENAI_API_KEY")

    result = run(
        args.image,
        ad_copy,
        base_url=base_url,
        api_key=api_key,
        model=args.model,
        skip_layer2=args.layer1_only,
    )

    output_json = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(output_json)
        print(f"\nResults saved to {args.output}")
    else:
        print("\n" + "=" * 60)
        print(output_json)

    return result


if __name__ == "__main__":
    main()
