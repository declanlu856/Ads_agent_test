"""
Ad Quality Pipeline — supports text, image, and video independently.

Usage:
    # Image + copy (legacy two-layer)
    python pipeline.py image ad.jpg "Buy now!"

    # Text only
    python pipeline.py text "限时优惠，买一送一！"

    # Image only (independent report)
    python pipeline.py image ad.jpg

    # Video analysis
    python pipeline.py video ad.mp4

    # Video + copy
    python pipeline.py video ad.mp4 --copy "限时优惠"

    # Full: text + image + video together
    python pipeline.py full --copy "限时优惠" --image ad.jpg --video ad.mp4

    # Decision: compare multiple ads by predicted ROAS
    python pipeline.py decide --candidates ad_a.json ad_b.json --history history.json
"""

import argparse
import json
import os
import sys
from typing import Optional

from dotenv import load_dotenv

from models import PipelineResult

load_dotenv()


def run(
    *,
    # Input assets (all optional — provide what you have)
    ad_copy: Optional[str] = None,
    image_path: Optional[str] = None,
    video_path: Optional[str] = None,
    # API config
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: str = "gpt-4o",
    # Options
    skip_layer1: bool = False,
    skip_layer2_legacy: bool = False,
) -> PipelineResult:
    """Run the ad quality pipeline.

    Automatically dispatches to the appropriate analysis modules
    based on which inputs are provided:
      - ad_copy only     → TextReport
      - image_path only  → Layer1 + ImageReport
      - image_path + ad_copy → Layer1 + Layer2 (legacy) + ImageReport + TextReport
      - video_path       → VideoReport
      - video_path + ad_copy → VideoReport (with copy context) + TextReport

    Returns:
        PipelineResult with populated reports.
    """
    result = PipelineResult()
    api_kwargs = {"base_url": base_url, "api_key": api_key, "model": model}

    # --- Text report ---
    if ad_copy:
        import layer2_text
        print("[Text] Running text ad copy analysis...")
        result.text_report = layer2_text.evaluate(ad_copy, **api_kwargs)
        print(f"[Text] Done: overall_score={result.text_report.overall_score}")

    # --- Image reports ---
    if image_path:
        import layer1_traditional
        import layer2_image

        # Layer 1: Traditional CV
        if not skip_layer1:
            print("[Layer 1] Running traditional image analysis...")
            result.layer1 = layer1_traditional.evaluate(image_path)
            print(f"[Layer 1] Done: {result.layer1.summary_text()}")

        # Layer 2 legacy (image + copy combined) — only when both exist
        if ad_copy and not skip_layer2_legacy:
            import layer2_mllm
            print("[Layer 2] Running MLLM image+copy analysis...")
            result.layer2 = layer2_mllm.evaluate(
                image_path, ad_copy, result.layer1, **api_kwargs,
            )
            print(f"[Layer 2] Done: overall_score={result.layer2.overall_score}")

        # Independent image report
        print("[Image] Running independent image analysis...")
        result.image_report = layer2_image.evaluate(
            image_path, layer1=result.layer1, **api_kwargs,
        )
        print(f"[Image] Done: overall_score={result.image_report.overall_score}")

    # --- Video report ---
    if video_path:
        import layer2_video
        print("[Video] Running video ad analysis...")
        result.video_report = layer2_video.evaluate(
            video_path, ad_copy=ad_copy, **api_kwargs,
        )
        print(f"[Video] Done: overall_score={result.video_report.overall_score}")

    return result


def main():
    parser = argparse.ArgumentParser(description="Ad Quality Evaluation Pipeline")
    subparsers = parser.add_subparsers(dest="mode", help="Analysis mode")

    # --- text mode ---
    text_parser = subparsers.add_parser("text", help="Analyze ad copy text only")
    text_parser.add_argument("copy", nargs="?", default=None, help="Ad copy text")
    text_parser.add_argument("--copy-file", "-f", help="Path to a file containing the ad copy")

    # --- image mode ---
    img_parser = subparsers.add_parser("image", help="Analyze ad image (optionally with copy)")
    img_parser.add_argument("image", help="Path to the ad image file")
    img_parser.add_argument("copy", nargs="?", default=None, help="Ad copy text (optional)")
    img_parser.add_argument("--copy-file", "-f", help="Path to a file containing the ad copy")
    img_parser.add_argument("--layer1-only", action="store_true", help="Only run Layer 1")
    img_parser.add_argument("--skip-legacy", action="store_true", help="Skip legacy Layer 2 combined analysis")

    # --- video mode ---
    vid_parser = subparsers.add_parser("video", help="Analyze ad video")
    vid_parser.add_argument("video", help="Path to the video file")
    vid_parser.add_argument("--copy", "-c", default=None, help="Ad copy text (optional)")
    vid_parser.add_argument("--copy-file", "-f", help="Path to a file containing the ad copy")
    vid_parser.add_argument("--max-keyframes", type=int, default=8, help="Max keyframes to extract (default: 8)")
    vid_parser.add_argument("--keyframe-method", choices=["scene_detect", "uniform"], default="scene_detect")

    # --- full mode: text + image + video together ---
    full_parser = subparsers.add_parser("full", help="Analyze text + image + video together")
    full_parser.add_argument("--image", "-i", default=None, help="Path to the ad image file")
    full_parser.add_argument("--video", "-v", default=None, help="Path to the video file")
    full_parser.add_argument("--copy", "-c", default=None, help="Ad copy text")
    full_parser.add_argument("--copy-file", "-f", help="Path to a file containing the ad copy")
    full_parser.add_argument("--skip-legacy", action="store_true", help="Skip legacy Layer 2 combined analysis")
    full_parser.add_argument("--max-keyframes", type=int, default=8, help="Max keyframes to extract (default: 8)")
    full_parser.add_argument("--keyframe-method", choices=["scene_detect", "uniform"], default="scene_detect")

    # --- decide mode: compare multiple ads ---
    decide_parser = subparsers.add_parser("decide", help="Compare multiple ads and pick the best by predicted ROAS")
    decide_parser.add_argument("--candidates", nargs="+", required=True, help="Paths to candidate ad JSON files (pipeline output)")
    decide_parser.add_argument("--history", required=True, help="Path to historical examples JSON file (ad reports + ROAS)")

    # Common options
    for p in [text_parser, img_parser, vid_parser, full_parser, decide_parser]:
        p.add_argument("--model", default="gpt-4o", help="MLLM model name (default: gpt-4o)")
        p.add_argument("--base-url", default="https://api.mcphub.com/v1", help="OpenAI-compatible API base URL")
        p.add_argument("--api-key", default="mcp_ztUmcmCCuCJJDp-ir2hy6VeFvTAmy2lmYyPa909DVSE", help="API KEYS")
        p.add_argument("--output", "-o", default=None, help="Output JSON file path")

    args = parser.parse_args()

    if not args.mode:
        parser.print_help()
        sys.exit(1)

    # Resolve ad copy
    ad_copy = None
    if hasattr(args, "copy_file") and args.copy_file:
        with open(args.copy_file, "r", encoding="utf-8") as f:
            ad_copy = f.read().strip()
    elif hasattr(args, "copy") and args.copy:
        ad_copy = args.copy

    # API config
    base_url = args.base_url or os.getenv("OPENAI_BASE_URL")
    api_key = args.api_key or os.getenv("OPENAI_API_KEY")

    run_kwargs = {
        "base_url": base_url,
        "api_key": api_key,
        "model": args.model,
    }

    if args.mode == "text":
        if not ad_copy:
            print("Error: please provide ad copy via positional argument or --copy-file")
            sys.exit(1)
        result = run(ad_copy=ad_copy, **run_kwargs)

    elif args.mode == "image":
        if not os.path.exists(args.image):
            print(f"Error: image not found: {args.image}")
            sys.exit(1)
        result = run(
            ad_copy=ad_copy,
            image_path=args.image,
            skip_layer2_legacy=getattr(args, "skip_legacy", False),
            **run_kwargs,
        )

    elif args.mode == "video":
        if not os.path.exists(args.video):
            print(f"Error: video not found: {args.video}")
            sys.exit(1)
        result = run(
            ad_copy=ad_copy,
            video_path=args.video,
            **run_kwargs,
        )

    elif args.mode == "full":
        image_path = getattr(args, "image", None)
        video_path = getattr(args, "video", None)
        if not ad_copy and not image_path and not video_path:
            print("Error: please provide at least one input (--copy, --image, or --video)")
            sys.exit(1)
        if image_path and not os.path.exists(image_path):
            print(f"Error: image not found: {image_path}")
            sys.exit(1)
        if video_path and not os.path.exists(video_path):
            print(f"Error: video not found: {video_path}")
            sys.exit(1)
        result = run(
            ad_copy=ad_copy,
            image_path=image_path,
            video_path=video_path,
            skip_layer2_legacy=getattr(args, "skip_legacy", False),
            **run_kwargs,
        )

    elif args.mode == "decide":
        import decision_agent
        candidates = decision_agent.load_candidates_from_files(args.candidates)
        history = decision_agent.load_history_from_file(args.history)
        print(f"[Decision] {len(candidates)} candidates vs {len(history)} historical examples")
        decision = decision_agent.evaluate(
            candidates, history,
            base_url=base_url, api_key=api_key, model=args.model,
        )
        print("\n" + decision.to_report_text())
        output_json = json.dumps(decision.to_dict(), ensure_ascii=False, indent=2)
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(output_json)
            print(f"\nJSON saved to {args.output}")
        else:
            print("\n[JSON]\n" + output_json)
        return decision

    output_json = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)

    # Always print human-readable report to terminal
    print("\n" + result.to_report_text())

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(output_json)
        print(f"\nJSON results saved to {args.output}")
    else:
        print("\n[JSON]\n" + output_json)

    return result


if __name__ == "__main__":
    main()
