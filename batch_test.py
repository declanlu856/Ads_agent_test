"""
Batch process group1_test.csv through the pipeline.
Saves each ad as an individual candidate JSON for the decision agent.

Usage:
    python batch_test.py
"""

import json
import os
import traceback

import pandas as pd
from dotenv import load_dotenv

import layer2_text
import layer2_image
import layer2_video
import layer1_traditional
from models import PipelineResult

load_dotenv()

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".flv", ".wmv"}

BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.mcphub.com/v1")
API_KEY = os.getenv("OPENAI_API_KEY", "mcp_ztUmcmCCuCJJDp-ir2hy6VeFvTAmy2lmYyPa909DVSE")
MODEL = os.getenv("MODEL", "gpt-4o")

OUTPUT_DIR = "candidates"


def get_asset_type(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext in IMAGE_EXTS:
        return "image"
    elif ext in VIDEO_EXTS:
        return "video"
    return "unknown"


def process_row(row) -> dict:
    ad_id = str(row["ad_id"])
    description = str(row.get("description", ""))
    asset_path = str(row.get("local_asset_path", ""))

    api_kwargs = {"base_url": BASE_URL, "api_key": API_KEY, "model": MODEL}
    result = PipelineResult()

    if description.strip():
        print(f"  [Text] Analyzing...")
        result.text_report = layer2_text.evaluate(description, **api_kwargs)
        print(f"  [Text] Done: {result.text_report.overall_score}")

    asset_type = get_asset_type(asset_path) if asset_path else "unknown"

    if asset_type == "image" and os.path.exists(asset_path):
        print(f"  [Image] Analyzing {os.path.basename(asset_path)}...")
        result.layer1 = layer1_traditional.evaluate(asset_path)
        result.image_report = layer2_image.evaluate(
            asset_path, layer1=result.layer1, **api_kwargs,
        )
        print(f"  [Image] Done: {result.image_report.overall_score}")

    elif asset_type == "video" and os.path.exists(asset_path):
        print(f"  [Video] Analyzing {os.path.basename(asset_path)}...")
        result.video_report = layer2_video.evaluate(
            asset_path, ad_copy=description, **api_kwargs,
        )
        print(f"  [Video] Done: {result.video_report.overall_score}")

    return result.to_dict()


def main():
    csv_path = "group1_test.csv"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = pd.read_csv(csv_path)
    print(f"Processing {len(df)} test rows from {csv_path}...\n")

    for idx, row in df.iterrows():
        ad_id = str(row["ad_id"])
        out_file = os.path.join(OUTPUT_DIR, f"{ad_id}.json")

        if os.path.exists(out_file):
            print(f"[{idx+1}/{len(df)}] {ad_id} -- SKIPPED (already exists)")
            continue

        print(f"[{idx+1}/{len(df)}] {ad_id}")
        try:
            report = process_row(row)
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
            print(f"  Saved to {out_file}\n")
        except Exception as e:
            print(f"  ERROR: {e}")
            traceback.print_exc()
            print()
            continue

    candidates = list(sorted(os.listdir(OUTPUT_DIR)))
    print(f"\nDone! {len(candidates)} candidate files in {OUTPUT_DIR}/")
    print("Run decision agent with:")
    paths = " ".join(os.path.join(OUTPUT_DIR, c) for c in candidates)
    print(f"  python pipeline.py decide --candidates {paths} --history history.json")


if __name__ == "__main__":
    main()
