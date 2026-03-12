"""
Batch process group1_train.csv through the pipeline and save as history.json
for the decision agent.

Usage:
    python batch_train.py
"""

import json
import os
import sys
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

# API config
BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.mcphub.com/v1")
API_KEY = os.getenv("OPENAI_API_KEY", "mcp_ztUmcmCCuCJJDp-ir2hy6VeFvTAmy2lmYyPa909DVSE")
MODEL = os.getenv("MODEL", "gpt-4o")


def get_asset_type(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext in IMAGE_EXTS:
        return "image"
    elif ext in VIDEO_EXTS:
        return "video"
    return "unknown"


def process_row(row) -> dict:
    """Process a single row and return a history entry dict."""
    ad_id = str(row["ad_id"])
    description = str(row.get("description", ""))
    asset_path = str(row.get("local_asset_path", ""))
    ctr = float(row.get("ctr", 0))  # Use CTR as the target metric

    api_kwargs = {"base_url": BASE_URL, "api_key": API_KEY, "model": MODEL}
    result = PipelineResult()

    # Text analysis
    if description.strip():
        print(f"  [Text] Analyzing...")
        result.text_report = layer2_text.evaluate(description, **api_kwargs)
        print(f"  [Text] Done: {result.text_report.overall_score}")

    # Asset analysis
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

    return {
        "ad_id": ad_id,
        "roas": ctr,  # CTR as the prediction target
        "report": result.to_dict(),
        "metadata": {
            "revenue": float(row.get("revenue", 0)),
            "impression_count": float(row.get("impression_count", 0)),
            "click_count": float(row.get("click_count", 0)),
            "conversion_count": float(row.get("conversion_count", 0)),
            "ctr": ctr,
            "iab_tier1": str(row.get("iab_tier1", "")),
            "iab_tier2": str(row.get("iab_tier2", "")),
            "asset_type": asset_type,
        },
    }


def main():
    csv_path = "group1_train.csv"
    output_path = "history.json"

    # Resume support: load existing results
    existing = {}
    if os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f:
            for item in json.load(f):
                existing[item["ad_id"]] = item
        print(f"Found {len(existing)} existing results, will skip them.")

    df = pd.read_csv(csv_path)
    print(f"Processing {len(df)} rows from {csv_path}...\n")

    results = []
    for idx, row in df.iterrows():
        ad_id = str(row["ad_id"])

        # Skip if already processed
        if ad_id in existing:
            print(f"[{idx+1}/{len(df)}] {ad_id} -- SKIPPED (already processed)")
            results.append(existing[ad_id])
            continue

        print(f"[{idx+1}/{len(df)}] {ad_id}")
        try:
            entry = process_row(row)
            results.append(entry)
            # Save after each row (checkpoint)
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"  Done. CTR={entry['roas']:.4f}, saved checkpoint.\n")
        except Exception as e:
            print(f"  ERROR: {e}")
            traceback.print_exc()
            # Still save what we have
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"  Checkpoint saved, continuing...\n")
            continue

    print(f"\nDone! {len(results)} entries saved to {output_path}")


if __name__ == "__main__":
    main()
