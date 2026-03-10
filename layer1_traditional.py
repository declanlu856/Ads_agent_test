"""
Layer 1: Traditional CV operators — deterministic, no model needed.

Dimensions:
  - 清晰度 (Sharpness): Laplacian variance / Brenner gradient
  - 色彩和谐度 (Color Harmony): HSV distribution + color wheel rules
  - 光影质量 (Lighting Quality): histogram equalization / brightness distribution
  - 构图 (Composition): rule-of-thirds + subject position
  - 文案可读性 (Copy Readability): contrast ratio estimation
"""

import math
from collections import Counter

import cv2
import numpy as np

from models import Layer1Scores


# ---------------------------------------------------------------------------
#  Sharpness
# ---------------------------------------------------------------------------

def _score_sharpness(gray: np.ndarray) -> tuple[float, dict]:
    """Laplacian variance + Brenner gradient combined."""
    # Laplacian variance
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap_var = lap.var()

    # Brenner gradient (horizontal difference squared)
    h, w = gray.shape
    if w > 2:
        brenner = np.mean((gray[:, 2:].astype(float) - gray[:, :-2].astype(float)) ** 2)
    else:
        brenner = 0.0

    # Map to 0-100.  Typical lap_var for a sharp photo: 500-2000+; blurry: <100
    # We use a soft sigmoid-like mapping
    score_lap = min(100, lap_var / 15.0)  # 1500 -> 100
    score_brenner = min(100, brenner / 5.0)

    combined = 0.6 * score_lap + 0.4 * score_brenner
    combined = max(0.0, min(100.0, combined))

    return combined, {
        "laplacian_variance": round(lap_var, 2),
        "brenner_gradient": round(brenner, 2),
    }


# ---------------------------------------------------------------------------
#  Color Harmony
# ---------------------------------------------------------------------------

def _dominant_hues(hsv: np.ndarray, k: int = 5) -> np.ndarray:
    """K-means on hue channel to find dominant hues."""
    # Only consider pixels with enough saturation and value
    mask = (hsv[:, :, 1] > 40) & (hsv[:, :, 2] > 40)
    hues = hsv[:, :, 0][mask].reshape(-1, 1).astype(np.float32)
    if len(hues) < k:
        return np.array([])

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(hues, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    # Sort by cluster size
    counts = Counter(labels.flatten())
    sorted_centers = [centers[i][0] for i, _ in counts.most_common()]
    return np.array(sorted_centers)


def _hue_harmony_score(hues: np.ndarray) -> float:
    """Check if dominant hues follow common color harmony rules.

    Harmony patterns (on 0-180 OpenCV hue scale):
      - Complementary: ~90 apart
      - Analogous: within ~30
      - Triadic: ~60 apart
    """
    if len(hues) < 2:
        return 80.0  # monochromatic is generally harmonious

    # Check pairwise angular distances
    harmony = 0.0
    pairs = 0
    for i in range(len(hues)):
        for j in range(i + 1, len(hues)):
            diff = abs(hues[i] - hues[j])
            diff = min(diff, 180 - diff)  # circular distance

            # Score this pair
            if diff < 20:
                pair_score = 90  # analogous
            elif 25 < diff < 35:
                pair_score = 85  # analogous (wider)
            elif 55 < diff < 65:
                pair_score = 80  # triadic
            elif 85 < diff < 95:
                pair_score = 75  # complementary
            elif diff < 50:
                pair_score = 60  # somewhat related
            else:
                pair_score = 40  # potentially clashing
            harmony += pair_score
            pairs += 1

    return harmony / pairs if pairs else 70.0


def _score_color_harmony(hsv: np.ndarray) -> tuple[float, dict]:
    sat = hsv[:, :, 1]
    mean_sat = float(np.mean(sat))
    std_sat = float(np.std(sat))

    hues = _dominant_hues(hsv)
    hue_score = _hue_harmony_score(hues)

    # Saturation consistency bonus (lower std = more consistent)
    sat_consistency = max(0, 100 - std_sat * 0.5)

    score = 0.6 * hue_score + 0.25 * min(100, mean_sat * 0.8) + 0.15 * sat_consistency
    score = max(0.0, min(100.0, score))

    return score, {
        "dominant_hues_opencv": [round(float(h), 1) for h in hues],
        "mean_saturation": round(float(mean_sat), 1),
        "saturation_std": round(float(std_sat), 1),
    }


# ---------------------------------------------------------------------------
#  Lighting Quality
# ---------------------------------------------------------------------------

def _score_lighting(gray: np.ndarray) -> tuple[float, dict]:
    """Evaluate lighting via histogram distribution and brightness stats."""
    mean_brightness = float(np.mean(gray))
    std_brightness = float(np.std(gray))

    # Histogram spread — good lighting uses the full range
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    hist_norm = hist / hist.sum()

    # Entropy of histogram — higher = better tonal range
    entropy = -np.sum(hist_norm[hist_norm > 0] * np.log2(hist_norm[hist_norm > 0]))
    max_entropy = 8.0  # log2(256)

    # Ideal mean brightness ~120-140
    brightness_penalty = abs(mean_brightness - 130) / 130 * 30

    # Ideal std ~50-70 (good contrast without being extreme)
    contrast_score = min(100, std_brightness * 1.5) if std_brightness < 80 else max(0, 100 - (std_brightness - 80) * 2)

    entropy_score = (entropy / max_entropy) * 100

    score = 0.4 * entropy_score + 0.3 * contrast_score + 0.3 * max(0, 100 - brightness_penalty)
    score = max(0.0, min(100.0, score))

    # Check for over/under exposure
    overexposed_pct = float(np.mean(gray > 245) * 100)
    underexposed_pct = float(np.mean(gray < 10) * 100)

    return score, {
        "mean_brightness": round(mean_brightness, 1),
        "std_brightness": round(std_brightness, 1),
        "histogram_entropy": round(entropy, 2),
        "overexposed_pct": round(overexposed_pct, 1),
        "underexposed_pct": round(underexposed_pct, 1),
    }


# ---------------------------------------------------------------------------
#  Composition (Rule of Thirds)
# ---------------------------------------------------------------------------

def _score_composition(gray: np.ndarray) -> tuple[float, dict]:
    """Rule-of-thirds + edge-based subject position analysis."""
    h, w = gray.shape

    # Detect edges for subject position
    edges = cv2.Canny(gray, 50, 150)

    # Rule of thirds: check energy at intersection points
    thirds_y = [h // 3, 2 * h // 3]
    thirds_x = [w // 3, 2 * w // 3]
    margin_y = h // 10
    margin_x = w // 10

    total_energy = float(np.sum(edges > 0)) + 1e-6
    thirds_energy = 0.0
    for ty in thirds_y:
        for tx in thirds_x:
            region = edges[
                max(0, ty - margin_y): min(h, ty + margin_y),
                max(0, tx - margin_x): min(w, tx + margin_x),
            ]
            thirds_energy += float(np.sum(region > 0))

    thirds_ratio = thirds_energy / total_energy

    # Center-weighted: subjects near center are also acceptable for ads
    cy, cx = h // 2, w // 2
    center_region = edges[
        cy - h // 4: cy + h // 4,
        cx - w // 4: cx + w // 4,
    ]
    center_ratio = float(np.sum(center_region > 0)) / total_energy

    # Edge distribution balance (left-right, top-bottom)
    left_energy = float(np.sum(edges[:, : w // 2] > 0))
    right_energy = float(np.sum(edges[:, w // 2:] > 0))
    balance_lr = 1.0 - abs(left_energy - right_energy) / (left_energy + right_energy + 1e-6)

    top_energy = float(np.sum(edges[: h // 2, :] > 0))
    bottom_energy = float(np.sum(edges[h // 2:, :] > 0))
    balance_tb = 1.0 - abs(top_energy - bottom_energy) / (top_energy + bottom_energy + 1e-6)

    # Combine
    thirds_score = min(100, thirds_ratio * 300)  # ~0.33 => 100
    center_score = min(100, center_ratio * 200)
    placement_score = max(thirds_score, center_score * 0.9)  # either is fine for ads
    balance_score = (balance_lr + balance_tb) / 2 * 100

    score = 0.6 * placement_score + 0.4 * balance_score
    score = max(0.0, min(100.0, score))

    return score, {
        "thirds_energy_ratio": round(thirds_ratio, 3),
        "center_energy_ratio": round(center_ratio, 3),
        "balance_lr": round(balance_lr, 3),
        "balance_tb": round(balance_tb, 3),
    }


# ---------------------------------------------------------------------------
#  Copy Readability (text contrast estimation)
# ---------------------------------------------------------------------------

def _score_copy_readability(gray: np.ndarray) -> tuple[float, dict]:
    """Estimate how readable overlaid text would be.

    Without actual text region detection (since text is a separate input),
    we evaluate the image's suitability for text overlay:
    - Regions of low variance (smooth areas) are good for text
    - Overall contrast range
    """
    h, w = gray.shape

    # Divide into a grid and find smoothest regions
    block_h, block_w = h // 4, w // 4
    variances = []
    for i in range(4):
        for j in range(4):
            block = gray[i * block_h: (i + 1) * block_h, j * block_w: (j + 1) * block_w]
            variances.append(float(np.var(block)))

    min_var = min(variances)
    smooth_region_pct = sum(1 for v in variances if v < np.median(variances) * 0.5) / len(variances) * 100

    # Dynamic range
    dynamic_range = float(np.max(gray)) - float(np.min(gray))

    # Score: more smooth regions + good dynamic range = better for text overlay
    smooth_score = min(100, smooth_region_pct * 3)
    range_score = min(100, dynamic_range / 2.0)

    score = 0.6 * smooth_score + 0.4 * range_score
    score = max(0.0, min(100.0, score))

    return score, {
        "smoothest_block_variance": round(min_var, 1),
        "smooth_region_pct": round(smooth_region_pct, 1),
        "dynamic_range": round(dynamic_range, 1),
    }


# ---------------------------------------------------------------------------
#  Public API
# ---------------------------------------------------------------------------

def evaluate(image_path: str) -> Layer1Scores:
    """Run all Layer 1 evaluations on an image.

    Args:
        image_path: path to the ad image file.

    Returns:
        Layer1Scores with all dimension scores (0-100).
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    sharpness, sharpness_detail = _score_sharpness(gray)
    color_harmony, color_detail = _score_color_harmony(hsv)
    lighting, lighting_detail = _score_lighting(gray)
    composition, composition_detail = _score_composition(gray)
    readability, readability_detail = _score_copy_readability(gray)

    return Layer1Scores(
        sharpness=round(sharpness, 1),
        color_harmony=round(color_harmony, 1),
        lighting_quality=round(lighting, 1),
        composition=round(composition, 1),
        copy_readability=round(readability, 1),
        sharpness_detail=sharpness_detail,
        color_detail=color_detail,
        lighting_detail=lighting_detail,
        composition_detail=composition_detail,
    )
