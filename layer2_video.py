"""
Layer 2 — Video: MLLM analysis for video ad.

Pipeline (no training required):
  1. Extract keyframes via scene detection
  2. Describe each keyframe with image MLLM
  3. Transcribe audio via Whisper ASR
  4. Synthesize all information with LLM for final scored report

Analysis dimensions:
  - 视觉内容层 (Visual Content)
  - 时序结构层 (Temporal Structure)
  - 音频层 (Audio)
  - 情感与感知层 (Emotion & Perception)
"""

import base64
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from openai import OpenAI

from models import VideoReport


# ---------------------------------------------------------------------------
#  Step 1: Keyframe extraction
# ---------------------------------------------------------------------------

def extract_keyframes(
    video_path: str,
    max_frames: int = 8,
    method: str = "scene_detect",
) -> list[str]:
    """Extract keyframes from video using ffmpeg.

    Args:
        video_path: path to the video file.
        max_frames: maximum number of keyframes to extract.
        method: "scene_detect" uses ffmpeg scene change filter,
                "uniform" samples at equal intervals.

    Returns:
        List of paths to extracted keyframe images.
    """
    tmp_dir = tempfile.mkdtemp(prefix="ad_keyframes_")

    if method == "scene_detect":
        # Use ffmpeg scene detection filter
        # select='gt(scene,0.3)' detects scene changes with threshold 0.3
        cmd = [
            "ffmpeg", "-i", video_path,
            "-vf", "select='gt(scene\\,0.3)',setpts=N/FRAME_RATE/TB",
            "-frames:v", str(max_frames),
            "-fps_mode", "vfr",
            os.path.join(tmp_dir, "frame_%03d.jpg"),
            "-y", "-loglevel", "warning",
        ]
    else:
        # Uniform sampling: get video duration first, then sample at intervals
        probe_cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            video_path,
        ]
        result = subprocess.run(probe_cmd, capture_output=True, text=True)
        duration = float(result.stdout.strip()) if result.stdout.strip() else 10.0
        interval = duration / (max_frames + 1)

        cmd = [
            "ffmpeg", "-i", video_path,
            "-vf", f"fps=1/{interval:.2f}",
            "-frames:v", str(max_frames),
            os.path.join(tmp_dir, "frame_%03d.jpg"),
            "-y", "-loglevel", "warning",
        ]

    result = subprocess.run(cmd, capture_output=True)

    # If scene_detect failed, fall back to uniform sampling
    if result.returncode != 0 and method == "scene_detect":
        return extract_keyframes(video_path, max_frames=max_frames, method="uniform")

    # Collect extracted frames
    frames = sorted(Path(tmp_dir).glob("frame_*.jpg"))

    # If scene_detect yielded too few frames, fall back to uniform
    if len(frames) < 2 and method == "scene_detect":
        return extract_keyframes(video_path, max_frames=max_frames, method="uniform")

    return [str(f) for f in frames[:max_frames]]


# ---------------------------------------------------------------------------
#  Step 2: Describe keyframes with image MLLM
# ---------------------------------------------------------------------------

FRAME_DESCRIBE_PROMPT = """请简要描述这个广告视频的关键帧画面内容，包括：
1. 画面中的主要元素（人物、产品、场景、文字等）
2. 色调和氛围
3. 这一帧在广告中可能的作用（开场/产品展示/情感渲染/CTA等）

请用 2-3 句话简洁描述，不要输出 JSON。"""


def _encode_image(image_path: str) -> tuple[str, str]:
    suffix = Path(image_path).suffix.lower()
    media_type = {
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".png": "image/png", ".webp": "image/webp",
    }.get(suffix, "image/jpeg")
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return b64, media_type


def describe_keyframes(
    frame_paths: list[str],
    client: OpenAI,
    model: str = "gpt-4o",
) -> list[dict]:
    """Describe each keyframe using image MLLM.

    Returns list of {frame_index, path, description}.
    """
    descriptions = []
    for i, fpath in enumerate(frame_paths):
        b64, media_type = _encode_image(fpath)
        response = client.chat.completions.create(
            model=model,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": f"这是广告视频的第 {i+1}/{len(frame_paths)} 个关键帧。\n\n{FRAME_DESCRIBE_PROMPT}"},
                    {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{b64}", "detail": "low"}},
                ],
            }],
            max_tokens=500,
            temperature=0.3,
        )
        desc = response.choices[0].message.content.strip()
        descriptions.append({"frame_index": i + 1, "path": fpath, "description": desc})
    return descriptions


# ---------------------------------------------------------------------------
#  Step 3: Audio transcription via Whisper API
# ---------------------------------------------------------------------------

def transcribe_audio(
    video_path: str,
    client: OpenAI,
    whisper_model: str = "whisper-1",
) -> str:
    """Extract audio from video and transcribe with Whisper.

    Returns transcript text.
    """
    # Extract audio to tmp wav
    tmp_audio = tempfile.mktemp(suffix=".wav", prefix="ad_audio_")
    cmd = [
        "ffmpeg", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        tmp_audio,
        "-y", "-loglevel", "warning",
    ]
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError:
        return ""  # No audio track or ffmpeg error

    if not os.path.exists(tmp_audio) or os.path.getsize(tmp_audio) < 1000:
        return ""  # Too small, likely silence

    try:
        with open(tmp_audio, "rb") as audio_file:
            result = client.audio.transcriptions.create(
                model=whisper_model,
                file=audio_file,
                response_format="text",
            )
        return result.strip() if isinstance(result, str) else result.text.strip()
    except Exception:
        return ""
    finally:
        if os.path.exists(tmp_audio):
            os.remove(tmp_audio)


# ---------------------------------------------------------------------------
#  Step 4: Synthesize — LLM final analysis
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """你是一位资深的广告视频评审专家。你将收到一个广告视频的关键帧描述和音频转录文本，
需要对该视频广告进行全面分析。

请用 Chain-of-Thought 的方式逐步分析，最后输出 **严格合法的 JSON**（不要包含 markdown 代码块标记）。"""


def _build_synthesis_prompt(
    frame_descriptions: list[dict],
    transcript: str,
    ad_copy: Optional[str] = None,
) -> str:
    # Format frame descriptions
    frames_text = ""
    for fd in frame_descriptions:
        frames_text += f"### 关键帧 {fd['frame_index']}\n{fd['description']}\n\n"

    transcript_block = transcript if transcript else "（无音频/无法提取语音）"

    copy_block = ""
    if ad_copy:
        copy_block = f"\n## 配套广告文案\n\n{ad_copy}\n"

    return f"""## 视频关键帧描述（按时间顺序）

{frames_text}

## 音频转录文本

{transcript_block}
{copy_block}
---

请按以下四大维度逐步分析这个广告视频，每个维度下包含若干子指标。
每个子指标给出 score (0-100)、comment (简要评价)。
每个大维度给出 score (0-100)、comment (总体评价)、level ("good"/"acceptable"/"poor")。

### 1. 视觉内容层 (visual_content)

子指标：
- **frame_quality**: 画面质量 — 关键帧的清晰度、色彩表现
- **color_usage**: 色彩运用 — 整体色彩风格是否统一、是否契合品牌
- **composition**: 构图与布局 — 各帧的构图是否合理、视觉焦点是否明确
- **brand_presentation**: 品牌元素呈现 — Logo、产品、品牌色的露出效果
- **product_display**: 产品展示 — 产品的展示是否清晰、有吸引力

### 2. 时序结构层 (temporal_structure)

子指标：
- **pacing_rhythm**: 节奏把控 — 视频整体节奏是否合理（太快/太慢/恰当）
- **narrative_structure**: 叙事结构 — 是否有清晰的开头-发展-高潮-结尾
- **transition_smoothness**: 转场流畅度 — 场景切换是否自然
- **opening_hook**: 开头吸引力 — 前 3 秒是否能抓住注意力
- **cta_timing**: CTA 时机 — 行动号召出现的时间和方式是否合理

### 3. 音频层 (audio_layer)

子指标：
- **bgm_fitness**: 背景音乐适配度 — BGM 与画面、品牌调性是否匹配
- **voiceover_clarity**: 旁白清晰度 — 语音是否清晰、语速是否合适
- **audio_visual_sync**: 音画同步 — 声音与画面的节奏是否协调
- **volume_balance**: 音量平衡 — 各音频元素（旁白、BGM、音效）是否平衡

### 4. 情感与感知层 (emotion_perception)

子指标：
- **emotional_arc**: 情绪引导 — 是否构建了有效的情感曲线
- **brand_recall**: 品牌记忆度 — 看完后能否记住品牌/产品
- **memorability**: 记忆点 — 是否有令人印象深刻的画面或台词
- **audience_fit**: 目标受众契合度 — 内容风格是否适合目标受众
- **cta_effectiveness**: 行动号召力 — 是否能有效促使观众采取行动

### 输出格式

{{
  "visual_content": {{
    "score": 0, "comment": "", "level": "",
    "sub_scores": {{
      "frame_quality": {{"score": 0, "comment": ""}},
      "color_usage": {{"score": 0, "comment": ""}},
      "composition": {{"score": 0, "comment": ""}},
      "brand_presentation": {{"score": 0, "comment": ""}},
      "product_display": {{"score": 0, "comment": ""}}
    }}
  }},
  "temporal_structure": {{
    "score": 0, "comment": "", "level": "",
    "sub_scores": {{
      "pacing_rhythm": {{"score": 0, "comment": ""}},
      "narrative_structure": {{"score": 0, "comment": ""}},
      "transition_smoothness": {{"score": 0, "comment": ""}},
      "opening_hook": {{"score": 0, "comment": ""}},
      "cta_timing": {{"score": 0, "comment": ""}}
    }}
  }},
  "audio_layer": {{
    "score": 0, "comment": "", "level": "",
    "sub_scores": {{
      "bgm_fitness": {{"score": 0, "comment": ""}},
      "voiceover_clarity": {{"score": 0, "comment": ""}},
      "audio_visual_sync": {{"score": 0, "comment": ""}},
      "volume_balance": {{"score": 0, "comment": ""}}
    }}
  }},
  "emotion_perception": {{
    "score": 0, "comment": "", "level": "",
    "sub_scores": {{
      "emotional_arc": {{"score": 0, "comment": ""}},
      "brand_recall": {{"score": 0, "comment": ""}},
      "memorability": {{"score": 0, "comment": ""}},
      "audience_fit": {{"score": 0, "comment": ""}},
      "cta_effectiveness": {{"score": 0, "comment": ""}}
    }}
  }},
  "overall_score": 0,
  "issues": ["问题1", "问题2"],
  "suggestions": ["建议1", "建议2"]
}}

请直接输出 JSON，不要包含任何 markdown 标记。"""


# ---------------------------------------------------------------------------
#  Public API
# ---------------------------------------------------------------------------

def evaluate(
    video_path: str,
    *,
    ad_copy: Optional[str] = None,
    max_keyframes: int = 8,
    keyframe_method: str = "scene_detect",
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: str = "gpt-4o",
    whisper_model: str = "whisper-1",
) -> VideoReport:
    """Run the full video analysis pipeline.

    Pipeline:
      1. Extract keyframes (ffmpeg scene detection / uniform sampling)
      2. Describe each keyframe with image MLLM
      3. Transcribe audio via Whisper ASR
      4. Synthesize all info with LLM for final scored report

    Args:
        video_path: path to the video file.
        ad_copy: optional ad copy text to provide context.
        max_keyframes: max number of keyframes to extract.
        keyframe_method: "scene_detect" or "uniform".
        base_url: OpenAI-compatible API base URL.
        api_key: API key.
        model: MLLM / LLM model name.
        whisper_model: Whisper model name for ASR.

    Returns:
        VideoReport with four-layer analysis.
    """
    client_kwargs = {}
    if base_url:
        client_kwargs["base_url"] = base_url
    if api_key:
        client_kwargs["api_key"] = api_key
    client = OpenAI(**client_kwargs)

    # Step 1: Extract keyframes
    print("[Video] Step 1/4: Extracting keyframes...")
    frame_paths = extract_keyframes(video_path, max_frames=max_keyframes, method=keyframe_method)
    print(f"[Video] Extracted {len(frame_paths)} keyframes.")

    # Step 2: Describe keyframes
    print("[Video] Step 2/4: Describing keyframes with MLLM...")
    frame_descriptions = describe_keyframes(frame_paths, client, model=model)

    # Step 3: Transcribe audio
    print("[Video] Step 3/4: Transcribing audio with Whisper...")
    transcript = transcribe_audio(video_path, client, whisper_model=whisper_model)
    if transcript:
        print(f"[Video] Transcript length: {len(transcript)} chars.")
    else:
        print("[Video] No transcript available (no audio or transcription failed).")

    # Step 4: Synthesize with LLM
    print("[Video] Step 4/4: Synthesizing analysis with LLM...")
    synthesis_prompt = _build_synthesis_prompt(frame_descriptions, transcript, ad_copy)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": synthesis_prompt},
        ],
        max_tokens=4000,
        temperature=0.3,
    )

    raw = response.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()

    data = json.loads(raw)

    # Cleanup temp keyframe files
    for fp in frame_paths:
        try:
            os.remove(fp)
        except OSError:
            pass

    return VideoReport(
        visual_content=data.get("visual_content", {}),
        temporal_structure=data.get("temporal_structure", {}),
        audio_layer=data.get("audio_layer", {}),
        emotion_perception=data.get("emotion_perception", {}),
        overall_score=float(data.get("overall_score", 0)),
        issues=data.get("issues", []),
        suggestions=data.get("suggestions", []),
        keyframe_descriptions=[fd["description"] for fd in frame_descriptions],
        transcript=transcript,
        raw_response=raw,
    )
