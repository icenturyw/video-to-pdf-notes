import json
import os
import re
import shutil

import numpy as np
from PIL import Image
from PIL import ImageFilter
from PIL import ImageStat

from .cmd import _run_command
from .constants import (
    FFMPEG_FRAME_TIMEOUT,
    FRAME_BLACK_BRIGHTNESS_THRESHOLD,
    FRAME_BLACK_CONTRAST_THRESHOLD,
    FRAME_DEDUPE_BRIGHTNESS_THRESHOLD,
    FRAME_DEDUPE_HAMMING_THRESHOLD,
    FRAME_DEDUPE_HASH_SIZE,
    FRAME_EXTRACTION_MAX_CANDIDATES,
    FRAME_EXTRACTION_OVERSAMPLE,
    FRAME_PRIORITY_MAX_COLORS,
)
from .files import _cleanup_intermediate_media, _copy_if_exists, _source_asset_dir
from .media import _download_video_for_frames
from .source import _is_local_source, _source_input
from .store import append_job_log, ensure_job_not_cancelled, set_processing_stage, upsert_cached_asset

def _frame_target_count(duration_seconds: int | None) -> int:
    target_count = 4
    if duration_seconds:
        if duration_seconds >= 3600:
            target_count = 8
        elif duration_seconds >= 1800:
            target_count = 6
        elif duration_seconds >= 900:
            target_count = 5
    return target_count


def _candidate_frame_count(target_count: int) -> int:
    return min(max(target_count + 4, target_count * FRAME_EXTRACTION_OVERSAMPLE), FRAME_EXTRACTION_MAX_CANDIDATES)


def _frame_signature(path: str, hash_size: int = FRAME_DEDUPE_HASH_SIZE) -> tuple[int, int] | None:
    try:
        with Image.open(path) as image:
            grayscale = image.convert("L").resize((hash_size, hash_size))
            pixels = list(grayscale.getdata())
    except Exception:
        return None
    if not pixels:
        return None
    average = sum(pixels) / len(pixels)
    bits = 0
    for value in pixels:
        bits = (bits << 1) | int(value >= average)
    return bits, int(round(average))


def _hamming_distance(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def _frame_visual_stats(path: str) -> tuple[float, float] | None:
    try:
        with Image.open(path) as image:
            grayscale = image.convert("L")
            stat = ImageStat.Stat(grayscale)
    except Exception:
        return None
    if not stat.mean or not stat.stddev:
        return None
    return float(stat.mean[0]), float(stat.stddev[0])


def _is_black_frame(path: str) -> bool:
    stats = _frame_visual_stats(path)
    if stats is None:
        return False
    brightness, contrast = stats
    return brightness <= FRAME_BLACK_BRIGHTNESS_THRESHOLD and contrast <= FRAME_BLACK_CONTRAST_THRESHOLD


def _trim_intro_outro_candidates(frame_paths: list[str], target_count: int) -> list[str]:
    if len(frame_paths) <= max(target_count + 1, 4):
        return frame_paths
    trim_each_side = max(1, int(len(frame_paths) * 0.12))
    max_trim = max(1, (len(frame_paths) - target_count) // 2)
    trim_each_side = min(trim_each_side, max_trim)
    if trim_each_side <= 0:
        return frame_paths
    trimmed = frame_paths[trim_each_side : len(frame_paths) - trim_each_side]
    return trimmed or frame_paths


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _frame_priority_score(path: str) -> tuple[float, dict[str, float]]:
    try:
        with Image.open(path) as image:
            rgb = image.convert("RGB").resize((320, 180))
            edge_image = rgb.convert("L").filter(ImageFilter.FIND_EDGES)
            grayscale = np.asarray(rgb.convert("L"), dtype=np.float32)
            rgb_array = np.asarray(rgb, dtype=np.float32)
            edge_array = np.asarray(edge_image, dtype=np.float32)
    except Exception:
        return 0.0, {"priority": 0.0}

    brightness = float(grayscale.mean())
    contrast = float(grayscale.std())
    edge_density = float((edge_array > 28).mean())
    whitespace_ratio = float((grayscale >= 215).mean())
    dark_ratio = float((grayscale <= 55).mean())

    quantized = (rgb_array // 32).astype(np.uint8)
    flat_quantized = quantized.reshape(-1, 3)
    unique_colors = int(len(np.unique(flat_quantized, axis=0)))
    low_palette_score = _clamp01((FRAME_PRIORITY_MAX_COLORS - unique_colors) / FRAME_PRIORITY_MAX_COLORS)

    red = rgb_array[:, :, 0]
    green = rgb_array[:, :, 1]
    blue = rgb_array[:, :, 2]
    green_ratio = float(((green > 70) & (green - red > 18) & (green - blue > 18)).mean())

    text_density = _clamp01(edge_density * 7.5 + contrast / 140.0)
    slide_score = (
        text_density * 0.9
        + whitespace_ratio * 0.95
        + low_palette_score * 0.85
        + _clamp01(brightness / 255.0) * 0.35
    )
    code_score = (
        text_density * 1.0
        + dark_ratio * 1.05
        + _clamp01(contrast / 110.0) * 0.45
        + low_palette_score * 0.35
    )
    board_score = (
        text_density * 0.85
        + green_ratio * 1.3
        + _clamp01(contrast / 110.0) * 0.35
    )
    formula_score = (
        text_density * 1.05
        + whitespace_ratio * 0.75
        + low_palette_score * 0.55
        + _clamp01((255.0 - abs(brightness - 210.0)) / 255.0) * 0.25
    )
    priority = max(slide_score, code_score, board_score, formula_score) + text_density * 0.25
    return priority, {
        "priority": priority,
        "text_density": text_density,
        "slide": slide_score,
        "code": code_score,
        "board": board_score,
        "formula": formula_score,
    }


def _prioritize_content_frames(frame_paths: list[str], keep_limit: int) -> list[str]:
    if not frame_paths or keep_limit <= 0:
        return []
    scored = []
    for index, path in enumerate(frame_paths):
        score, details = _frame_priority_score(path)
        scored.append((score, details.get("text_density", 0.0), -index, index, path))
    scored.sort(reverse=True)
    chosen = sorted(scored[:keep_limit], key=lambda item: item[3])
    return [item[4] for item in chosen]


def _section_text_blob(section: dict) -> str:
    parts = [
        str(section.get("heading") or ""),
        str(section.get("goal") or ""),
        " ".join(section.get("bullets") or []),
        " ".join(section.get("section_summary") or []),
    ]
    for subsection in section.get("subsections") or []:
        parts.extend(
            [
                str(subsection.get("heading") or ""),
                " ".join(subsection.get("paragraphs") or []),
                " ".join(subsection.get("bullets") or []),
                " ".join(subsection.get("important") or []),
                " ".join(subsection.get("knowledge") or []),
                " ".join(subsection.get("warnings") or []),
                str(((subsection.get("formula") or {}).get("title")) or ""),
                str(((subsection.get("formula") or {}).get("expression")) or ""),
                str(((subsection.get("code") or {}).get("caption")) or ""),
                str(((subsection.get("code") or {}).get("content")) or ""),
            ]
        )
    return " ".join(parts).lower()


def _section_preference_weights(section: dict) -> dict[str, float]:
    text = _section_text_blob(section)
    weights = {"slide": 0.0, "code": 0.0, "board": 0.0, "formula": 0.0}
    keyword_groups = {
        "code": ["代码", "编程", "实现", "函数", "脚本", "接口", "算法", "python", "java", "cpp", "rust", "sql"],
        "formula": ["公式", "推导", "定理", "证明", "方程", "数学", "符号", "计算", "矩阵", "概率", "损失函数"],
        "board": ["板书", "手写", "演算", "草图", "图解", "步骤", "证明", "推演"],
        "slide": ["ppt", "课件", "概念", "定义", "总结", "目录", "框架", "流程", "原理", "结构"],
    }
    for label, keywords in keyword_groups.items():
        for keyword in keywords:
            if keyword in text:
                weights[label] += 1.0
    if not any(weights.values()):
        weights["slide"] = 0.4
        weights["formula"] = 0.2
        weights["code"] = 0.2
    return weights


def _section_chunk_index(section: dict, chunk_count_hint: int) -> int:
    heading = str(section.get("heading") or "").strip()
    match = re.match(r"^第(\d+)部分：", heading)
    if match:
        try:
            return max(0, min(chunk_count_hint - 1, int(match.group(1)) - 1))
        except Exception:
            return 0
    return -1


def _dedupe_similar_frames(frame_paths: list[str], keep_limit: int) -> list[str]:
    if not frame_paths or keep_limit <= 0:
        return []
    kept: list[str] = []
    signatures: dict[str, tuple[int, int] | None] = {}
    for path in frame_paths:
        frame_signature = _frame_signature(path)
        signatures[path] = frame_signature
        if frame_signature is None:
            kept.append(path)
        else:
            is_duplicate = False
            for candidate in kept:
                candidate_signature = signatures.get(candidate)
                if candidate_signature is None:
                    continue
                frame_hash, frame_brightness = frame_signature
                candidate_hash, candidate_brightness = candidate_signature
                if (
                    _hamming_distance(frame_hash, candidate_hash) <= FRAME_DEDUPE_HAMMING_THRESHOLD
                    and abs(frame_brightness - candidate_brightness) <= FRAME_DEDUPE_BRIGHTNESS_THRESHOLD
                ):
                    is_duplicate = True
                    break
            if not is_duplicate:
                kept.append(path)
        if len(kept) >= keep_limit:
            break

    if len(kept) < keep_limit:
        for path in frame_paths:
            if path in kept:
                continue
            kept.append(path)
            if len(kept) >= keep_limit:
                break
    return kept[:keep_limit]


def _extract_frame_images(video_path: str, work_dir: str, duration_seconds: int | None) -> list[str]:
    frames_dir = os.path.join(work_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    target_count = _frame_target_count(duration_seconds)
    candidate_count = _candidate_frame_count(target_count)
    interval = max(20, int((duration_seconds or 900) / (candidate_count + 1)))
    pattern = os.path.join(frames_dir, "frame-%03d.jpg")
    _run_command(
        [
            "ffmpeg",
            "-y",
            "-i",
            video_path,
            "-vf",
            f"fps=1/{interval},scale='min(1280,iw)':-2",
            "-frames:v",
            str(candidate_count),
            pattern,
        ],
        cwd=work_dir,
        timeout=FFMPEG_FRAME_TIMEOUT,
        error_message="关键帧抽取失败",
    )
    frame_paths = [
        os.path.join(frames_dir, name)
        for name in sorted(os.listdir(frames_dir))
        if name.endswith(".jpg")
    ]
    trimmed_paths = _trim_intro_outro_candidates(frame_paths, target_count)
    filtered_paths = [path for path in trimmed_paths if not _is_black_frame(path)]
    candidate_paths = filtered_paths or trimmed_paths or frame_paths
    deduped_paths = _dedupe_similar_frames(candidate_paths, keep_limit=len(candidate_paths))
    selected = _prioritize_content_frames(deduped_paths, keep_limit=target_count)
    selected_set = set(selected)
    for path in frame_paths:
        if path not in selected_set and os.path.exists(path):
            os.remove(path)
    _write_frames_meta(frames_dir, interval, duration_seconds, selected)
    return selected


def _frame_index_from_path(path: str) -> int | None:
    match = re.search(r"frame-(\d+)", os.path.basename(path), flags=re.IGNORECASE)
    if not match:
        return None
    return int(match.group(1))


def _write_frames_meta(frames_dir: str, interval: int, duration_seconds: int | None, frame_paths: list[str]) -> None:
    frames = []
    for path in frame_paths:
        index = _frame_index_from_path(path)
        time_s = None if index is None else max(0, (index - 1) * interval)
        frames.append({"file": os.path.basename(path), "time": time_s})
    payload = {"interval": interval, "duration": duration_seconds or 0, "frames": frames}
    with open(os.path.join(frames_dir, "meta.json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def _load_frames_meta(frames_dir: str) -> dict:
    path = os.path.join(frames_dir, "meta.json")
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _copy_frames_dir(src_dir: str, dst_dir: str) -> list[str]:
    if not src_dir or not os.path.isdir(src_dir):
        return []
    if os.path.abspath(src_dir) == os.path.abspath(dst_dir):
        return [
            os.path.join(dst_dir, name)
            for name in sorted(os.listdir(dst_dir))
            if name.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        ]
    os.makedirs(dst_dir, exist_ok=True)
    copied = []
    for name in sorted(os.listdir(src_dir)):
        src = os.path.join(src_dir, name)
        dst = os.path.join(dst_dir, name)
        if name.lower() == "meta.json" or name.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            shutil.copy2(src, dst)
            if name.lower() != "meta.json":
                copied.append(dst)
    return copied


def _section_time_pool(frame_meta: list[dict], section: dict) -> list[dict]:
    start = section.get("_start")
    end = section.get("_end")
    timed_frames = [item for item in frame_meta if item.get("time") is not None]
    if start is None or end is None or not timed_frames:
        return []
    start_s = float(start)
    end_s = float(end) if end is not None else start_s
    if end_s <= start_s:
        end_s = start_s + 1
    primary = [item for item in timed_frames if start_s <= item["time"] < end_s]
    if primary:
        return primary
    return [item for item in timed_frames if (start_s - 20) <= item["time"] < (end_s + 20)]


def _build_section_images(frame_paths: list[str], sections: list[dict]) -> list[str]:
    if not frame_paths or not sections:
        return []
    frames_dir = os.path.dirname(frame_paths[0])
    timeline = _load_frames_meta(frames_dir)
    time_by_file = {
        str(item.get("file") or ""): item.get("time")
        for item in (timeline.get("frames") or [])
        if isinstance(item, dict)
    }
    interval = timeline.get("interval")
    frame_meta = []
    for index, path in enumerate(frame_paths):
        score, details = _frame_priority_score(path)
        time_s = time_by_file.get(os.path.basename(path))
        if time_s is None and interval:
            frame_index = _frame_index_from_path(path)
            if frame_index is not None:
                time_s = max(0, (frame_index - 1) * int(interval))
        frame_meta.append(
            {
                "index": index,
                "path": path,
                "priority": score,
                "details": details,
                "time": time_s,
            }
        )

    chunk_markers = [value for value in (_section_chunk_index(section, len(sections)) for section in sections) if value >= 0]
    chunk_count_hint = (max(chunk_markers) + 1) if chunk_markers else 0
    used_paths: set[str] = set()
    picks = []

    for section_index, section in enumerate(sections):
        preferred = _section_preference_weights(section)
        chunk_index = _section_chunk_index(section, chunk_count_hint) if chunk_count_hint else -1
        time_pool = _section_time_pool(frame_meta, section)

        if time_pool:
            primary_pool = time_pool
        elif chunk_index >= 0 and chunk_count_hint > 0:
            start = int(chunk_index * len(frame_meta) / chunk_count_hint)
            end = max(start + 1, int((chunk_index + 1) * len(frame_meta) / chunk_count_hint))
            primary_pool = frame_meta[start:end]
        else:
            primary_pool = frame_meta

        def rank(pool: list[dict]) -> list[dict]:
            ranked = []
            for item in pool:
                if item["path"] in used_paths:
                    continue
                details = item["details"]
                weighted_score = item["priority"] * 0.55
                weighted_score += details.get("slide", 0.0) * preferred.get("slide", 0.0)
                weighted_score += details.get("code", 0.0) * preferred.get("code", 0.0)
                weighted_score += details.get("board", 0.0) * preferred.get("board", 0.0)
                weighted_score += details.get("formula", 0.0) * preferred.get("formula", 0.0)
                weighted_score += details.get("text_density", 0.0) * 0.15
                ranked.append((weighted_score, -item["index"], item))
            ranked.sort(reverse=True)
            return [item for _, _, item in ranked]

        ranked_primary = rank(primary_pool)
        ranked_fallback = rank(frame_meta)
        chosen = (ranked_primary or ranked_fallback or [None])[0]
        if chosen is None:
            continue
        used_paths.add(chosen["path"])
        picks.append(chosen["path"])
        if len(used_paths) >= len(frame_meta):
            used_paths.clear()

    return picks


def _ensure_frames_for_job(
    app,
    database_path: str,
    job_id: int,
    job: dict,
    info: dict,
    normalized_source_url: str,
    section_images: list[str],
) -> list[str]:
    if section_images:
        return section_images
    append_job_log(database_path, job_id, "缓存中没有关键帧，开始补抽正文配图")
    set_processing_stage(database_path, job_id, "extracting_frames")
    ensure_job_not_cancelled(database_path, job_id)
    video_path = _download_video_for_frames(
        _source_input(job),
        job["work_dir"],
        is_local_source=_is_local_source(job),
    )
    frame_paths = _extract_frame_images(video_path, job["work_dir"], info.get("duration"))
    removed = _cleanup_intermediate_media(
        job["work_dir"],
        preserve_paths={job.get("uploaded_video_path") or "", _source_input(job)},
    )
    if removed:
        append_job_log(database_path, job_id, f"已清理 {removed} 个抽帧中间文件")
    asset_dir = _source_asset_dir(app.config["ASSET_DIR"], normalized_source_url)
    if normalized_source_url:
        os.makedirs(asset_dir, exist_ok=True)
        asset_frames_dir = os.path.join(asset_dir, "frames")
        _copy_frames_dir(os.path.join(job["work_dir"], "frames"), asset_frames_dir)
        cover_path = ""
        for candidate in ("cover.jpg", "cover.png", "cover.webp"):
            possible = os.path.join(job["work_dir"], candidate)
            if os.path.exists(possible):
                cover_path = possible
                break
        upsert_cached_asset(
            database_path,
            normalized_source_url,
            job["platform"],
            info.get("title") or "",
            os.path.join(asset_dir, "metadata.json") if os.path.exists(os.path.join(asset_dir, "metadata.json")) else (job.get("metadata_json_path") or ""),
            os.path.join(asset_dir, "transcript.txt") if os.path.exists(os.path.join(asset_dir, "transcript.txt")) else (job.get("transcript_path") or ""),
            cover_path or "",
            asset_frames_dir,
        )
    append_job_log(database_path, job_id, f"关键帧补抽完成，共生成 {len(frame_paths)} 张")
    return frame_paths

