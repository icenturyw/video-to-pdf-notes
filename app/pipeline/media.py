import json
import os
import shutil
import time
from urllib.parse import urlparse

import requests

from .cmd import _run_command
from .constants import (
    FFMPEG_AUDIO_TIMEOUT,
    FFMPEG_COVER_TIMEOUT,
    FFMPEG_SEGMENT_TIMEOUT,
    FFMPEG_SELFTEST_TIMEOUT,
    FFPROBE_TIMEOUT,
    GROQ_MAX_FILE_BYTES,
    GROQ_MAX_RETRIES,
    MODEL_RETRYABLE_STATUS_CODES,
    PREFERRED_SUBTITLE_LANGS,
    SUBTITLE_EXTS,
    YTDLP_DOWNLOAD_TIMEOUT,
    YTDLP_METADATA_TIMEOUT,
)
from .files import _remove_file
from .httputil import _parse_retry_after_seconds
from .source import _source_input
from .transcript import cues_to_labeled_transcript, groq_payload_to_cues, parse_subtitle_cues

def _post_groq_transcription(api_key: str, model_name: str, file_path: str, mime_type: str, timeout: int) -> requests.Response:
    last_error = "Groq 转写请求失败"
    for attempt in range(1, GROQ_MAX_RETRIES + 1):
        try:
            with open(file_path, "rb") as handle:
                response = requests.post(
                    "https://api.groq.com/openai/v1/audio/transcriptions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    data={
                        "model": model_name,
                        "response_format": "verbose_json",
                        "temperature": "0",
                    },
                    files={"file": (os.path.basename(file_path), handle, mime_type)},
                    timeout=timeout,
                )
            if response.ok:
                return response
            if response.status_code in MODEL_RETRYABLE_STATUS_CODES and attempt < GROQ_MAX_RETRIES:
                time.sleep(_parse_retry_after_seconds(response, attempt))
                continue
            _raise_groq_error(response)
        except (requests.exceptions.SSLError, requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
            last_error = str(exc)
            if attempt < GROQ_MAX_RETRIES:
                time.sleep(min(20.0, 2.0 * attempt))
                continue
            raise RuntimeError(f"Groq 网络请求失败：{last_error}")
        except requests.exceptions.RequestException as exc:
            last_error = str(exc)
            break
    raise RuntimeError(last_error)


def _run_yt_dlp(url: str, work_dir: str) -> dict:
    result = _run_command(
        [
            "yt-dlp",
            "--dump-single-json",
            "--skip-download",
            "--no-playlist",
            "--no-warnings",
            url,
        ],
        cwd=work_dir,
        timeout=YTDLP_METADATA_TIMEOUT,
        error_message="yt-dlp 元数据抓取失败",
    )
    return json.loads(result.stdout)


def _run_ffprobe_metadata(video_path: str) -> dict:
    result = _run_command(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            video_path,
        ],
        timeout=FFPROBE_TIMEOUT,
        error_message="ffprobe 元数据读取失败",
    )
    payload = json.loads(result.stdout or "{}")
    format_info = payload.get("format") or {}
    duration_raw = format_info.get("duration")
    try:
        duration = int(float(duration_raw)) if duration_raw is not None else 0
    except Exception:
        duration = 0
    filename = os.path.basename(video_path)
    tags = format_info.get("tags") or {}
    title = tags.get("title") or os.path.splitext(filename)[0]
    return {
        "title": title,
        "channel": "",
        "uploader": "",
        "duration": duration,
        "upload_date": "",
        "description": "",
        "chapters": [],
        "webpage_url": "",
        "thumbnail": "",
        "_local_filename": filename,
    }


def _probe_duration_seconds(media_path: str) -> int:
    try:
        result = _run_command(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                media_path,
            ],
            timeout=FFPROBE_TIMEOUT,
            error_message="ffprobe 时长读取失败",
            raise_on_error=False,
        )
    except RuntimeError:
        return 0
    if result.returncode != 0:
        return 0
    try:
        return max(0, int(float((result.stdout or "").strip())))
    except Exception:
        return 0


def _transcode_audio(input_path: str, output_path: str, bitrate: str, work_dir: str) -> None:
    _run_command(
        [
            "ffmpeg",
            "-y",
            "-i",
            input_path,
            "-ar",
            "16000",
            "-ac",
            "1",
            "-b:a",
            bitrate,
            output_path,
        ],
        cwd=work_dir,
        timeout=FFMPEG_AUDIO_TIMEOUT,
        error_message="音频预处理失败",
    )


def _split_audio_for_groq(input_path: str, work_dir: str) -> list[str]:
    file_size = os.path.getsize(input_path)
    if file_size <= GROQ_MAX_FILE_BYTES:
        return [input_path]
    duration = _probe_duration_seconds(input_path)
    if duration <= 0:
        raise RuntimeError("音频过大且无法识别时长，无法自动切片转写")
    chunk_count = max(2, int(file_size / GROQ_MAX_FILE_BYTES) + 1)
    segment_seconds = max(300, int(duration / chunk_count) + 30)
    output_pattern = os.path.join(work_dir, "audio-transcribe-part-%02d.mp3")
    _run_command(
        [
            "ffmpeg",
            "-y",
            "-i",
            input_path,
            "-f",
            "segment",
            "-segment_time",
            str(segment_seconds),
            "-c",
            "copy",
            output_pattern,
        ],
        cwd=work_dir,
        timeout=FFMPEG_SEGMENT_TIMEOUT,
        error_message="音频切片失败",
    )
    parts = [
        os.path.join(work_dir, name)
        for name in sorted(os.listdir(work_dir))
        if name.startswith("audio-transcribe-part-") and name.endswith(".mp3")
    ]
    if not parts:
        raise RuntimeError("音频切片后未生成有效分片")
    return parts


def _build_local_video_info(job: dict) -> dict:
    video_path = _source_input(job)
    if not video_path or not os.path.exists(video_path):
        raise RuntimeError("上传的视频文件不存在")
    info = _run_ffprobe_metadata(video_path)
    if job.get("task_name"):
        info["title"] = job["task_name"]
    return info


def _normalize_subtitle_lang(lang: str) -> str:
    return (lang or "").strip().lower().replace("_", "-")


def _subtitle_lang_rank(lang: str) -> tuple[int, int, str]:
    normalized = _normalize_subtitle_lang(lang)
    if not normalized or normalized in {"live-chat", "live_chat"} or normalized.startswith("live-chat"):
        return (10_000, 10_000, normalized)
    exact = {name: idx for idx, name in enumerate(PREFERRED_SUBTITLE_LANGS)}
    if normalized in exact:
        return (0, exact[normalized], normalized)
    for idx, pref in enumerate(PREFERRED_SUBTITLE_LANGS):
        if normalized.startswith(pref + "-"):
            return (1, idx, normalized)
    if normalized.startswith("zh"):
        return (2, 0, normalized)
    return (5, 0, normalized)


def _iter_ranked_subtitle_tracks(info: dict) -> list[tuple[tuple, str, dict]]:
    ranked: list[tuple[tuple, str, dict]] = []
    buckets = (
        (0, info.get("subtitles") or {}),
        (1, info.get("automatic_captions") or {}),
    )
    ext_rank = {"json3": 0, "vtt": 1, "srv3": 2, "ttml": 3, "srt": 4}
    for source_offset, bucket in buckets:
        if not isinstance(bucket, dict):
            continue
        for lang, tracks in bucket.items():
            lang_rank = _subtitle_lang_rank(str(lang))
            if lang_rank[0] >= 10_000:
                continue
            if not isinstance(tracks, list):
                continue
            for item in tracks:
                if not isinstance(item, dict):
                    continue
                ext = str(item.get("ext") or "").lower()
                if ext not in SUBTITLE_EXTS or not item.get("url"):
                    continue
                ranked.append(
                    (
                        (source_offset, lang_rank[0], lang_rank[1], ext_rank.get(ext, 9), lang_rank[2]),
                        str(lang),
                        item,
                    )
                )
    ranked.sort(key=lambda row: row[0])
    return ranked


def _extract_subtitle_text(info: dict) -> tuple[str, str]:
    for _rank, lang, item in _iter_ranked_subtitle_tracks(info):
        try:
            response = requests.get(item["url"], timeout=20)
            response.raise_for_status()
            raw = response.text or ""
            cues = parse_subtitle_cues(raw)
            if cues:
                return cues_to_labeled_transcript(cues), lang
            stripped = raw.lstrip()
            if stripped.startswith("{") or stripped.startswith("["):
                continue
            text = _subtitle_to_plaintext(raw)
            if text.strip():
                return text, lang
        except Exception:
            continue
    return "", ""


def _run_groq_transcription(media_path: str, work_dir: str) -> str:
    api_key = (os.environ.get("GROQ_API_KEY") or "").strip()
    model_name = (os.environ.get("GROQ_TRANSCRIBE_MODEL") or "whisper-large-v3-turbo").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY 未配置")
    if not media_path or not os.path.exists(media_path):
        raise RuntimeError("转写源文件不存在")
    cleanup_paths: list[str] = []
    try:
        normalized_audio = os.path.join(work_dir, "audio-transcribe.mp3")
        cleanup_paths.append(normalized_audio)
        _transcode_audio(media_path, normalized_audio, "64k", work_dir)
        if os.path.getsize(normalized_audio) > GROQ_MAX_FILE_BYTES:
            _transcode_audio(media_path, normalized_audio, "32k", work_dir)

        cues = []
        part_paths = _split_audio_for_groq(normalized_audio, work_dir)
        cleanup_paths.extend(path for path in part_paths if path not in cleanup_paths)
        offset = 0.0
        for part_path in part_paths:
            response = _post_groq_transcription(
                api_key=api_key,
                model_name=model_name,
                file_path=part_path,
                mime_type="audio/mpeg",
                timeout=300,
            )
            _raise_groq_error(response)
            payload = response.json()
            part_cues = groq_payload_to_cues(payload, offset=offset)
            if not part_cues:
                raise RuntimeError("Groq 未返回有效转写文本")
            cues.extend(part_cues)
            part_duration = _probe_duration_seconds(part_path)
            if part_duration:
                offset += part_duration
            else:
                offset = max((cue.get("end") or cue.get("start") or offset) for cue in part_cues)
        labeled = cues_to_labeled_transcript(cues)
        if not labeled.strip():
            raise RuntimeError("Groq 未返回有效转写文本")
        return labeled
    finally:
        preserve = {os.path.abspath(media_path)}
        for path in cleanup_paths:
            if os.path.abspath(path) not in preserve:
                _remove_file(path)


def run_groq_self_test(work_dir: str) -> dict:
    api_key = (os.environ.get("GROQ_API_KEY") or "").strip()
    model_name = (os.environ.get("GROQ_TRANSCRIBE_MODEL") or "whisper-large-v3-turbo").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY 未配置")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg 未安装")

    os.makedirs(work_dir, exist_ok=True)
    audio_path = os.path.join(work_dir, "groq-self-test.wav")
    _run_command(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono",
            "-t",
            "1",
            audio_path,
        ],
        cwd=work_dir,
        timeout=FFMPEG_SELFTEST_TIMEOUT,
        error_message="测试音频生成失败",
    )

    response = _post_groq_transcription(
        api_key=api_key,
        model_name=model_name,
        file_path=audio_path,
        mime_type="audio/wav",
        timeout=120,
    )
    _raise_groq_error(response)
    payload = response.json()
    return {
        "model": model_name,
        "text": (payload.get("text") or "").strip(),
        "request_id": ((payload.get("x_groq") or {}).get("id") if isinstance(payload, dict) else "") or "",
    }


def _raise_groq_error(response: requests.Response) -> None:
    if response.ok:
        return
    body = ""
    try:
        payload = response.json()
        if isinstance(payload, dict):
            error_obj = payload.get("error")
            if isinstance(error_obj, dict):
                body = error_obj.get("message") or json.dumps(error_obj, ensure_ascii=False)
            else:
                body = json.dumps(payload, ensure_ascii=False)
        else:
            body = str(payload)
    except Exception:
        body = response.text.strip()
    body = (body or "").strip()
    summary = f"Groq API 返回 {response.status_code}"
    if body:
        summary = f"{summary}: {body[:500]}"
    raise RuntimeError(summary)


def _subtitle_to_plaintext(raw: str) -> str:
    lines = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(("WEBVTT", "Kind:", "Language:")):
            continue
        if "-->" in stripped:
            continue
        if stripped.isdigit():
            continue
        stripped = stripped.replace("&nbsp;", " ").replace("&amp;", "&")
        if "<" in stripped and ">" in stripped:
            while "<" in stripped and ">" in stripped:
                start = stripped.find("<")
                end = stripped.find(">", start)
                if end == -1:
                    break
                stripped = stripped[:start] + stripped[end + 1 :]
        if stripped:
            lines.append(stripped)
    return "\n".join(lines)


def _download_thumbnail(info: dict, work_dir: str) -> str:
    thumbnail = info.get("thumbnail")
    if not thumbnail:
        return ""
    ext = os.path.splitext(urlparse(thumbnail).path)[1] or ".jpg"
    local_path = os.path.join(work_dir, f"cover{ext}")
    response = requests.get(thumbnail, timeout=20)
    response.raise_for_status()
    with open(local_path, "wb") as handle:
        handle.write(response.content)
    return local_path


def _generate_cover_from_video(video_path: str, work_dir: str) -> str:
    if not video_path or not os.path.exists(video_path):
        return ""
    output_path = os.path.join(work_dir, "cover.jpg")
    try:
        _run_command(
            [
                "ffmpeg",
                "-y",
                "-ss",
                "10",
                "-i",
                video_path,
                "-frames:v",
                "1",
                "-q:v",
                "2",
                output_path,
            ],
            cwd=work_dir,
            timeout=FFMPEG_COVER_TIMEOUT,
            error_message="封面抽取失败",
        )
    except RuntimeError:
        return ""
    if not os.path.exists(output_path):
        return ""
    return output_path


def _existing_frame_source(work_dir: str) -> str:
    if not work_dir or not os.path.isdir(work_dir):
        return ""
    try:
        names = os.listdir(work_dir)
    except OSError:
        return ""
    for name in sorted(names):
        if name.startswith("frame-source."):
            path = os.path.join(work_dir, name)
            if os.path.isfile(path):
                return path
    return ""


def _download_video_for_frames(source_input: str, work_dir: str, *, is_local_source: bool = False) -> str:
    if is_local_source:
        if not os.path.exists(source_input):
            raise RuntimeError("上传视频文件不存在")
        return source_input
    existing = _existing_frame_source(work_dir)
    if existing:
        return existing
    output_template = os.path.join(work_dir, "frame-source.%(ext)s")
    _run_command(
        [
            "yt-dlp",
            "-f",
            "bv*[height<=480]/b[height<=480]/best[height<=480]/best",
            "--no-playlist",
            "-o",
            output_template,
            source_input,
        ],
        cwd=work_dir,
        timeout=YTDLP_DOWNLOAD_TIMEOUT,
        error_message="抽帧视频下载失败",
    )
    existing = _existing_frame_source(work_dir)
    if existing:
        return existing
    raise RuntimeError("抽帧视频文件不存在")

