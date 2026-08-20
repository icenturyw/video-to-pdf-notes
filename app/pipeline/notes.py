import json
import re
import time
from datetime import datetime, timedelta

import requests

from ..auth import decrypt_secret
from ..db import get_conn
from .constants import (
    MODEL_MAX_RETRIES,
    MODEL_RETRYABLE_STATUS_CODES,
    OPENROUTER_LIMIT_PER_MINUTE,
    OUTPUT_MODE_SPECS,
    SKILL_SYSTEM_PROMPT,
)
from .httputil import _parse_retry_after_seconds, _response_error_message, _summarize_payload
from .store import append_job_log, ensure_job_not_cancelled
from .transcript import format_timestamp, normalize_video_chapters, split_transcript, split_transcript_for_notes


_split_transcript = split_transcript

def _provider_name(api_base_url: str) -> str:
    normalized = (api_base_url or "").strip().lower()
    if "openrouter.ai" in normalized:
        return "openrouter"
    return "generic"


def _check_and_record_rate_limit(database_path: str, user_id: int, provider: str) -> float:
    if provider != "openrouter":
        return 0.0
    window_start_dt = datetime.utcnow() - timedelta(minutes=1)
    window_start = window_start_dt.strftime("%Y-%m-%d %H:%M:%S")
    with get_conn(database_path) as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS request_count, MIN(created_at) AS oldest_created_at
            FROM api_request_logs
            WHERE user_id = ? AND provider = ? AND created_at >= ?
            """,
            (user_id, provider, window_start),
        ).fetchone()
        request_count = int(row["request_count"])
        if request_count >= OPENROUTER_LIMIT_PER_MINUTE:
            oldest = row.get("oldest_created_at") or window_start
            try:
                oldest_dt = datetime.strptime(oldest, "%Y-%m-%d %H:%M:%S")
            except Exception:
                oldest_dt = window_start_dt
            delay = max(1.0, 61.0 - (datetime.utcnow() - oldest_dt).total_seconds())
            return delay
        conn.execute(
            "INSERT INTO api_request_logs(user_id, provider) VALUES (?, ?)",
            (user_id, provider),
        )
    return 0.0


class RetryableModelPayloadError(RuntimeError):
    def __init__(self, message: str, wait_seconds: float = 0.0):
        super().__init__(message)
        self.wait_seconds = wait_seconds


def _payload_error_retry_delay(error_obj: dict) -> float:
    code = str(error_obj.get("code") or "").strip()
    message = str(error_obj.get("message") or "").lower()
    if code in {"408", "429", "500", "502", "503", "504"}:
        return 18.0
    if "rate increased too quickly" in message:
        return 20.0
    if "upstream error" in message:
        return 15.0
    return 0.0


def _extract_model_content(payload: object) -> str:
    if not isinstance(payload, dict):
        raise RuntimeError(f"模型返回非 JSON 对象：{_summarize_payload(payload)}")

    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0] if isinstance(choices[0], dict) else {}
        message = first.get("message") if isinstance(first, dict) else {}
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content
            if isinstance(content, list):
                parts = []
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text" and item.get("text"):
                        parts.append(str(item["text"]))
                merged = "".join(parts).strip()
                if merged:
                    return merged

    # Some providers may expose a top-level error or a different payload shape even on HTTP 200.
    error_obj = payload.get("error")
    if error_obj:
        if isinstance(error_obj, dict):
            retry_delay = _payload_error_retry_delay(error_obj)
            summary = f"模型返回错误对象：{_summarize_payload(error_obj)}"
            if retry_delay > 0:
                raise RetryableModelPayloadError(summary, wait_seconds=retry_delay)
            raise RuntimeError(summary)
        raise RuntimeError(f"模型返回错误对象：{_summarize_payload(error_obj)}")

    for key in ("output_text", "text", "content"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value

    raise RuntimeError(f"模型返回缺少 choices/content：{_summarize_payload(payload)}")


def _build_user_prompt(job: dict, info: dict, chunk: dict, chunk_index: int, chunk_count: int) -> str:
    mode = OUTPUT_MODE_SPECS.get(job.get("output_mode") or "full_notes", OUTPUT_MODE_SPECS["full_notes"])
    chapters = [
        {
            "title": item["title"],
            "start": format_timestamp(item["start"]),
            "end": format_timestamp(item["end"]),
        }
        for item in normalize_video_chapters(info)[:40]
    ]
    chapter_title = (chunk.get("chapter_title") or "").strip()
    time_range = ""
    if chunk.get("start") is not None:
        time_range = f"{format_timestamp(chunk.get('start'))}-{format_timestamp(chunk.get('end'))}"
    metadata = {
        "title": info.get("title", ""),
        "channel": info.get("channel", ""),
        "uploader": info.get("uploader", ""),
        "duration": info.get("duration", ""),
        "upload_date": info.get("upload_date", ""),
        "description": (info.get("description") or "")[:4000],
        "chapters": chapters,
        "webpage_url": info.get("webpage_url") or job.get("source_url") or info.get("_local_filename", ""),
        "platform": job["platform"],
    }
    writing_requirements = [
        mode["goal"],
        f"summary 输出 {mode['summary_range']}。",
        f"每个 section 的 bullets 输出 {mode['bullet_range']}。",
        "不要只写很短的摘要，要展开为适合学习的讲义。",
        "每个 section 尽量写出 goal、subsections、section_summary。",
        "subsections 中优先写清动机、核心思想、机制、例子、结论。",
        "可以使用 important、knowledge、warnings 来提炼高信号教学点。",
        "只有视频内容明确支持时才输出公式和代码。",
        "如果当前分段是在延续上文，请直接按内容组织，不要重复寒暄。",
        "字幕中的 [mm:ss] 是时间戳，只用于对齐章节，不要写进讲义正文。",
    ]
    if chapter_title:
        writing_requirements.insert(
            0,
            f"当前分段对应视频章节《{chapter_title}》"
            + (f"，时间范围 {time_range}" if time_range else "")
            + "。只整理这一段内容，输出 1 个 section，heading 使用该章节标题或与其非常接近的标题。",
        )
        if int(chunk.get("parts") or 1) > 1:
            writing_requirements.insert(
                1,
                f"这是该章节的第 {chunk.get('part')}/{chunk.get('parts')} 段，不要把其他章节或本段之外的内容写进来。",
            )
    else:
        writing_requirements.insert(2, f"当前分段至少输出 {mode['sections_min']} 个 sections。")
        if time_range:
            writing_requirements.insert(0, f"当前分段对应视频时间 {time_range}，只覆盖这段内容。")
    return json.dumps(
        {
            "task": "根据以下视频信息生成中文课程讲义，风格参考专业 LaTeX 教学讲义，尽量完整覆盖当前分段内容。",
            "chunk_index": chunk_index,
            "chunk_count": chunk_count,
            "current_segment": {
                "chapter_title": chapter_title,
                "time_range": time_range,
                "part": chunk.get("part") or 1,
                "parts": chunk.get("parts") or 1,
            },
            "output_mode": job.get("output_mode") or "full_notes",
            "metadata": metadata,
            "transcript_chunk": chunk.get("text") or "",
            "writing_requirements": writing_requirements,
        },
        ensure_ascii=False,
        indent=2,
    )


def _call_model(job: dict, secret_key: str, user_prompt: str, database_path: str) -> dict:
    api_base_url = (job.get("api_base_url") or "").strip().rstrip("/")
    model_name = (job.get("model_name") or "").strip()
    api_key = decrypt_secret(secret_key, job.get("api_key_encrypted") or "")
    if not api_base_url or not model_name or not api_key:
        raise RuntimeError("模型配置不完整")
    provider = _provider_name(api_base_url)

    endpoint = f"{api_base_url}/chat/completions"
    system_prompt = (job.get("system_prompt") or "").strip() or SKILL_SYSTEM_PROMPT
    payload = {
        "model": model_name,
        "temperature": 0.3,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    last_error = "模型请求失败"
    for attempt in range(1, MODEL_MAX_RETRIES + 1):
        wait_seconds = _check_and_record_rate_limit(database_path, job["user_id"], provider)
        if wait_seconds > 0:
            time.sleep(wait_seconds)
            continue

        response = requests.post(
            endpoint,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=120,
        )
        if response.ok:
            data = response.json()
            try:
                content = _extract_model_content(data)
                return json.loads(content)
            except RetryableModelPayloadError as exc:
                last_error = str(exc)
                if attempt < MODEL_MAX_RETRIES:
                    wait_seconds = exc.wait_seconds or min(30.0, 5.0 * attempt)
                    append_job_log(
                        database_path,
                        job["id"],
                        f"模型返回可重试上游错误，第 {attempt}/{MODEL_MAX_RETRIES} 次重试前等待 {wait_seconds:.0f} 秒",
                    )
                    time.sleep(wait_seconds)
                    continue
                raise RuntimeError(f"模型返回内容不可解析：{last_error}")
            except (json.JSONDecodeError, RuntimeError) as exc:
                last_error = str(exc)
                if attempt < MODEL_MAX_RETRIES:
                    wait_seconds = min(20.0, 2.5 * attempt)
                    append_job_log(
                        database_path,
                        job["id"],
                        f"模型返回异常内容，第 {attempt}/{MODEL_MAX_RETRIES} 次重试前等待 {wait_seconds:.1f} 秒",
                    )
                    time.sleep(wait_seconds)
                    continue
                raise RuntimeError(f"模型返回内容不可解析：{last_error}")

        last_error = _response_error_message(response)
        if response.status_code in MODEL_RETRYABLE_STATUS_CODES and attempt < MODEL_MAX_RETRIES:
            wait_seconds = _parse_retry_after_seconds(response, attempt)
            append_job_log(
                database_path,
                job["id"],
                f"模型请求收到 HTTP {response.status_code}，第 {attempt}/{MODEL_MAX_RETRIES} 次重试前等待 {wait_seconds:.0f} 秒",
            )
            time.sleep(wait_seconds)
            continue
        raise RuntimeError(f"模型请求失败（HTTP {response.status_code}）：{last_error}")

    raise RuntimeError(last_error)


def _normalize_notes(payload: dict, fallback_title: str) -> dict:
    def normalize_string_list(value, *, max_items: int | None = None) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, list):
            value = [value]
        result = [str(item).strip() for item in value if str(item).strip()]
        if max_items is not None:
            return result[:max_items]
        return result

    sections = payload.get("sections") if isinstance(payload, dict) else []
    normalized_sections = []
    if isinstance(sections, list):
        for item in sections:
            if not isinstance(item, dict):
                continue
            heading = str(item.get("heading") or "未命名章节").strip()
            goal = str(item.get("goal") or "").strip()
            cleaned = normalize_string_list(item.get("bullets"), max_items=18)
            raw_subsections = item.get("subsections") or []
            normalized_subsections = []
            if isinstance(raw_subsections, list):
                for subsection in raw_subsections:
                    if not isinstance(subsection, dict):
                        continue
                    formula_obj = subsection.get("formula") or {}
                    if not isinstance(formula_obj, dict):
                        formula_obj = {}
                    code_obj = subsection.get("code") or {}
                    if not isinstance(code_obj, dict):
                        code_obj = {}
                    normalized_subsection = {
                        "heading": str(subsection.get("heading") or "未命名小节").strip(),
                        "paragraphs": normalize_string_list(subsection.get("paragraphs"), max_items=6),
                        "bullets": normalize_string_list(subsection.get("bullets"), max_items=8),
                        "important": normalize_string_list(subsection.get("important"), max_items=4),
                        "knowledge": normalize_string_list(subsection.get("knowledge"), max_items=4),
                        "warnings": normalize_string_list(subsection.get("warnings"), max_items=4),
                        "formula": {
                            "title": str(formula_obj.get("title") or "").strip(),
                            "expression": str(formula_obj.get("expression") or "").strip(),
                            "symbol_notes": normalize_string_list(formula_obj.get("symbol_notes"), max_items=8),
                        },
                        "code": {
                            "language": str(code_obj.get("language") or "text").strip() or "text",
                            "caption": str(code_obj.get("caption") or "").strip(),
                            "content": str(code_obj.get("content") or "").rstrip(),
                        },
                    }
                    if (
                        normalized_subsection["heading"]
                        or normalized_subsection["paragraphs"]
                        or normalized_subsection["bullets"]
                        or normalized_subsection["important"]
                        or normalized_subsection["knowledge"]
                        or normalized_subsection["warnings"]
                        or normalized_subsection["formula"]["expression"]
                        or normalized_subsection["code"]["content"]
                    ):
                        normalized_subsections.append(normalized_subsection)
            section_summary = normalize_string_list(item.get("section_summary"), max_items=6)
            if cleaned or normalized_subsections or section_summary or goal:
                normalized_sections.append(
                    {
                        "heading": heading,
                        "goal": goal,
                        "bullets": cleaned,
                        "subsections": normalized_subsections,
                        "section_summary": section_summary,
                    }
                )

    summary = normalize_string_list(payload.get("summary") if isinstance(payload, dict) else [], max_items=24)
    conclusion = normalize_string_list(payload.get("conclusion") if isinstance(payload, dict) else [], max_items=20)

    return {
        "title": str((payload or {}).get("title") or fallback_title).strip(),
        "summary": summary,
        "sections": normalized_sections,
        "conclusion": conclusion,
    }


def _dedupe_keep_order(items: list[str], limit: int | None = None) -> list[str]:
    seen = set()
    result = []
    for item in items:
        key = re.sub(r"\s+", " ", item.strip())
        if not key or key in seen:
            continue
        seen.add(key)
        result.append(item.strip())
        if limit and len(result) >= limit:
            break
    return result


def _aligned_heading(chapter_title: str | None, model_heading: str, part: int, parts: int) -> str:
    chapter_title = (chapter_title or "").strip()
    model_heading = (model_heading or "").strip()
    if not chapter_title:
        return model_heading or "未命名章节"
    if parts > 1 and part > 1:
        return f"{chapter_title}（续{part - 1}）"
    return chapter_title


def _merge_chunk_notes(info: dict, chunk_notes: list[dict]) -> dict:
    mode_key = chunk_notes[0].get("_mode", "full_notes") if chunk_notes else "full_notes"
    mode = OUTPUT_MODE_SPECS.get(mode_key, OUTPUT_MODE_SPECS["full_notes"])
    all_summary = []
    all_sections = []
    all_conclusion = []
    for note in chunk_notes:
        all_summary.extend(note.get("summary", []))
        chapter_title = note.get("_chapter_title") or ""
        part = int(note.get("_part") or 1)
        parts = int(note.get("_parts") or 1)
        start = note.get("_start")
        end = note.get("_end")
        for offset, section in enumerate(note.get("sections", [])):
            heading = (section.get("heading") or "未命名章节").strip()
            if chapter_title:
                if offset == 0:
                    heading = _aligned_heading(chapter_title, heading, part, parts)
                elif heading and heading != chapter_title:
                    heading = f"{chapter_title}：{heading}"
                else:
                    heading = chapter_title
            all_sections.append(
                {
                    "heading": heading,
                    "goal": section.get("goal", ""),
                    "bullets": section.get("bullets", []),
                    "subsections": section.get("subsections", []),
                    "section_summary": section.get("section_summary", []),
                    "_start": start,
                    "_end": end,
                    "_chapter_title": chapter_title,
                }
            )
        all_conclusion.extend(note.get("conclusion", []))

    return {
        "title": chunk_notes[0].get("title") if chunk_notes else f"课程笔记：{info.get('title') or '未命名视频'}",
        "summary": _dedupe_keep_order(all_summary, limit=mode["merge_summary_limit"]),
        "sections": all_sections,
        "conclusion": _dedupe_keep_order(all_conclusion, limit=mode["merge_conclusion_limit"]),
    }


def _generate_detailed_notes(job: dict, info: dict, transcript: str, secret_key: str, database_path: str, job_id: int) -> dict:
    chunks = split_transcript_for_notes(transcript, info)
    if not chunks:
        raise RuntimeError("转写结果为空，无法生成讲义")

    chapter_titles = [item.get("chapter_title") for item in chunks if item.get("chapter_title")]
    if chapter_titles:
        preview = "、".join(dict.fromkeys(chapter_titles))
        if len(preview) > 120:
            preview = preview[:117] + "..."
        append_job_log(database_path, job_id, f"按视频章节切分为 {len(chunks)} 段：{preview}")
    else:
        append_job_log(database_path, job_id, f"讲义生成将分为 {len(chunks)} 个文本分段")
    notes_per_chunk = []
    for idx, chunk in enumerate(chunks, start=1):
        ensure_job_not_cancelled(database_path, job_id)
        label = chunk.get("chapter_title") or f"分段 {idx}"
        time_range = ""
        if chunk.get("start") is not None:
            time_range = f" {format_timestamp(chunk.get('start'))}-{format_timestamp(chunk.get('end'))}"
        append_job_log(database_path, job_id, f"开始生成第 {idx}/{len(chunks)} 段讲义：{label}{time_range}")
        user_prompt = _build_user_prompt(job, info, chunk, idx, len(chunks))
        chunk_note = _call_model(job, secret_key, user_prompt, database_path)
        normalized = _normalize_notes(
            chunk_note,
            fallback_title=f"课程笔记：{info.get('title') or '未命名视频'}",
        )
        normalized["_mode"] = job.get("output_mode") or "full_notes"
        normalized["_chapter_title"] = chunk.get("chapter_title") or ""
        normalized["_start"] = chunk.get("start")
        normalized["_end"] = chunk.get("end")
        normalized["_part"] = chunk.get("part") or 1
        normalized["_parts"] = chunk.get("parts") or 1
        if not normalized["sections"]:
            raise RuntimeError(f"第 {idx} 个分段未返回有效章节内容")
        notes_per_chunk.append(normalized)
        append_job_log(database_path, job_id, f"第 {idx}/{len(chunks)} 段讲义生成完成")

    return _merge_chunk_notes(info, notes_per_chunk)


def _fallback_outline(info: dict, transcript: str) -> dict:
    transcript_lines = [line.strip() for line in transcript.splitlines() if line.strip()]
    transcript_excerpt = transcript_lines[:12]
    description = (info.get("description") or "").strip()
    summary = [
        f"视频标题：{info.get('title') or '未识别'}",
        f"作者/频道：{info.get('channel') or info.get('uploader') or '未识别'}",
        f"时长：{info.get('duration') or '未知'} 秒",
    ]
    if description:
        summary.append(f"简介摘要：{description[:120]}")
    sections = [
        {
            "heading": "内容概览",
            "goal": "建立对本视频主题、来源和素材情况的整体认识。",
            "bullets": summary,
            "subsections": [
                {
                    "heading": "基础信息",
                    "paragraphs": ["当前未能完成高质量模型整理，因此先保留可确认的元数据与内容线索。"],
                    "bullets": summary,
                    "important": ["这是一份保守版讲义，覆盖范围受可用素材限制。"],
                    "knowledge": [],
                    "warnings": ["未成功进入完整教学重写流程，部分细节可能缺失。"],
                    "formula": {"title": "", "expression": "", "symbol_notes": []},
                    "code": {"language": "text", "caption": "", "content": ""},
                }
            ],
            "section_summary": ["当前讲义首先提供可确认的来源和视频基础信息。"],
        }
    ]
    if info.get("chapters"):
        sections.append(
            {
                "heading": "章节信息",
                "goal": "保留视频原始章节线索，帮助后续定位主题。",
                "bullets": [
                    f"{chapter.get('title') or '未命名章节'}"
                    for chapter in info["chapters"][:12]
                ],
                "subsections": [],
                "section_summary": ["以上内容来自视频原始章节数据。"],
            }
        )
    if transcript_excerpt:
        sections.append(
            {
                "heading": "字幕摘录",
                "goal": "保留一小段原始文本线索，帮助用户判断素材质量。",
                "bullets": transcript_excerpt,
                "subsections": [
                    {
                        "heading": "可用文本片段",
                        "paragraphs": ["以下内容直接来自当前可获取到的字幕/转写文本，尚未充分重写为完整教学讲义。"],
                        "bullets": transcript_excerpt,
                        "important": [],
                        "knowledge": [],
                        "warnings": [],
                        "formula": {"title": "", "expression": "", "symbol_notes": []},
                        "code": {"language": "text", "caption": "", "content": ""},
                    }
                ],
                "section_summary": ["可用文本素材存在，但尚未被完整整理为高质量讲义。"],
            }
        )
    else:
        sections.append(
            {
                "heading": "素材不足提示",
                "goal": "解释为什么当前无法生成高质量内容。",
                "bullets": [
                    "当前没有拿到可用字幕，已根据视频元信息生成保守版讲义。",
                    "如需更高质量结果，请在用户配置中填写模型 API，并确保源视频可抓取字幕或转写。",
                ],
                "subsections": [],
                "section_summary": ["当前素材不足，无法继续向下重建完整教学逻辑。"],
            }
        )
    return {
        "title": f"课程笔记：{info.get('title') or '未命名视频'}",
        "summary": summary,
        "sections": sections,
        "conclusion": [
            "当前讲义基于可获取到的视频元信息和字幕片段整理而成。",
            "如果需要更完整的内容，可补充模型配置或选择带可用字幕的视频重新生成。",
        ],
    }

