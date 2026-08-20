import json
import re

from .constants import TRANSCRIPT_CHUNK_MIN, TRANSCRIPT_CHUNK_TARGET


LABELED_CUE_RE = re.compile(
    r"^\[(\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?)\]\s*(.*)$"
)
VTT_ARROW_RE = re.compile(
    r"^(?:(\d{1,2}):)?(\d{1,2}):(\d{1,2}(?:\.\d+)?)\s*-->\s*(?:(\d{1,2}):)?(\d{1,2}):(\d{1,2}(?:\.\d+)?)"
)


def format_timestamp(seconds: float | int | None) -> str:
    if seconds is None:
        return ""
    total = max(0, int(float(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def parse_timestamp(value: str) -> float | None:
    text = (value or "").strip()
    if not text:
        return None
    parts = text.split(":")
    try:
        if len(parts) == 3:
            hours, minutes, seconds = parts
            return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
        if len(parts) == 2:
            minutes, seconds = parts
            return int(minutes) * 60 + float(seconds)
        return float(text)
    except ValueError:
        return None


def _strip_caption_markup(text: str) -> str:
    stripped = (text or "").replace("\xa0", " ").replace("&nbsp;", " ").replace("&amp;", "&")
    stripped = stripped.replace("\n", " ")
    if "<" in stripped and ">" in stripped:
        while "<" in stripped and ">" in stripped:
            start = stripped.find("<")
            end = stripped.find(">", start)
            if end == -1:
                break
            stripped = stripped[:start] + " " + stripped[end + 1 :]
    return re.sub(r"\s+", " ", stripped).strip()


def _cue(start: float | None, end: float | None, text: str) -> dict | None:
    cleaned = _strip_caption_markup(text)
    if not cleaned:
        return None
    return {"start": start, "end": end if end is not None else start, "text": cleaned}


def parse_json3_cues(raw: str) -> list[dict]:
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return []
    events = payload.get("events") if isinstance(payload, dict) else None
    if not isinstance(events, list):
        return []
    cues = []
    for event in events:
        if not isinstance(event, dict):
            continue
        start_ms = event.get("tStartMs")
        if start_ms is None:
            continue
        duration_ms = event.get("dDurationMs") or 0
        segs = event.get("segs") or []
        if not isinstance(segs, list):
            continue
        text = "".join(str(seg.get("utf8") or "") for seg in segs if isinstance(seg, dict))
        cue = _cue(float(start_ms) / 1000.0, (float(start_ms) + float(duration_ms)) / 1000.0, text)
        if cue:
            cues.append(cue)
    return cues


def parse_vtt_or_srt_cues(raw: str) -> list[dict]:
    cues = []
    lines = (raw or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        match = VTT_ARROW_RE.match(line)
        if not match:
            index += 1
            continue
        start = _vtt_parts_to_seconds(match.group(1), match.group(2), match.group(3))
        end = _vtt_parts_to_seconds(match.group(4), match.group(5), match.group(6))
        index += 1
        text_lines = []
        while index < len(lines) and lines[index].strip():
            candidate = lines[index].strip()
            if VTT_ARROW_RE.match(candidate) or candidate.isdigit():
                break
            text_lines.append(candidate)
            index += 1
        cue = _cue(start, end, " ".join(text_lines))
        if cue:
            cues.append(cue)
    return cues


def _vtt_parts_to_seconds(hours: str | None, minutes: str | None, seconds: str | None) -> float:
    return int(hours or 0) * 3600 + int(minutes or 0) * 60 + float(seconds or 0)


def parse_subtitle_cues(raw: str) -> list[dict]:
    text = (raw or "").strip()
    if not text:
        return []
    if text.startswith("{") or text.startswith("["):
        cues = parse_json3_cues(text)
        if cues:
            return cues
        return []
    return parse_vtt_or_srt_cues(text)


def parse_labeled_transcript(text: str) -> list[dict]:
    cues = []
    for line in (text or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        match = LABELED_CUE_RE.match(stripped)
        if not match:
            return []
        start = parse_timestamp(match.group(1))
        cue = _cue(start, start, match.group(2))
        if cue:
            cues.append(cue)
    return cues


def cues_to_plaintext(cues: list[dict]) -> str:
    return "\n".join(str(cue.get("text") or "").strip() for cue in cues if str(cue.get("text") or "").strip())


def cues_to_labeled_transcript(cues: list[dict]) -> str:
    lines = []
    for cue in cues:
        text = str(cue.get("text") or "").strip()
        if not text:
            continue
        start = cue.get("start")
        if start is None:
            lines.append(text)
        else:
            lines.append(f"[{format_timestamp(start)}] {text}")
    return "\n".join(lines)


def groq_payload_to_cues(payload: dict, offset: float = 0.0) -> list[dict]:
    cues = []
    segments = payload.get("segments") if isinstance(payload, dict) else None
    if isinstance(segments, list):
        for item in segments:
            if not isinstance(item, dict):
                continue
            start = float(item.get("start") or 0.0) + offset
            end = float(item.get("end") or item.get("start") or 0.0) + offset
            cue = _cue(start, end, str(item.get("text") or ""))
            if cue:
                cues.append(cue)
    if cues:
        return cues
    text = str((payload or {}).get("text") or "").strip()
    cue = _cue(offset if offset else None, offset if offset else None, text)
    return [cue] if cue else []


def normalize_video_chapters(info: dict | None) -> list[dict]:
    payload = info or {}
    raw_chapters = payload.get("chapters") or []
    duration = float(payload.get("duration") or 0)
    if not isinstance(raw_chapters, list):
        return []
    chapters = []
    for index, item in enumerate(raw_chapters):
        if not isinstance(item, dict):
            continue
        start = float(item.get("start_time") if item.get("start_time") is not None else item.get("start") or 0)
        end_raw = item.get("end_time") if item.get("end_time") is not None else item.get("end")
        if end_raw is None:
            if index + 1 < len(raw_chapters) and isinstance(raw_chapters[index + 1], dict):
                nxt = raw_chapters[index + 1]
                end_raw = nxt.get("start_time") if nxt.get("start_time") is not None else nxt.get("start")
            else:
                end_raw = duration or start
        title = str(item.get("title") or f"章节 {index + 1}").strip()
        end = float(end_raw or start)
        if end <= start and duration:
            end = duration
        chapters.append(
            {
                "title": title,
                "start": max(0.0, start),
                "end": max(start, end),
                "index": index,
            }
        )
    if chapters and duration and chapters[-1]["end"] < duration:
        chapters[-1]["end"] = duration
    return chapters


def split_transcript(transcript: str, target_size: int = TRANSCRIPT_CHUNK_TARGET) -> list[str]:
    text = re.sub(r"\s+", " ", (transcript or "").strip())
    if not text:
        return []
    if len(text) <= target_size:
        return [text]

    sentences = re.split(r"(?<=[。！？；.!?])", text)
    chunks = []
    current = ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if not current:
            current = sentence
            continue
        if len(current) + len(sentence) <= target_size:
            current += sentence
            continue
        if len(current) < TRANSCRIPT_CHUNK_MIN and len(sentence) < target_size:
            current += sentence
            continue
        chunks.append(current)
        current = sentence
    if current:
        chunks.append(current)

    normalized = []
    for chunk in chunks:
        if len(chunk) <= target_size:
            normalized.append(chunk)
            continue
        start = 0
        while start < len(chunk):
            normalized.append(chunk[start : start + target_size])
            start += target_size
    return normalized


def split_transcript_for_notes(
    transcript: str,
    info: dict | None = None,
    target_size: int = TRANSCRIPT_CHUNK_TARGET,
) -> list[dict]:
    info = info or {}
    labeled_cues = parse_labeled_transcript(transcript)
    chapters = normalize_video_chapters(info)
    if labeled_cues and chapters:
        return _split_timed_cues_by_chapters(labeled_cues, chapters, target_size)
    if labeled_cues:
        return _split_cues_by_size(labeled_cues, target_size)
    if chapters:
        return _split_plain_by_chapter_duration(transcript, chapters, info.get("duration"), target_size)
    return [
        _chunk_dict(text=item, start=None, end=None, chapter_title=None, chapter_index=None, part=1, parts=1)
        for item in split_transcript(transcript, target_size=target_size)
    ]


def _chunk_dict(*, text: str, start, end, chapter_title, chapter_index, part: int, parts: int) -> dict:
    return {
        "text": text,
        "start": start,
        "end": end,
        "chapter_title": chapter_title,
        "chapter_index": chapter_index,
        "part": part,
        "parts": parts,
    }


def _split_cues_by_size(
    cues: list[dict],
    target_size: int,
    chapter_title: str | None = None,
    chapter_index: int | None = None,
) -> list[dict]:
    if not cues:
        return []
    groups: list[list[dict]] = []
    current: list[dict] = []
    current_len = 0
    for cue in cues:
        extra = len(str(cue.get("text") or ""))
        if current and current_len + extra > target_size and current_len >= TRANSCRIPT_CHUNK_MIN:
            groups.append(current)
            current = [cue]
            current_len = extra
            continue
        current.append(cue)
        current_len += extra
    if current:
        groups.append(current)
    chunks = []
    for index, group in enumerate(groups, start=1):
        chunks.append(
            _chunk_dict(
                text=cues_to_labeled_transcript(group),
                start=group[0].get("start"),
                end=group[-1].get("end") if group[-1].get("end") is not None else group[-1].get("start"),
                chapter_title=chapter_title,
                chapter_index=chapter_index,
                part=index,
                parts=len(groups),
            )
        )
    return chunks


def _assign_cues_to_chapters(cues: list[dict], chapters: list[dict]) -> list[list[dict]]:
    buckets = [[] for _ in chapters]
    for cue in cues:
        start = cue.get("start")
        if start is None:
            continue
        placed = False
        for index, chapter in enumerate(chapters):
            end = chapter["end"]
            belongs = chapter["start"] <= start < end
            if index == len(chapters) - 1:
                belongs = start >= chapter["start"]
            if belongs:
                buckets[index].append(cue)
                placed = True
                break
        if not placed:
            nearest = min(
                range(len(chapters)),
                key=lambda idx: min(abs(start - chapters[idx]["start"]), abs(start - chapters[idx]["end"])),
            )
            buckets[nearest].append(cue)
    return buckets


def _split_timed_cues_by_chapters(cues: list[dict], chapters: list[dict], target_size: int) -> list[dict]:
    chunks = []
    for chapter, chapter_cues in zip(chapters, _assign_cues_to_chapters(cues, chapters)):
        if not chapter_cues:
            continue
        parts = _split_cues_by_size(
            chapter_cues,
            target_size,
            chapter_title=chapter["title"],
            chapter_index=chapter["index"],
        )
        if not parts:
            continue
        if len(parts) == 1:
            parts[0]["start"] = chapter["start"]
            parts[0]["end"] = chapter["end"]
        chunks.extend(parts)
    return chunks or _split_cues_by_size(cues, target_size)


def _snap_to_sentence(text: str, pos: int) -> int:
    if pos <= 0:
        return 0
    if pos >= len(text):
        return len(text)
    window_start = max(0, pos - 120)
    best = -1
    for mark in "。！？；.!?":
        found = text.rfind(mark, window_start, pos + 1)
        best = max(best, found)
    if best >= window_start:
        return best + 1
    return pos


def _split_plain_by_chapter_duration(
    transcript: str,
    chapters: list[dict],
    duration,
    target_size: int,
) -> list[dict]:
    text = re.sub(r"\s+", " ", (transcript or "").strip())
    if not text:
        return []
    total_duration = float(duration or chapters[-1]["end"] or 0)
    if total_duration <= 0:
        return [
            _chunk_dict(text=item, start=None, end=None, chapter_title=None, chapter_index=None, part=1, parts=1)
            for item in split_transcript(text, target_size=target_size)
        ]
    chunks = []
    cursor = 0
    for index, chapter in enumerate(chapters):
        if index == len(chapters) - 1:
            end_pos = len(text)
        else:
            frac = max(0.0, (chapter["end"] - chapter["start"]) / total_duration)
            raw_end = cursor + max(1, int(len(text) * frac))
            end_pos = _snap_to_sentence(text, min(len(text), raw_end))
            if end_pos <= cursor:
                end_pos = min(len(text), cursor + 1)
        piece = text[cursor:end_pos].strip()
        cursor = end_pos
        if not piece:
            continue
        parts = split_transcript(piece, target_size=target_size) or [piece]
        for part_index, part_text in enumerate(parts, start=1):
            chunks.append(
                _chunk_dict(
                    text=part_text,
                    start=chapter["start"],
                    end=chapter["end"],
                    chapter_title=chapter["title"],
                    chapter_index=chapter["index"],
                    part=part_index,
                    parts=len(parts),
                )
            )
    if cursor < len(text):
        leftover = text[cursor:].strip()
        if leftover:
            chunks.append(
                _chunk_dict(
                    text=leftover,
                    start=chapters[-1]["start"] if chapters else None,
                    end=chapters[-1]["end"] if chapters else None,
                    chapter_title=chapters[-1]["title"] if chapters else None,
                    chapter_index=chapters[-1]["index"] if chapters else None,
                    part=1,
                    parts=1,
                )
            )
    return chunks
