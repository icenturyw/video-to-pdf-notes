import re

def _slugify_filename(value: str, fallback: str = "notes") -> str:
    text = re.sub(r"\s+", " ", (value or "").strip())
    text = re.sub(r"[^\w\u4e00-\u9fff.-]+", "-", text, flags=re.UNICODE).strip("-._ ")
    return text[:96] or fallback


def _job_display_title(job: dict, info: dict | None = None, notes: dict | None = None) -> str:
    return (
        (job.get("task_name") or "").strip()
        or ((notes or {}).get("title") or "").strip()
        or ((info or {}).get("title") or "").strip()
        or (job.get("title") or "").strip()
        or (job.get("source_url") or "").strip()
        or f"job-{job.get('id')}"
    )


def _source_input(job: dict) -> str:
    if (job.get("source_kind") or "url") == "upload":
        return (job.get("uploaded_video_path") or "").strip()
    return (job.get("source_url") or "").strip()


def _is_local_source(job: dict) -> bool:
    return (job.get("source_kind") or "url") == "upload"

