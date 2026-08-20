import os
from datetime import datetime

from ..db import get_conn

def append_job_log(database_path: str, job_id: int, message: str) -> None:
    timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    line = f"[{timestamp}] {message}\n"
    with get_conn(database_path) as conn:
        conn.execute(
            """
            UPDATE jobs
            SET log_text = COALESCE(log_text, '') || ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (line, job_id),
        )


def update_job(database_path: str, job_id: int, **fields) -> None:
    if not fields:
        return
    keys = sorted(fields)
    assignments = ", ".join([f"{key} = ?" for key in keys] + ["updated_at = CURRENT_TIMESTAMP"])
    values = [fields[key] for key in keys]
    values.append(job_id)
    with get_conn(database_path) as conn:
        conn.execute(f"UPDATE jobs SET {assignments} WHERE id = ?", values)


def fetch_job_with_settings(database_path: str, job_id: int):
    with get_conn(database_path) as conn:
        return conn.execute(
            """
            SELECT
                j.*,
                s.api_base_url,
                s.model_name,
                s.api_key_encrypted,
                s.system_prompt
            FROM jobs j
            LEFT JOIN user_settings s ON s.user_id = j.user_id
            WHERE j.id = ?
            """,
            (job_id,),
        ).fetchone()


def fetch_cached_asset(database_path: str, normalized_source_url: str):
    with get_conn(database_path) as conn:
        return conn.execute(
            "SELECT * FROM source_assets WHERE normalized_source_url = ?",
            (normalized_source_url,),
        ).fetchone()


def upsert_cached_asset(database_path: str, normalized_source_url: str, platform: str, title: str, metadata_json_path: str, transcript_path: str, cover_path: str, frames_dir: str = "") -> None:
    transcript_chars = 0
    if transcript_path and os.path.exists(transcript_path):
        transcript_chars = os.path.getsize(transcript_path)
    with get_conn(database_path) as conn:
        existing = conn.execute(
            "SELECT id FROM source_assets WHERE normalized_source_url = ?",
            (normalized_source_url,),
        ).fetchone()
        if existing:
            conn.execute(
                """
                UPDATE source_assets
                SET platform = ?, title = ?, metadata_json_path = ?, transcript_path = ?, cover_path = ?, frames_dir = ?, transcript_chars = ?, updated_at = CURRENT_TIMESTAMP
                WHERE normalized_source_url = ?
                """,
                (platform, title, metadata_json_path, transcript_path, cover_path, frames_dir, transcript_chars, normalized_source_url),
            )
        else:
            conn.execute(
                """
                INSERT INTO source_assets(normalized_source_url, platform, title, metadata_json_path, transcript_path, cover_path, frames_dir, transcript_chars)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (normalized_source_url, platform, title, metadata_json_path, transcript_path, cover_path, frames_dir, transcript_chars),
            )


class JobCancelled(Exception):
    pass


def ensure_job_not_cancelled(database_path: str, job_id: int) -> None:
    with get_conn(database_path) as conn:
        row = conn.execute("SELECT cancel_requested, status FROM jobs WHERE id = ?", (job_id,)).fetchone()
    if not row:
        raise JobCancelled("任务不存在")
    if row["status"] == "cancelled" or int(row.get("cancel_requested") or 0) == 1:
        raise JobCancelled("任务已取消")


def set_processing_stage(database_path: str, job_id: int, stage: str) -> None:
    update_job(database_path, job_id, processing_stage=stage)

