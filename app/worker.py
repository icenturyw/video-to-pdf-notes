import logging
import threading
import time
from datetime import datetime

from .db import get_conn
from .pipeline import process_job


logger = logging.getLogger(__name__)
_worker_lock = threading.Lock()
_worker_started = False


def recover_incomplete_jobs(app) -> None:
    database_path = app.config["DATABASE"]
    timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    recovery_line = f"[{timestamp}] [系统] 服务重启后检测到未完成任务，已自动重新入队\n"
    with get_conn(database_path) as conn:
        stale_running = conn.execute(
            """
            SELECT id
            FROM jobs
            WHERE status = 'running'
            """
        ).fetchall()
        for job in stale_running:
            conn.execute(
                """
                UPDATE jobs
                SET status = 'queued',
                    processing_stage = 'recovered',
                    error_message = '',
                    updated_at = CURRENT_TIMESTAMP,
                    log_text = COALESCE(log_text, '') || ?
                WHERE id = ?
                """,
                (recovery_line, job["id"]),
            )
        if stale_running:
            logger.info("已将 %s 个未完成任务重新入队", len(stale_running))


def claim_next_job(database_path: str) -> int | None:
    with get_conn(database_path) as conn:
        job = conn.execute(
            """
            SELECT id
            FROM jobs
            WHERE status = 'queued'
            ORDER BY id ASC
            LIMIT 1
            """
        ).fetchone()
        if not job:
            return None
        cursor = conn.execute(
            """
            UPDATE jobs
            SET status = 'running',
                processing_stage = 'starting',
                updated_at = CURRENT_TIMESTAMP
            WHERE id = ? AND status = 'queued'
            """,
            (job["id"],),
        )
        if cursor.rowcount != 1:
            return None
        return job["id"]


def start_worker(app) -> None:
    global _worker_started
    with _worker_lock:
        if _worker_started:
            return
        thread = threading.Thread(target=_worker_loop, args=(app,), daemon=True, name="job-worker")
        thread.start()
        _worker_started = True
        logger.info("已在 Web 进程内启动后台任务线程")


def run_worker(app) -> None:
    recover_incomplete_jobs(app)
    logger.info("独立任务 worker 已启动")
    _worker_loop(app)


def _worker_loop(app) -> None:
    database_path = app.config["DATABASE"]
    while True:
        try:
            job_id = claim_next_job(database_path)
            if not job_id:
                time.sleep(1.0)
                continue
            process_job(app, job_id)
        except Exception:
            logger.exception("后台任务循环异常")
            time.sleep(2.0)
