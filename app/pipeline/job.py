import json
import os
import shutil

from .files import _cleanup_intermediate_media, _copy_if_exists, _source_asset_dir
from .frames import _build_section_images, _copy_frames_dir, _ensure_frames_for_job, _extract_frame_images
from .media import (
    _build_local_video_info,
    _download_thumbnail,
    _download_video_for_frames,
    _extract_subtitle_text,
    _generate_cover_from_video,
    _run_groq_transcription,
    _run_yt_dlp,
)
from .notes import _generate_detailed_notes
from .render import _build_tex, _compile_xelatex, _render_html
from .source import _is_local_source, _job_display_title, _slugify_filename, _source_input
from .store import (
    JobCancelled,
    append_job_log,
    ensure_job_not_cancelled,
    fetch_cached_asset,
    fetch_job_with_settings,
    set_processing_stage,
    update_job,
    upsert_cached_asset,
)
from .urls import normalize_source_url

def process_job(app, job_id: int, reuse_job: dict | None = None) -> None:
    database_path = app.config["DATABASE"]
    secret_key = app.config["SECRET_KEY"]
    job = fetch_job_with_settings(database_path, job_id)
    if not job:
        return

    try:
        ensure_job_not_cancelled(database_path, job_id)
        update_job(
            database_path,
            job_id,
            status="running",
            error_message="",
            warning_message="",
            processing_stage="starting",
        )
        metadata_path = os.path.join(job["work_dir"], "metadata.json")
        transcript_path = os.path.join(job["work_dir"], "transcript.txt")
        source_input = _source_input(job)
        local_source = _is_local_source(job)
        normalized_source_url = job.get("normalized_source_url") or normalize_source_url(job["source_url"])
        cached_asset = fetch_cached_asset(database_path, normalized_source_url) if (normalized_source_url and not local_source) else None
        frames_dir = os.path.join(job["work_dir"], "frames")
        section_images = []

        if reuse_job or job.get("fetch_strategy") == "reuse":
            source = reuse_job or cached_asset
            if not source and job.get("metadata_json_path") and job.get("transcript_path"):
                source = job
            if not source:
                raise RuntimeError("复用失败：没有可用的缓存或历史任务")
            source_label = f"任务 #{source['id']}" if source.get("id") else "链接缓存"
            append_job_log(database_path, job_id, f"复用{source_label}的中间文件")
            if not _copy_if_exists(source.get("metadata_json_path") or "", metadata_path):
                raise RuntimeError("复用失败：历史元数据文件不存在")
            if not _copy_if_exists(source.get("transcript_path") or "", transcript_path):
                raise RuntimeError("复用失败：历史转写文件不存在")
            with open(metadata_path, "r", encoding="utf-8") as handle:
                info = json.load(handle)
            with open(transcript_path, "r", encoding="utf-8") as handle:
                transcript = handle.read().strip()
            if not transcript:
                raise RuntimeError("复用失败：历史转写内容为空")
            cover_src = source.get("cover_path") or os.path.join(source.get("work_dir", ""), "cover.jpg")
            if cover_src and os.path.exists(cover_src):
                _copy_if_exists(cover_src, os.path.join(job["work_dir"], os.path.basename(cover_src)))
            section_images = _copy_frames_dir(source.get("frames_dir") or os.path.join(source.get("work_dir", ""), "frames"), frames_dir)
            update_job(
                database_path,
                job_id,
                metadata_json_path=metadata_path,
                transcript_path=transcript_path,
                title=info.get("title") or source.get("title") or "",
            )
            append_job_log(database_path, job_id, "历史元数据和转写已复用")
            section_images = _ensure_frames_for_job(
                app,
                database_path,
                job_id,
                job,
                info,
                normalized_source_url,
                section_images,
            )
        elif cached_asset and job.get("fetch_strategy") == "auto":
            set_processing_stage(database_path, job_id, "reusing_cache")
            append_job_log(database_path, job_id, "检测到链接级缓存，直接复用 metadata/transcript")
            if not _copy_if_exists(cached_asset.get("metadata_json_path") or "", metadata_path):
                raise RuntimeError("缓存损坏：metadata 文件不存在")
            if not _copy_if_exists(cached_asset.get("transcript_path") or "", transcript_path):
                raise RuntimeError("缓存损坏：transcript 文件不存在")
            with open(metadata_path, "r", encoding="utf-8") as handle:
                info = json.load(handle)
            with open(transcript_path, "r", encoding="utf-8") as handle:
                transcript = handle.read().strip()
            if not transcript:
                raise RuntimeError("缓存损坏：转写内容为空")
            cover_src = cached_asset.get("cover_path") or ""
            if cover_src and os.path.exists(cover_src):
                _copy_if_exists(cover_src, os.path.join(job["work_dir"], os.path.basename(cover_src)))
            section_images = _copy_frames_dir(cached_asset.get("frames_dir") or "", frames_dir)
            update_job(database_path, job_id, metadata_json_path=metadata_path, transcript_path=transcript_path, title=info.get("title") or "")
            section_images = _ensure_frames_for_job(
                app,
                database_path,
                job_id,
                job,
                info,
                normalized_source_url,
                section_images,
            )
        else:
            set_processing_stage(database_path, job_id, "fetching_metadata")
            ensure_job_not_cancelled(database_path, job_id)
            append_job_log(database_path, job_id, "开始拉取视频元数据")
            if local_source:
                info = _build_local_video_info(job)
            else:
                info = _run_yt_dlp(source_input, job["work_dir"])
            with open(metadata_path, "w", encoding="utf-8") as handle:
                json.dump(info, handle, ensure_ascii=False, indent=2)
            update_job(
                database_path,
                job_id,
                metadata_json_path=metadata_path,
                title=(job.get("task_name") or info.get("title") or ""),
            )
            append_job_log(database_path, job_id, "视频元数据已保存")
            chapter_count = len(info.get("chapters") or []) if isinstance(info.get("chapters"), list) else 0
            if chapter_count:
                append_job_log(database_path, job_id, f"视频包含 {chapter_count} 个章节，讲义将按章节对齐")

            set_processing_stage(database_path, job_id, "fetching_transcript")
            ensure_job_not_cancelled(database_path, job_id)
            append_job_log(database_path, job_id, "尝试抓取字幕")
            transcript = ""
            subtitle_lang = ""
            video_path = ""
            if not local_source:
                transcript, subtitle_lang = _extract_subtitle_text(info)
                if transcript.strip() and subtitle_lang:
                    append_job_log(database_path, job_id, f"已使用字幕轨道：{subtitle_lang}")
            if not transcript.strip():
                append_job_log(database_path, job_id, "字幕不可用，开始下载视频并做 Groq Whisper 转写")
                video_path = _download_video_for_frames(
                    source_input,
                    job["work_dir"],
                    is_local_source=local_source,
                )
                if not local_source:
                    append_job_log(database_path, job_id, "已下载低分辨率视频，将同时用于转写和抽帧")
                transcript = _run_groq_transcription(video_path, job["work_dir"])
                append_job_log(database_path, job_id, "Groq Whisper 转写成功")

            with open(transcript_path, "w", encoding="utf-8") as handle:
                handle.write(transcript)
            update_job(database_path, job_id, transcript_path=transcript_path)
            asset_metadata_path = ""
            asset_transcript_path = ""
            asset_cover_path = ""
            asset_frames_dir = ""
            if normalized_source_url and not local_source:
                asset_dir = _source_asset_dir(app.config["ASSET_DIR"], normalized_source_url)
                os.makedirs(asset_dir, exist_ok=True)
                asset_metadata_path = os.path.join(asset_dir, "metadata.json")
                asset_transcript_path = os.path.join(asset_dir, "transcript.txt")
                shutil.copy2(metadata_path, asset_metadata_path)
                shutil.copy2(transcript_path, asset_transcript_path)
            cover_path = _download_thumbnail(info, job["work_dir"])
            if not cover_path and local_source:
                cover_path = _generate_cover_from_video(source_input, job["work_dir"])
            if cover_path and os.path.exists(cover_path) and normalized_source_url and not local_source:
                asset_cover_path = os.path.join(asset_dir, os.path.basename(cover_path))
                shutil.copy2(cover_path, asset_cover_path)
            set_processing_stage(database_path, job_id, "extracting_frames")
            append_job_log(database_path, job_id, "开始抽取关键帧配图")
            if not video_path:
                video_path = _download_video_for_frames(
                    source_input,
                    job["work_dir"],
                    is_local_source=local_source,
                )
            frame_paths = _extract_frame_images(video_path, job["work_dir"], info.get("duration"))
            removed = _cleanup_intermediate_media(
                job["work_dir"],
                preserve_paths={job.get("uploaded_video_path") or "", source_input},
            )
            if removed:
                append_job_log(database_path, job_id, f"已清理 {removed} 个抽帧中间文件")
            section_images = frame_paths
            if normalized_source_url and not local_source:
                asset_frames_dir = os.path.join(asset_dir, "frames")
                _copy_frames_dir(os.path.join(job["work_dir"], "frames"), asset_frames_dir)
                upsert_cached_asset(
                    database_path,
                    normalized_source_url,
                    job["platform"],
                    info.get("title") or "",
                    asset_metadata_path,
                    asset_transcript_path,
                    asset_cover_path,
                    asset_frames_dir,
                )

        set_processing_stage(database_path, job_id, "generating_notes")
        ensure_job_not_cancelled(database_path, job_id)
        append_job_log(database_path, job_id, "开始按分段生成完整讲义")
        notes = _generate_detailed_notes(job, info, transcript, secret_key, database_path, job_id)
        append_job_log(database_path, job_id, "完整讲义内容已生成")
        section_images = _build_section_images(section_images, notes.get("sections", []))

        set_processing_stage(database_path, job_id, "rendering_output")
        ensure_job_not_cancelled(database_path, job_id)
        output_basename = _slugify_filename(_job_display_title(job, info, notes), fallback=f"job-{job_id}")
        notes_html = _render_html(job, info, notes, section_images)
        notes_html_path = os.path.join(job["work_dir"], f"{output_basename}.html")
        notes_tex_path = os.path.join(job["work_dir"], f"{output_basename}.tex")
        with open(notes_html_path, "w", encoding="utf-8") as handle:
            handle.write(notes_html)

        cover_path = os.path.join(job["work_dir"], "cover.jpg")
        if not os.path.exists(cover_path):
            cover_path = _download_thumbnail(info, job["work_dir"])
        if not cover_path and local_source:
            cover_path = _generate_cover_from_video(source_input, job["work_dir"])
        tex_source = _build_tex(job, info, notes, cover_path, section_images)
        with open(notes_tex_path, "w", encoding="utf-8") as handle:
            handle.write(tex_source)

        notes_pdf_path = ""
        if shutil.which("xelatex"):
            try:
                set_processing_stage(database_path, job_id, "compiling_pdf")
                ensure_job_not_cancelled(database_path, job_id)
                append_job_log(database_path, job_id, "开始 XeLaTeX 编译")
                compiled_pdf_path = _compile_xelatex(notes_tex_path, job["work_dir"])
                notes_pdf_path = os.path.join(job["work_dir"], f"{output_basename}.pdf")
                if os.path.abspath(compiled_pdf_path) != os.path.abspath(notes_pdf_path):
                    shutil.move(compiled_pdf_path, notes_pdf_path)
                append_job_log(database_path, job_id, "XeLaTeX 编译成功")
            except Exception as pdf_exc:
                append_job_log(database_path, job_id, f"PDF 编译失败（HTML 已生成）：{pdf_exc}")
                notes_pdf_path = ""
        else:
            append_job_log(database_path, job_id, "XeLaTeX 未安装，跳过 PDF 生成，仅输出 HTML")

        update_job(
            database_path,
            job_id,
            status="completed",
            processing_stage="completed",
            title=_job_display_title(job, info, notes),
            notes_html_path=notes_html_path,
            notes_pdf_path=notes_pdf_path,
        )
        append_job_log(database_path, job_id, "任务完成")
    except JobCancelled as exc:
        update_job(
            database_path,
            job_id,
            status="cancelled",
            processing_stage="cancelled",
            error_message="",
            warning_message="",
        )
        append_job_log(database_path, job_id, f"任务已取消：{exc}")
    except Exception as exc:
        update_job(
            database_path,
            job_id,
            status="failed",
            processing_stage="failed",
            error_message=str(exc),
            warning_message="",
        )
        append_job_log(database_path, job_id, f"任务失败：{exc}")
    finally:
        _cleanup_intermediate_media(
            job.get("work_dir") or "",
            preserve_paths={job.get("uploaded_video_path") or "", _source_input(job)},
        )

