import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.pipeline.files import _cleanup_intermediate_media, _source_asset_key
from app.pipeline.frames import _frame_target_count, _hamming_distance, _section_chunk_index
from app.pipeline.media import _subtitle_to_plaintext
from app.pipeline.notes import _dedupe_keep_order, _normalize_notes, _split_transcript
from app.pipeline.render import _latex_escape
from app.pipeline.source import _is_local_source, _job_display_title, _slugify_filename, _source_input
from app.pipeline.urls import normalize_source_url


class NormalizeSourceUrlTests(unittest.TestCase):
    def test_youtube_watch_keeps_id_and_list(self):
        url = "https://www.youtube.com/watch?v=abc123&list=PLxx&utm_source=share&si=1"
        self.assertEqual(normalize_source_url(url), "https://www.youtube.com/watch?v=abc123&list=PLxx")

    def test_youtu_be_and_shorts_normalize_to_watch(self):
        with patch("app.pipeline.urls._expand_short_url", side_effect=lambda raw: raw):
            self.assertEqual(
                normalize_source_url("https://youtu.be/abc123"),
                "https://www.youtube.com/watch?v=abc123",
            )
        self.assertEqual(
            normalize_source_url("https://www.youtube.com/shorts/abc123"),
            "https://www.youtube.com/watch?v=abc123",
        )

    def test_bilibili_bv_and_page(self):
        self.assertEqual(
            normalize_source_url("https://www.bilibili.com/video/BV1xx411c7mD?p=2&spm_id_from=333"),
            "https://www.bilibili.com/video/BV1xx411c7mD?p=2",
        )

    def test_empty_url(self):
        self.assertEqual(normalize_source_url("  "), "")


class TranscriptAndNotesTests(unittest.TestCase):
    def test_split_transcript_keeps_short_text(self):
        text = "这是一段很短的字幕。"
        self.assertEqual(_split_transcript(text), [text])

    def test_split_transcript_breaks_on_sentences(self):
        sentence = "这是一句完整的中文句子。"
        text = sentence * 400
        chunks = _split_transcript(text, target_size=700)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunk for chunk in chunks))
        self.assertLessEqual(max(len(chunk) for chunk in chunks), 700)

    def test_normalize_notes_drops_empty_sections(self):
        payload = {
            "title": "标题",
            "summary": ["要点一", " ", "要点一"],
            "sections": [
                {"heading": "空章节", "bullets": [], "subsections": []},
                {
                    "heading": "有效章节",
                    "goal": "学会这件事",
                    "bullets": ["A", "B"],
                    "subsections": [
                        {
                            "heading": "小节",
                            "paragraphs": ["解释"],
                            "formula": "not-a-dict",
                            "code": {"language": "Python", "content": "print(1)"},
                        }
                    ],
                    "section_summary": ["小结"],
                },
            ],
            "conclusion": ["结论"],
        }
        notes = _normalize_notes(payload, fallback_title="回退")
        self.assertEqual(notes["title"], "标题")
        self.assertEqual(notes["summary"], ["要点一", "要点一"])
        self.assertEqual(len(notes["sections"]), 1)
        self.assertEqual(notes["sections"][0]["heading"], "有效章节")
        self.assertEqual(notes["sections"][0]["subsections"][0]["code"]["content"], "print(1)")
        self.assertEqual(notes["sections"][0]["subsections"][0]["formula"]["expression"], "")

    def test_dedupe_keep_order(self):
        self.assertEqual(_dedupe_keep_order(["A", " A ", "B", "A"], limit=2), ["A", "B"])


class RenderAndMediaHelperTests(unittest.TestCase):
    def test_latex_escape(self):
        self.assertIn(r"\&", _latex_escape("A & B"))
        self.assertIn(r"\%", _latex_escape("100%"))
        self.assertIn(r"\textbackslash{}", _latex_escape("C:\\path"))

    def test_subtitle_to_plaintext_strips_vtt(self):
        raw = "\n".join(
            [
                "WEBVTT",
                "Kind: captions",
                "1",
                "00:00:00.000 --> 00:00:01.000",
                "<c>你好</c>世界",
                "",
                "2",
                "00:00:01.000 --> 00:00:02.000",
                "第二句",
            ]
        )
        text = _subtitle_to_plaintext(raw)
        self.assertIn("你好世界", text)
        self.assertIn("第二句", text)
        self.assertNotIn("WEBVTT", text)
        self.assertNotIn("-->", text)

    def test_slugify_and_source_helpers(self):
        self.assertEqual(_slugify_filename("软考 / 数据库"), "软考-数据库")
        self.assertTrue(_is_local_source({"source_kind": "upload"}))
        self.assertEqual(_source_input({"source_kind": "upload", "uploaded_video_path": "a.mp4"}), "a.mp4")
        self.assertEqual(_job_display_title({"task_name": "自定义", "title": "视频名"}), "自定义")

    def test_source_asset_key_is_stable(self):
        url = "https://www.youtube.com/watch?v=abc123"
        self.assertEqual(_source_asset_key(url), _source_asset_key(url))
        self.assertEqual(len(_source_asset_key(url)), 16)
        self.assertNotEqual(_source_asset_key(url), _source_asset_key(url + "x"))

    def test_cleanup_preserves_upload(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "frame-source.mp4").write_bytes(b"x")
            (Path(tmp) / "audio-transcribe.mp3").write_bytes(b"x")
            (Path(tmp) / "notes.html").write_text("keep", encoding="utf-8")
            upload = os.path.join(tmp, "orig.mp4")
            Path(upload).write_bytes(b"keep")
            removed = _cleanup_intermediate_media(tmp, preserve_paths={upload})
            self.assertEqual(removed, 2)
            self.assertTrue(os.path.exists(os.path.join(tmp, "notes.html")))
            self.assertTrue(os.path.exists(upload))

    def test_frame_helpers(self):
        self.assertEqual(_frame_target_count(None), 4)
        self.assertEqual(_frame_target_count(2000), 6)
        self.assertEqual(_frame_target_count(4000), 8)
        self.assertEqual(_hamming_distance(0b1010, 0b1000), 1)
        self.assertEqual(_section_chunk_index({"heading": "第3部分：算法"}, 5), 2)
        self.assertEqual(_section_chunk_index({"heading": "引言"}, 5), -1)


if __name__ == "__main__":
    unittest.main()
