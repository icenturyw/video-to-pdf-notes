import unittest

from app.pipeline.frames import _section_time_pool
from app.pipeline.notes import _aligned_heading, _merge_chunk_notes
from app.pipeline.transcript import (
    cues_to_labeled_transcript,
    format_timestamp,
    groq_payload_to_cues,
    parse_json3_cues,
    parse_labeled_transcript,
    parse_subtitle_cues,
    split_transcript_for_notes,
)


class SubtitleCueParseTests(unittest.TestCase):
    def test_parse_json3_keeps_timestamps(self):
        raw = """{"events":[
            {"tStartMs":1000,"dDurationMs":2000,"segs":[{"utf8":"你好"}]},
            {"tStartMs":4000,"dDurationMs":1500,"segs":[{"utf8":"世界"}]}
        ]}"""
        cues = parse_json3_cues(raw)
        self.assertEqual([item["text"] for item in cues], ["你好", "世界"])
        self.assertEqual(cues[0]["start"], 1.0)
        self.assertEqual(cues[0]["end"], 3.0)
        labeled = cues_to_labeled_transcript(cues)
        self.assertIn("[00:01] 你好", labeled)
        self.assertIn("[00:04] 世界", labeled)

    def test_parse_vtt_cues(self):
        raw = "\n".join(
            [
                "WEBVTT",
                "",
                "00:00:01.000 --> 00:00:04.000",
                "<c>第一句</c>",
                "",
                "00:01:10.000 --> 00:01:12.000",
                "第二句",
            ]
        )
        cues = parse_subtitle_cues(raw)
        self.assertEqual(len(cues), 2)
        self.assertEqual(cues[0]["text"], "第一句")
        self.assertEqual(cues[1]["start"], 70.0)

    def test_skips_unparsed_json_garbage(self):
        self.assertEqual(parse_subtitle_cues('{"foo":1}'), [])

    def test_labeled_roundtrip(self):
        cues = parse_labeled_transcript("[00:01:02] 开场\n[00:08:00] 正题")
        self.assertEqual(cues[0]["start"], 62.0)
        self.assertEqual(cues[1]["text"], "正题")


class ChapterSplitTests(unittest.TestCase):
    def test_timed_cues_follow_video_chapters(self):
        transcript = "\n".join(
            [
                "[00:00] 欢迎来到课程",
                "[00:20] 先看范式定义",
                "[00:40] 再看分解例子",
                "[01:10] 最后总结作业",
            ]
        )
        info = {
            "duration": 90,
            "chapters": [
                {"title": "开场", "start_time": 0, "end_time": 15},
                {"title": "范式", "start_time": 15, "end_time": 60},
                {"title": "作业", "start_time": 60, "end_time": 90},
            ],
        }
        chunks = split_transcript_for_notes(transcript, info)
        titles = [item["chapter_title"] for item in chunks]
        self.assertEqual(titles, ["开场", "范式", "作业"])
        self.assertIn("欢迎来到课程", chunks[0]["text"])
        self.assertIn("范式定义", chunks[1]["text"])
        self.assertIn("总结作业", chunks[2]["text"])

    def test_plain_text_is_split_by_chapter_duration(self):
        transcript = "甲甲甲甲。乙乙乙乙乙乙。丙丙。"
        info = {
            "duration": 90,
            "chapters": [
                {"title": "甲", "start_time": 0, "end_time": 30},
                {"title": "乙", "start_time": 30, "end_time": 60},
                {"title": "丙", "start_time": 60, "end_time": 90},
            ],
        }
        chunks = split_transcript_for_notes(transcript, info)
        self.assertGreaterEqual(len(chunks), 1)
        self.assertTrue(any(item["chapter_title"] == "甲" for item in chunks))

    def test_groq_segments_apply_offset(self):
        payload = {
            "text": "后半段",
            "segments": [{"start": 1.0, "end": 2.5, "text": "后半段"}],
        }
        cues = groq_payload_to_cues(payload, offset=300)
        self.assertEqual(cues[0]["start"], 301.0)
        self.assertEqual(cues[0]["end"], 302.5)


class NotesMergeAndFrameTests(unittest.TestCase):
    def test_merge_uses_chapter_titles_instead_of_part_prefix(self):
        merged = _merge_chunk_notes(
            {"title": "课"},
            [
                {
                    "title": "课",
                    "summary": ["a"],
                    "conclusion": ["c"],
                    "_mode": "full_notes",
                    "_chapter_title": "范式",
                    "_start": 15,
                    "_end": 60,
                    "_part": 1,
                    "_parts": 1,
                    "sections": [{"heading": "模型乱起的标题", "goal": "", "bullets": ["x"], "subsections": [], "section_summary": []}],
                },
                {
                    "title": "课",
                    "summary": [],
                    "conclusion": [],
                    "_mode": "full_notes",
                    "_chapter_title": "作业",
                    "_start": 60,
                    "_end": 90,
                    "_part": 1,
                    "_parts": 1,
                    "sections": [{"heading": "作业说明", "goal": "", "bullets": ["y"], "subsections": [], "section_summary": []}],
                },
            ],
        )
        headings = [item["heading"] for item in merged["sections"]]
        self.assertEqual(headings, ["范式", "作业"])
        self.assertFalse(any("第" in heading and "部分" in heading for heading in headings))
        self.assertEqual(merged["sections"][0]["_start"], 15)

    def test_aligned_heading_marks_continuation(self):
        self.assertEqual(_aligned_heading("范式", "随便", 2, 3), "范式（续1）")
        self.assertEqual(_aligned_heading("", "模型标题", 1, 1), "模型标题")

    def test_section_time_pool_picks_frames_in_range(self):
        frame_meta = [
            {"path": "a.jpg", "time": 10},
            {"path": "b.jpg", "time": 40},
            {"path": "c.jpg", "time": 80},
        ]
        pool = _section_time_pool(frame_meta, {"_start": 15, "_end": 60})
        self.assertEqual([item["path"] for item in pool], ["b.jpg"])

    def test_format_timestamp(self):
        self.assertEqual(format_timestamp(62), "01:02")
        self.assertEqual(format_timestamp(3723), "01:02:03")


if __name__ == "__main__":
    unittest.main()
