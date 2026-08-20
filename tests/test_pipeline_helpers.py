import os
import tempfile
import unittest

from app.db import init_db
from app.pipeline import _iter_ranked_subtitle_tracks
from app.worker import claim_next_job


class SubtitlePreferenceTests(unittest.TestCase):
    def test_prefers_official_chinese_over_english_and_auto(self):
        info = {
            "subtitles": {
                "en": [{"ext": "vtt", "url": "http://en.vtt"}],
                "zh-Hans": [{"ext": "json3", "url": "http://zh.json3"}],
            },
            "automatic_captions": {
                "zh": [{"ext": "vtt", "url": "http://auto-zh.vtt"}],
            },
        }
        ranked = _iter_ranked_subtitle_tracks(info)
        self.assertTrue(ranked)
        self.assertEqual(ranked[0][1], "zh-Hans")
        self.assertEqual(ranked[0][2]["url"], "http://zh.json3")

    def test_skips_live_chat(self):
        info = {
            "subtitles": {
                "live_chat": [{"ext": "json", "url": "http://chat"}],
                "en": [{"ext": "vtt", "url": "http://en.vtt"}],
            }
        }
        ranked = _iter_ranked_subtitle_tracks(info)
        langs = [lang for _rank, lang, _item in ranked]
        self.assertEqual(langs, ["en"])


class ClaimJobTests(unittest.TestCase):
    def test_claim_is_atomic_for_queued_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            database_path = os.path.join(tmp, "app.db")
            init_db(database_path)
            from app.db import get_conn

            with get_conn(database_path) as conn:
                conn.execute(
                    "INSERT INTO users(username, password_hash) VALUES (?, ?)",
                    ("tester", "x"),
                )
                conn.execute(
                    """
                    INSERT INTO jobs(user_id, platform, source_url, work_dir, status)
                    VALUES (1, 'youtube', 'https://example.com/a', ?, 'queued')
                    """,
                    (os.path.join(tmp, "a"),),
                )
                conn.execute(
                    """
                    INSERT INTO jobs(user_id, platform, source_url, work_dir, status)
                    VALUES (1, 'youtube', 'https://example.com/b', ?, 'queued')
                    """,
                    (os.path.join(tmp, "b"),),
                )

            first = claim_next_job(database_path)
            second = claim_next_job(database_path)
            third = claim_next_job(database_path)
            self.assertEqual({first, second}, {1, 2})
            self.assertIsNone(third)


if __name__ == "__main__":
    unittest.main()
