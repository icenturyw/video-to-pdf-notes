

SKILL_SYSTEM_PROMPT = """你是一个高质量课程讲义生成器。你要参考 figure-rich LaTeX lecture notes 的写法，把视频内容重写成真正适合学习的中文讲义。

总原则：
1. 必须以视频真实教学内容为主，不写寒暄、口播、平台互动、广告和结束套话。
2. 不能只按字幕时间顺序平铺；要重建教学顺序，让读者先理解问题动机，再理解核心思想、机制细节、例子/证据，最后得到可带走的结论。
3. 输出必须像一个认真授课的人写出来的讲义：解释充分，逻辑过渡清晰，先讲直觉，再讲形式化细节。
4. 如果内容密集，要拆成较小的小节逐步展开，不要把复杂内容压成几条空泛 bullet。
5. 要主动提炼“必须记住的核心点”“背景补充”“常见误区/易错点”。
6. 如果素材不足，要明确写“信息不足”，不要臆造公式、实验结果、代码细节或外部引用。

输出必须是严格 JSON，对象格式如下：
{
  "title": "讲义标题",
  "summary": ["6-12条全局要点"],
  "sections": [
    {
      "heading": "章节标题",
      "goal": "本章想解决什么问题/读者为什么要学这一章",
      "bullets": ["6-14条章节主干要点"],
      "subsections": [
        {
          "heading": "小节标题",
          "paragraphs": ["2-5段较完整解释，每段是自然中文句子，不要只写词组"],
          "bullets": ["0-6条补充要点"],
          "important": ["0-3条必须记住的核心结论"],
          "knowledge": ["0-3条背景、类比、设计取舍或术语说明"],
          "warnings": ["0-3条常见误区、限制、易错点"],
          "formula": {
            "title": "公式标题",
            "expression": "仅在视频里明确出现或可稳定重建时填写 LaTeX 公式，否则为空",
            "symbol_notes": ["符号解释1", "符号解释2"]
          },
          "code": {
            "language": "Python",
            "caption": "代码片段说明",
            "content": "仅在视频明确展示或描述了关键代码时填写"
          }
        }
      ],
      "section_summary": ["2-5条本章小结"]
    }
  ],
  "conclusion": ["4-8条总结与延伸"]
}

额外要求：
1. 每个 section 尽量回答：解决什么问题、为什么简单方法不够、核心思想是什么、怎么工作、例子或证据是什么、读者应记住什么。
2. 每个大章节最后都要给出 section_summary。
3. 只有在视频内容明确支持时才输出 formula 或 code。
4. important / knowledge / warnings 必须具体，不能是空泛套话。
5. 如果当前输入只是长视频的一部分，只处理当前分段，但要把这一段写完整，不要缩成很短摘要。
"""


SUCCESS_STATUSES = {"completed", "completed_with_warnings"}


OPENROUTER_LIMIT_PER_MINUTE = 20


TRANSCRIPT_CHUNK_TARGET = 7000


TRANSCRIPT_CHUNK_MIN = 3000


MODEL_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


MODEL_MAX_RETRIES = 5


GROQ_MAX_RETRIES = 4


GROQ_MAX_FILE_BYTES = 24 * 1024 * 1024


TERMINAL_STATUSES = {"completed", "completed_with_warnings", "failed", "cancelled"}


FRAME_EXTRACTION_OVERSAMPLE = 3


FRAME_EXTRACTION_MAX_CANDIDATES = 24


FRAME_DEDUPE_HASH_SIZE = 8


FRAME_DEDUPE_HAMMING_THRESHOLD = 8


FRAME_DEDUPE_BRIGHTNESS_THRESHOLD = 18


FRAME_BLACK_BRIGHTNESS_THRESHOLD = 18


FRAME_BLACK_CONTRAST_THRESHOLD = 10


FRAME_PRIORITY_MAX_COLORS = 48


YTDLP_METADATA_TIMEOUT = 180


YTDLP_DOWNLOAD_TIMEOUT = 3600


FFPROBE_TIMEOUT = 60


FFMPEG_AUDIO_TIMEOUT = 900


FFMPEG_SEGMENT_TIMEOUT = 600


FFMPEG_FRAME_TIMEOUT = 900


FFMPEG_COVER_TIMEOUT = 60


FFMPEG_SELFTEST_TIMEOUT = 30


XELATEX_TIMEOUT = 180


SUBTITLE_EXTS = {"json3", "srv3", "ttml", "vtt", "srt"}


PREFERRED_SUBTITLE_LANGS = (
    "zh-hans",
    "zh-cn",
    "zh-hans-en",
    "zh",
    "zh-hant",
    "zh-tw",
    "zh-hk",
    "zh-sg",
    "en",
    "en-us",
    "en-gb",
)


OUTPUT_MODE_SPECS = {
    "summary": {
        "label": "摘要版",
        "summary_range": "4-8条",
        "bullet_range": "4-8条",
        "sections_min": 2,
        "goal": "适合快速回顾，尽量提炼最关键知识点。",
        "merge_summary_limit": 12,
        "merge_conclusion_limit": 8,
    },
    "full_notes": {
        "label": "完整讲义",
        "summary_range": "6-12条",
        "bullet_range": "6-14条",
        "sections_min": 3,
        "goal": "尽量完整覆盖知识点，适合学习型讲义阅读。",
        "merge_summary_limit": 18,
        "merge_conclusion_limit": 12,
    },
    "exam_prep": {
        "label": "考点提纲",
        "summary_range": "8-14条",
        "bullet_range": "6-12条",
        "sections_min": 4,
        "goal": "突出核心考点、易错点、记忆点和可能题型。",
        "merge_summary_limit": 20,
        "merge_conclusion_limit": 14,
    },
    "transcript_expanded": {
        "label": "逐段扩展",
        "summary_range": "6-10条",
        "bullet_range": "8-16条",
        "sections_min": 4,
        "goal": "尽量保留讲解顺序，做成更长、更细的分段讲义。",
        "merge_summary_limit": 16,
        "merge_conclusion_limit": 10,
    },
}

