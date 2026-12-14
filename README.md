# video-to-pdf-notes

[![CI](https://github.com/icenturyw/video-to-pdf-notes/actions/workflows/ci.yml/badge.svg)](https://github.com/icenturyw/video-to-pdf-notes/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.x-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

把 YouTube / Bilibili 链接或本地视频，转成可在浏览器里看的中文 HTML / PDF 讲义。面向个人自用：本地或一台机器上登录、丢链接、后台出稿。

主要能力：

- 浏览器访问的 Web 界面，支持注册 / 登录
- 每个用户独立保存 OpenAI 兼容模型配置
- 粘贴 YouTube / Bilibili 链接，或上传本地视频
- 后台队列处理：元数据、字幕/转写、讲义、HTML / PDF
- 任务完成后直接在浏览器内预览
- PDF 库、任务重命名、删除、取消、复用重生成和完整重跑

## 界面截图

![video-to-pdf-notes 任务面板](assets/readme/dashboard.png)

截图来自 `main` 分支的 Flask 任务面板。粘贴视频链接或上传本地文件，选好输出模式后点击「开始转换」。首次使用前，请在「用户配置」中填写 API Base URL、模型名和 API Key。

## 处理流程

```mermaid
flowchart TD
    A["YouTube / Bilibili URL 或本地视频"] --> B["创建任务"]
    B --> C["读取视频元数据"]
    C --> D{"有可用字幕吗？"}
    D -->|是| E["提取字幕文本"]
    D -->|否| F["Groq Whisper 转写"]
    E --> G["整理带时间戳的文本"]
    F --> G
    G --> H["按章节或时间切分"]
    H --> I["调用 OpenAI-compatible 接口生成讲义"]
    C --> J["抽取视频关键帧"]
    J --> K["去重 / 过滤黑屏 / 记录时间"]
    I --> L["为讲义各节匹配插图"]
    K --> L
    L --> M["生成 HTML"]
    M --> N{"是否安装 XeLaTeX？"}
    N -->|是| O["编译 PDF"]
    N -->|否| P["仅保留 HTML"]
    O --> Q["在浏览器中预览"]
    P --> Q
```

图中展示的是首次转换时的数据流。`app/pipeline/` 下的 `urls`、`media`、`transcript`、`notes`、`frames` 和 `render` 模块由 `job` 统一调度。复用已有任务时，可跳过元数据和字幕的提取。

## 当前实现

- `yt-dlp` 抓取视频元数据；字幕优先中文官方轨道，没有字幕再走 Groq Whisper
- 字幕和转写保留时间戳；有视频章节时按章节切分讲义，标题跟随章节名
- 同一路低分辨率视频同时用于转写和抽帧，用完删除中间音视频
- 关键帧去重、黑屏过滤，并按章节时间范围插图
- 调用用户配置的 OpenAI 兼容接口生成结构化中文讲义
- HTML 始终生成；PDF 由本机 `xelatex` 编译，未安装则只出 HTML
- SQLite（WAL）保存用户、任务和链接级缓存；缓存目录用稳定 sha256，重启不会换路径
- 转换流水线在 `app/pipeline/`：`urls`、`media`、`transcript`、`notes`、`frames`、`render`、`job`

## 系统依赖

Python 包见 `requirements.txt`（含 `numpy`、`Pillow`、`yt-dlp`；Linux 生产另含 `gunicorn`）。还需要：

- `ffmpeg` / `ffprobe`：音频预处理、切片、关键帧
- `yt-dlp`：元数据、字幕、低分辨率视频（也可 pip 安装）
- `xelatex`：编译 PDF。没有也能用 HTML

Linux 可用 TeX Live（`texlive-xetex` + Fandol 等中文字体）。Windows 可用 MiKTeX，见 `INSTALL_WINDOWS.md`。

## 运行方式

### 本地开发

```bash
python3 -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python3 run.py               # Windows 也可用 start.bat
```

默认：

```text
http://127.0.0.1:8000
```

`python run.py` / `start.bat` 会在同一进程里跑后台任务线程，适合自己用。

常用环境变量：

```bash
export APP_SECRET_KEY='replace-this-in-production'
export APP_HOST='127.0.0.1'
export APP_PORT='8000'
export APP_DEBUG='false'
export GROQ_API_KEY='your-groq-api-key'
```

### 拆开 Web 和 Worker（可选）

长时间跑、或希望 Web 多进程时，可以拆成两个进程：

```bash
export APP_START_WORKER=false
./start.sh          # Gunicorn Web
./start-worker.sh   # 后台任务
```

对应 systemd 单元：`wdkns-skills-web.service`、`wdkns-skills-worker.service`。只启动 Web 时任务会停在队列里。默认端口 `8765`。

生产环境可通过 `/etc/default/video-to-pdf-notes` 注入密钥和代理。

## 配置说明

登录后打开「用户配置」：

- `API Base URL`，例如 `https://api.openai.com/v1`
- `模型名`
- `API Key`（用应用密钥派生的 Fernet key 加密后写入 SQLite）
- 自定义 `System Prompt`（留空则用内置讲义提示词）

转写使用服务端环境变量 `GROQ_API_KEY`，可在配置页做自检。

## 数据目录

运行时数据在 `data/`（不要提交到 Git）：

- 数据库：`data/app.db`（以及 WAL 文件）
- 任务产物：`data/jobs/<user_id>/<job_id>/`
- 链接缓存：`data/assets/<hash>/`

任务目录通常包含：

- `metadata.json`
- `transcript.txt`（带 `[mm:ss]` 时间戳时，讲义会按章节/时间对齐）
- `cover.jpg`
- `frames/`（含 `meta.json` 时间轴）
- `notes.html` / `notes.pdf` 以及编译用的 `.tex`

`audio.*`、`audio-transcribe*.mp3`、`frame-source.*` 会在用完后删除。上传原视频留在 `uploads/`。

## 测试

```bash
python -m unittest discover -s tests
```

覆盖 URL 归一化、字幕排序与时间戳解析、章节切分、讲义合并、缓存哈希、中间文件清理、任务领取等。

## 可选后续

个人自用已经够用。如果还要改，更值得动体验和稿件质量，而不是多租户基建：

- OCR / VLM 进一步提升选图
- 任务列表筛选与分页
- 取消任务时真正停掉 `ffmpeg` / `yt-dlp`

## License

MIT License，见 [`LICENSE`](LICENSE)。
