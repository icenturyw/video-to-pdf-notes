# Windows 安装指南

## 前置依赖

### 1. Python 3.11+
确保已安装 Python 3.11 或更高版本。

### 2. FFmpeg
下载并安装 FFmpeg:
- 访问 https://www.gyan.dev/ffmpeg/builds/
- 下载 `ffmpeg-release-essentials.zip`
- 解压到 `C:\ffmpeg`
- 将 `C:\ffmpeg\bin` 添加到系统 PATH 环境变量

### 3. XeLaTeX（用于 PDF）
PDF 由 XeLaTeX 编译生成，不是 WeasyPrint。未安装 XeLaTeX 时，任务仍会输出 HTML 讲义。

推荐安装 [MiKTeX](https://miktex.org/download)，并确保：

- `xelatex` 已加入 PATH
- 已安装中文字体包（MiKTeX 首次编译时可能会自动下载 `ctex` / Fandol）

安装后在新的终端里检查：

```powershell
xelatex --version
ffmpeg -version
```

## 安装步骤

### 1. 克隆或下载项目
```powershell
cd D:\Code\tools
git clone https://github.com/icenturyw/video-to-pdf-notes.git
cd video-to-pdf-notes
```

### 2. 创建虚拟环境
```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. 安装依赖
```powershell
pip install -r requirements.txt
```

`numpy`、`Pillow`、`yt-dlp` 已包含在 `requirements.txt` 中。Windows 会跳过 `gunicorn`（生产部署脚本面向 Linux）。

### 4. 配置环境变量
创建 `.env` 文件或设置环境变量:
```powershell
$env:APP_SECRET_KEY = "your-secret-key"
$env:GROQ_API_KEY = "your-groq-api-key"
$env:APP_PORT = "8000"
$env:APP_DEBUG = "false"
```

### 5. 启动服务
```powershell
python run.py
```

或使用 `start.bat`。Windows 开发启动会在同一进程内跑后台任务队列；Linux 生产环境请同时启用 Web 和 Worker 两个服务。

## 功能说明

### 核心功能
- **视频下载**: 使用 yt-dlp 下载 YouTube/Bilibili 视频
- **音频转写**: 使用 Groq Whisper API 转写音频
- **笔记生成**: 使用 OpenAI 兼容 API 生成中文讲义
- **HTML 预览**: 在浏览器中查看生成的笔记
- **PDF 生成**: 需要本机可用的 `xelatex`

### PDF 生成
如果未安装 XeLaTeX，任务会标记完成并只提供 HTML。日志中会出现「XeLaTeX 未安装，跳过 PDF 生成」。

## 故障排除

### XeLaTeX 找不到或中文编译失败
- 确认 `xelatex --version` 能运行
- 用 MiKTeX Console 安装 `ctex`、`fandol`、`tcolorbox`、`listings` 等相关包
- 重新打开终端后再启动服务

### FFmpeg 错误
确保 FFmpeg 已安装并添加到 PATH 环境变量。

### 网络问题
如果下载视频失败，检查网络连接和代理设置。
