import html
import os
import shutil
from datetime import datetime

from .cmd import _run_command
from .constants import XELATEX_TIMEOUT

def _latex_escape(value: str) -> str:
    text = str(value or "")
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in text)


def _build_tex(job: dict, info: dict, notes: dict, cover_path: str, section_images: list[str] | None = None) -> str:
    def bullet_list(items):
        if not items:
            return "\\begin{itemize}\n\\item 信息不足\n\\end{itemize}"
        bullets = "\n".join(f"\\item {_latex_escape(item)}" for item in items)
        return f"\\begin{{itemize}}\n{bullets}\n\\end{{itemize}}"

    def render_box(env_name: str, title: str, items: list[str]) -> list[str]:
        if not items:
            return []
        lines = [f"\\begin{{{env_name}}}{{{_latex_escape(title)}}}"]
        lines.append(bullet_list(items))
        lines.append(f"\\end{{{env_name}}}")
        return lines

    def render_subsection(subsection: dict) -> list[str]:
        lines = [f"\\subsection{{{_latex_escape(subsection.get('heading', '未命名小节'))}}}"]
        for paragraph in subsection.get("paragraphs", []):
            lines.append(_latex_escape(paragraph))
            lines.append("")
        if subsection.get("bullets"):
            lines.append(bullet_list(subsection["bullets"]))
        lines.extend(render_box("importantbox", "必须掌握", subsection.get("important", [])))
        lines.extend(render_box("knowledgebox", "背景与补充", subsection.get("knowledge", [])))
        lines.extend(render_box("warningbox", "常见误区", subsection.get("warnings", [])))
        formula = subsection.get("formula") or {}
        if formula.get("expression"):
            lines.append(f"\\paragraph{{{_latex_escape(formula.get('title') or '公式说明')}}}")
            lines.append("先给出公式，再说明各个符号的含义。")
            lines.append(f"\\[{formula['expression']}\\]")
            if formula.get("symbol_notes"):
                lines.append(bullet_list(formula["symbol_notes"]))
        code = subsection.get("code") or {}
        if code.get("content"):
            caption = _latex_escape(code.get("caption") or "代码片段")
            language = _latex_escape(code.get("language") or "text")
            lines.append(f"\\lstset{{language={language}}}")
            lines.append("\\begin{lstlisting}[caption={" + caption + "}]")
            lines.append(code["content"])
            lines.append("\\end{lstlisting}")
        return lines

    sections = []
    sections.append("\\section{摘要}")
    sections.append(bullet_list(notes.get("summary", [])))
    section_images = section_images or []
    for idx, section in enumerate(notes.get("sections", [])):
        heading = _latex_escape(section.get("heading", "未命名章节"))
        sections.append(f"\\section{{{heading}}}")
        if section.get("goal"):
            sections.append(f"\\begin{{knowledgebox}}{{本章目标}}{_latex_escape(section['goal'])}\\end{{knowledgebox}}")
        sections.append(bullet_list(section.get("bullets", [])))
        if idx < len(section_images):
            sections.append("\\begin{figure}[h]")
            sections.append("\\centering")
            sections.append(
                f"\\includegraphics[width=0.82\\textwidth,height=0.34\\textheight,keepaspectratio]{{{_latex_escape(section_images[idx])}}}"
            )
            sections.append(f"\\caption{{{_latex_escape(section.get('heading', '章节配图'))}}}")
            sections.append("\\end{figure}")
        for subsection in section.get("subsections", []):
            sections.extend(render_subsection(subsection))
        sections.append("\\subsection{本章小结}")
        sections.append(bullet_list(section.get("section_summary", [])))
    sections.append("\\section{总结与延伸}")
    sections.append(bullet_list(notes.get("conclusion", [])))

    cover_block = ""
    if cover_path:
        cover_block = f"\\includegraphics[width=0.82\\textwidth,height=0.45\\textheight,keepaspectratio]{{{_latex_escape(cover_path)}}}\\par"

    duration_text = str(info.get("duration") or "未知")
    source_label = job.get("source_url") or info.get("_local_filename") or "本地上传视频"
    source_display = _latex_escape(source_label)
    source_tex = source_display
    if job.get("source_url"):
        source_tex = f"\\href{{{_latex_escape(job['source_url'])}}}{{\\nolinkurl{{{_latex_escape(job['source_url'])}}}}}"
    return f"""\\documentclass[a4paper]{{article}}
\\usepackage[fontset=fandol]{{ctex}}
\\usepackage{{amsmath, amssymb, graphicx, hyperref, geometry, enumitem, listings, xcolor}}
\\usepackage[most]{{tcolorbox}}
\\geometry{{margin=2.3cm}}
\\setlist[itemize]{{leftmargin=2em}}
\\newtcolorbox{{knowledgebox}}[1]{{enhanced,colback=blue!5!white,colframe=blue!70!black,colbacktitle=blue!70!black,coltitle=white,fonttitle=\\bfseries,title=#1,attach boxed title to top left={{yshift=-2mm,xshift=2mm}},boxrule=1pt,sharp corners}}
\\newtcolorbox{{importantbox}}[1]{{enhanced,colback=yellow!10!white,colframe=yellow!80!black,colbacktitle=yellow!80!black,coltitle=black,fonttitle=\\bfseries,title=#1,sharp corners}}
\\newtcolorbox{{warningbox}}[1]{{enhanced,colback=red!5!white,colframe=red!75!black,colbacktitle=red!75!black,coltitle=white,fonttitle=\\bfseries,title=#1,sharp corners}}
\\lstset{{basicstyle=\\ttfamily\\small,keywordstyle=\\color{{blue}},stringstyle=\\color{{red!60!black}},commentstyle=\\color{{green!60!black}},breaklines=true,frame=single,numbers=left,numberstyle=\\tiny\\color{{gray}},captionpos=b}}
\\begin{{document}}
\\begin{{titlepage}}
\\centering
{{\\Large 课程笔记\\par}}
\\vspace{{1.2cm}}
{{\\huge\\bfseries {_latex_escape(notes.get("title") or info.get("title") or "课程笔记")}\\par}}
\\vspace{{0.8cm}}
{{\\large 五道口纳什 \\& 服务端生成器\\par}}
{{\\large 生成时间：{_latex_escape(datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"))}\\par}}
\\vspace{{1.0cm}}
{cover_block}
\\vfill
\\begin{{tcolorbox}}[width=0.9\\textwidth, colback=black!2!white, colframe=black!60, sharp corners]
\\textbf{{视频作者/频道}}：{_latex_escape(info.get("channel") or info.get("uploader") or "未知")}\\par
\\textbf{{发布日期}}：{_latex_escape(info.get("upload_date") or "未知")}\\par
\\textbf{{视频时长}}：{_latex_escape(duration_text)}\\par
\\textbf{{视频来源}}：{source_tex}\\par
\\end{{tcolorbox}}
\\end{{titlepage}}
\\tableofcontents
\\newpage
{os.linesep.join(sections)}
\\end{{document}}
"""


def _compile_xelatex(tex_path: str, work_dir: str) -> str:
    if not shutil.which("xelatex"):
        raise RuntimeError("xelatex 未安装")
    for _ in range(2):
        _run_command(
            [
                "xelatex",
                "-interaction=nonstopmode",
                "-halt-on-error",
                os.path.basename(tex_path),
            ],
            cwd=work_dir,
            timeout=XELATEX_TIMEOUT,
            error_message="XeLaTeX 编译失败",
        )
    pdf_path = os.path.splitext(tex_path)[0] + ".pdf"
    if not os.path.exists(pdf_path):
        raise RuntimeError("XeLaTeX 未产出 PDF")
    return pdf_path


def _render_html(job: dict, info: dict, notes: dict, section_images: list[str] | None = None) -> str:
    def asset_url(path: str) -> str:
        if not path:
            return ""
        rel_path = os.path.relpath(path, job["work_dir"]).replace(os.sep, "/")
        return f"/jobs/{job['id']}/asset/{rel_path}"

    title = html.escape(notes.get("title") or info.get("title") or "课程笔记")
    summary_html = "".join(f"<li>{html.escape(item)}</li>" for item in notes.get("summary", []))
    sections_html = []
    section_images = section_images or []

    def render_box(class_name: str, title: str, items: list[str]) -> str:
        if not items:
            return ""
        box_items = "".join(f"<li>{html.escape(item)}</li>" for item in items)
        return f'<div class="{class_name}"><strong>{html.escape(title)}</strong><ul>{box_items}</ul></div>'

    def render_subsection(subsection: dict) -> str:
        paragraphs = "".join(f"<p>{html.escape(item)}</p>" for item in subsection.get("paragraphs", []))
        bullets = ""
        if subsection.get("bullets"):
            bullet_items = "".join(f"<li>{html.escape(item)}</li>" for item in subsection["bullets"])
            bullets = f"<ul>{bullet_items}</ul>"
        formula_html = ""
        formula = subsection.get("formula") or {}
        if formula.get("expression"):
            symbol_notes = "".join(f"<li>{html.escape(item)}</li>" for item in formula.get("symbol_notes", []))
            formula_html = (
                f'<div class="formula"><h4>{html.escape(formula.get("title") or "公式")}</h4>'
                f'<pre>{html.escape(formula["expression"])}</pre>'
                f'<ul>{symbol_notes}</ul></div>'
            )
        code_html = ""
        code = subsection.get("code") or {}
        if code.get("content"):
            code_html = (
                f'<div class="code-block"><div class="code-caption">{html.escape(code.get("caption") or "代码片段")}</div>'
                f'<pre><code>{html.escape(code["content"])}</code></pre></div>'
            )
        return (
            f'<div class="subsection"><h3>{html.escape(subsection.get("heading", "未命名小节"))}</h3>'
            f"{paragraphs}{bullets}"
            f'{render_box("importantbox-html", "必须掌握", subsection.get("important", []))}'
            f'{render_box("knowledgebox-html", "背景与补充", subsection.get("knowledge", []))}'
            f'{render_box("warningbox-html", "常见误区", subsection.get("warnings", []))}'
            f"{formula_html}{code_html}</div>"
        )

    for idx, section in enumerate(notes.get("sections", [])):
        bullets = "".join(f"<li>{html.escape(item)}</li>" for item in section.get("bullets", []))
        image_html = ""
        if idx < len(section_images):
            section_image_url = asset_url(section_images[idx])
            image_html = f'<div class="illustration"><img src="{html.escape(section_image_url)}" alt="section image"></div>'
        goal_html = ""
        if section.get("goal"):
            goal_html = f'<div class="knowledgebox-html"><strong>本章目标</strong><p>{html.escape(section["goal"])}</p></div>'
        subsection_html = "".join(render_subsection(item) for item in section.get("subsections", []))
        section_summary = "".join(f"<li>{html.escape(item)}</li>" for item in section.get("section_summary", []))
        sections_html.append(
            f"<section><h2>{html.escape(section.get('heading', '未命名章节'))}</h2>{goal_html}{image_html}<ul>{bullets}</ul>{subsection_html}<div class=\"section-summary\"><h3>本章小结</h3><ul>{section_summary}</ul></div></section>"
        )
    conclusion_html = "".join(f"<li>{html.escape(item)}</li>" for item in notes.get("conclusion", []))
    cover = ""
    cover_path = os.path.join(job["work_dir"], "cover.jpg")
    if not os.path.exists(cover_path):
        cover_path = os.path.join(job["work_dir"], "cover.png")
    if os.path.exists(cover_path):
        cover = f'<div class="cover"><img src="{html.escape(asset_url(cover_path))}" alt="thumbnail"></div>'
    elif info.get("thumbnail"):
        cover = f'<div class="cover"><img src="{html.escape(info["thumbnail"])}" alt="thumbnail"></div>'
    meta_pairs = [
        ("来源", job.get("source_url") or info.get("_local_filename") or "本地上传视频"),
        ("平台", job["platform"]),
        ("频道", info.get("channel") or info.get("uploader") or "未知"),
        ("上传日期", info.get("upload_date") or "未知"),
    ]
    meta_html = "".join(
        f"<li><strong>{html.escape(label)}：</strong>{html.escape(str(value))}</li>" for label, value in meta_pairs
    )
    generated_at = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>{title}</title>
  <style>
    @page {{ size: A4; margin: 18mm; }}
    body {{ font-family: "Noto Sans CJK SC", "WenQuanYi Zen Hei", sans-serif; color: #1f2937; line-height: 1.7; }}
    h1, h2 {{ color: #0f172a; }}
    h1 {{ font-size: 28px; margin-bottom: 10px; }}
    h2 {{ font-size: 18px; margin-top: 24px; border-bottom: 1px solid #cbd5e1; padding-bottom: 6px; }}
    .meta, .summary, section, .footer {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 12px; padding: 14px 16px; margin: 16px 0; }}
    .cover, .illustration {{ margin: 18px 0; text-align: center; }}
    .cover img, .illustration img {{ max-width: 100%; max-height: 280px; border-radius: 12px; }}
    ul {{ margin: 8px 0 0 20px; }}
    .subtle {{ color: #475569; font-size: 12px; }}
    .meta strong {{ word-break: break-all; }}
    .meta li {{ overflow-wrap: anywhere; }}
    .subsection {{ margin-top: 18px; padding-top: 8px; border-top: 1px dashed #cbd5e1; }}
    .subsection h3, .section-summary h3 {{ font-size: 16px; margin: 8px 0; color: #0f172a; }}
    .knowledgebox-html, .importantbox-html, .warningbox-html, .formula, .code-block, .section-summary {{ margin: 14px 0; padding: 12px 14px; border-radius: 12px; }}
    .knowledgebox-html {{ background: #eff6ff; border: 1px solid #93c5fd; }}
    .importantbox-html {{ background: #fef9c3; border: 1px solid #facc15; }}
    .warningbox-html {{ background: #fee2e2; border: 1px solid #f87171; }}
    .formula {{ background: #eef2ff; border: 1px solid #a5b4fc; }}
    .formula pre, .code-block pre {{ white-space: pre-wrap; overflow-x: auto; }}
    .code-block {{ background: #0f172a; color: #e2e8f0; border: 1px solid #334155; }}
    .code-caption {{ margin-bottom: 8px; color: #cbd5e1; font-weight: 600; }}
    .section-summary {{ background: #f8fafc; border: 1px dashed #94a3b8; }}
  </style>
</head>
<body>
  <h1>{title}</h1>
  {cover}
  <div class="meta">
    <ul>{meta_html}</ul>
  </div>
  <div class="summary">
    <h2>摘要</h2>
    <ul>{summary_html}</ul>
  </div>
  {''.join(sections_html)}
  <div class="footer">
    <h2>总结与延伸</h2>
    <ul>{conclusion_html}</ul>
    <p class="subtle">生成时间：{generated_at}</p>
  </div>
</body>
</html>"""

