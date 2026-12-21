"""将学术 Markdown 排版为可搜索的中英混排 PDF。"""

from __future__ import annotations

from html import escape
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import pymupdf
from markdown_it import MarkdownIt

from config import settings


_PAPER_CSS = """
@font-face { font-family: Paper; src: url(Paper.ttf); }
body { font-family: Paper; font-size: 11pt; line-height: 1.46; color: #1f2937; }
h1 { font-size: 20pt; margin: 0 0 18pt; }
h2 { font-size: 15pt; margin-top: 16pt; }
h3, h4 { font-size: 12pt; }
h1, h2, h3, h4 { page-break-after: avoid; }
p, li { margin: 0 0 8pt; }
blockquote { color: #475569; border-left: 2pt solid #94a3b8; padding-left: 9pt; }
pre, code, pre code { font-family: Paper; font-size: 10pt; }
table { border-collapse: collapse; width: 100%; font-size: 10pt; }
th, td { border: 0.5pt solid #cbd5e1; padding: 4pt; }
th { color: #1e3a58; }
"""


def export_paper_to_pdf(markdown: str, title: str) -> Path:
    """导出到项目 outputs，返回新文件的绝对路径。"""
    markdown, title = markdown.strip(), title.strip()
    if not markdown or not title:
        raise ValueError("标题和 Markdown 正文均不能为空。")
    if len(markdown) > 120_000 or len(title) > 300:
        raise ValueError("PDF 导出支持最多 12 万个正文字符和 300 个标题字符。")

    parser = MarkdownIt("commonmark", {"html": False}).enable("table")
    # 只渲染图片说明，防止文稿引用任意本地文件。
    parser.renderer.rules["image"] = (
        lambda tokens, index, *_: f"[图片：{escape(tokens[index].content)}]"
    )
    # 已有同名一级标题时，以明确传入的标题为准，避免重复。
    if markdown.splitlines()[0].strip() == f"# {title}":
        markdown = markdown.partition("\n")[2]
    body = f"<h1>{escape(title)}</h1>{parser.render(markdown)}"
    archive = pymupdf.Archive()
    archive.add((pymupdf.Font(fontname="cjk").buffer, "Paper.ttf"))
    story = pymupdf.Story(body, user_css=_PAPER_CSS, archive=archive)
    page_rect = pymupdf.paper_rect("a4")
    frame = page_rect + (52, 52, -52, -52)

    buffer = BytesIO()
    writer = pymupdf.DocumentWriter(buffer)
    try:
        for _ in range(400):
            more, filled = story.place(frame)
            if more and pymupdf.Rect(filled).is_empty:
                raise ValueError("有内容无法放入 PDF 页面，请检查过大的表格或长行。")
            story.draw(writer.begin_page(page_rect))
            writer.end_page()
            if not more:
                break
        else:
            raise ValueError("PDF 超过 400 页，请拆分文稿。")
    finally:
        writer.close()

    with pymupdf.open(stream=buffer.getvalue(), filetype="pdf") as document:
        document.set_metadata({"title": title})
        for page in document:
            page.insert_text(
                (frame.x0, page_rect.y1 - 28),
                f"{page.number + 1} / {len(document)}", fontsize=9,
            )
        data = document.tobytes(garbage=3, deflate=True)

    output_dir = settings.outputs_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output_dir, prefix="paper-", suffix=".pdf", delete=False) as file:
        path = Path(file.name)
        try:
            file.write(data)
            file.flush()
        except OSError:
            file.close()
            path.unlink(missing_ok=True)
            raise
    return path
