"""把 PHIS 教程 Notebook 转成适合阅读和打印的 Word 文档。

用法（在项目根目录执行）：
    uv run python tutorials/phis/build_docx.py

脚本以同目录下的 ``.ipynb`` 为唯一内容来源，生成同名 ``.docx``。
这样修改 Notebook 后重新运行脚本即可同步更新教程文档。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor


HERE = Path(__file__).resolve().parent
NOTEBOOK_PATH = HERE / "phis_captcha_tutorial.ipynb"
DOCX_PATH = HERE / "phis_captcha_tutorial.docx"

BODY_FONT = "Microsoft YaHei"
CODE_FONT = "Consolas"


def set_run_font(run, font_name: str, size: int | None = None, bold=None):
    """同时设置拉丁字体和中文字体，避免 Word 回退到默认字体。"""
    run.font.name = font_name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def shade_paragraph(paragraph, fill: str = "F2F4F7"):
    """为段落添加浅灰色背景，用于区分代码块。"""
    properties = paragraph._p.get_or_add_pPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:color"), "auto")
    shading.set(qn("w:fill"), fill)
    properties.append(shading)


def add_inline_text(paragraph, text: str, size: int = 11):
    """解析行内 Markdown 的 `代码` 和 **加粗** 语法。"""
    tokens = re.split(r"(`[^`]+`|\*\*[^*]+\*\*)", text)
    for token in tokens:
        if not token:
            continue
        if token.startswith("`") and token.endswith("`"):
            run = paragraph.add_run(token[1:-1])
            set_run_font(run, CODE_FONT, size - 1)
            run.font.color.rgb = RGBColor(0xB0, 0x30, 0x60)
        elif token.startswith("**") and token.endswith("**"):
            run = paragraph.add_run(token[2:-2])
            set_run_font(run, BODY_FONT, size, bold=True)
        else:
            run = paragraph.add_run(token)
            set_run_font(run, BODY_FONT, size)


def add_code_block(document: Document, text: str):
    """把代码单元格渲染成带浅灰背景、等宽字体的段落。"""
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(8)
    shade_paragraph(paragraph)
    run = paragraph.add_run(text.rstrip())
    set_run_font(run, CODE_FONT, 9)
    return paragraph


def add_markdown_cell(document: Document, text: str):
    """渲染 Notebook 的 Markdown 单元格。"""
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].rstrip()

        if not line.strip():
            index += 1
            continue

        # Markdown 代码围栏：在 Markdown 单元格中也按代码块渲染。
        if line.startswith("```"):
            index += 1
            block_lines = []
            while index < len(lines) and not lines[index].startswith("```"):
                block_lines.append(lines[index])
                index += 1
            add_code_block(document, "\n".join(block_lines))
            index += 1
            continue

        # 标题：根据 # 的数量选择 Word 标题级别。
        heading_match = re.match(r"^(#{1,6})\s+(.*)$", line)
        if heading_match:
            level = len(heading_match.group(1))
            heading = document.add_heading(level=min(level, 4))
            run = heading.add_run(heading_match.group(2))
            set_run_font(run, BODY_FONT, max(14, 22 - level * 2), bold=True)
            index += 1
            continue

        # 无序列表。
        bullet_match = re.match(r"^\s*[-*]\s+(.*)$", line)
        if bullet_match:
            paragraph = document.add_paragraph(style="List Bullet")
            add_inline_text(paragraph, bullet_match.group(1))
            index += 1
            continue

        # 有序列表。
        number_match = re.match(r"^\s*\d+\.\s+(.*)$", line)
        if number_match:
            paragraph = document.add_paragraph(style="List Number")
            add_inline_text(paragraph, number_match.group(1))
            index += 1
            continue

        # 引用块。
        if line.startswith(">"):
            paragraph = document.add_paragraph()
            paragraph.paragraph_format.left_indent = Pt(18)
            run = paragraph.add_run(line.lstrip("> ").strip())
            set_run_font(run, BODY_FONT, 10)
            run.italic = True
            run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
            index += 1
            continue

        # 普通段落：合并连续的非空行。
        paragraph_lines = [line]
        index += 1
        while (
            index < len(lines)
            and lines[index].strip()
            and not re.match(
                r"^(#{1,6})\s+|^\s*[-*]\s+|^\s*\d+\.\s+|^>|^```", lines[index]
            )
        ):
            paragraph_lines.append(lines[index].rstrip())
            index += 1
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(6)
        add_inline_text(paragraph, "".join(paragraph_lines))


def build():
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))

    document = Document()
    # 设置默认正文样式。
    normal = document.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(11)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)

    for cell in notebook["cells"]:
        source = cell.get("source", "")
        if isinstance(source, list):
            source = "".join(source)
        if cell.get("cell_type") == "markdown":
            add_markdown_cell(document, source)
        elif cell.get("cell_type") == "code":
            add_code_block(document, source)

    # 页脚页码是一个很轻量的阅读辅助，便于打印后翻阅。
    footer = document.sections[0].footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run()
    set_run_font(run, BODY_FONT, 9)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    run._r.addnext(field)

    document.save(DOCX_PATH)
    print(f"已生成：{DOCX_PATH.relative_to(HERE.parent.parent)}")


if __name__ == "__main__":
    build()
