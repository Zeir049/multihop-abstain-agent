"""Converts the generated submission report (Markdown) to Word. Text and numbers are copied as they are; nothing is recomputed.
Handles the subset the generator writes: headings, paragraphs, block quotes, bullet / numbered lists (2-space nesting),
pipe tables, images with a caption line, **bold**, *italic*, `code`.
SVG figures are rasterised with PyMuPDF (a PNG next to the SVG). Run with Windows Python (python-docx, pymupdf):
  python md_to_docx.py <report.md> <out.docx>"""
import os
import re
import sys

import pymupdf
from docx import Document
from docx.enum.section import WD_ORIENT  # noqa: F401
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

SRC, OUT = sys.argv[1], sys.argv[2]
BASE = os.path.dirname(os.path.abspath(SRC))
FONT = "Malgun Gothic"
lines = open(SRC, encoding="utf-8").read().splitlines()

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
for side in ("left_margin", "right_margin"):
    setattr(sec, side, Cm(2.0))
sec.top_margin = sec.bottom_margin = Cm(2.0)
TEXT_W = 21.0 - 4.0


def set_font(style_or_run, size=None, bold=None, color=None):
    f = style_or_run.font
    f.name = FONT
    rpr = style_or_run.element.get_or_add_rPr() if hasattr(style_or_run.element, "get_or_add_rPr") else style_or_run.element.rPr
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.insert(0, rf)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), FONT)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rf.get(qn(a)) is not None:
            del rf.attrib[qn(a)]
    if size:
        f.size = Pt(size)
    if bold is not None:
        f.bold = bold
    if color:
        f.color.rgb = RGBColor.from_string(color)


st = doc.styles
set_font(st["Normal"], 10.5)
st["Normal"].paragraph_format.space_after = Pt(4)
st["Normal"].paragraph_format.line_spacing = 1.15   # back to the original value (1.1 was only to fit 10 pages; no page limit applies)
for name, size in (("Title", 18), ("Heading 1", 15), ("Heading 2", 13), ("Heading 3", 11.5), ("Heading 4", 10.5)):
    set_font(st[name], size, True, "1F2A44")
    pf = st[name].paragraph_format
    pf.space_before, pf.space_after, pf.keep_with_next = Pt(12 if name != "Heading 4" else 8), Pt(6), True
for name in ("List Bullet", "List Bullet 2", "List Bullet 3", "List Number", "Quote"):
    set_font(st[name], 10.5)
    st[name].paragraph_format.space_after = Pt(2)

INLINE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*\s][^*]*\*)")


def add_runs(p, text, size=None, bold_all=False):
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            add_runs(p, part[2:-2], size, bold_all=True)   # bold text may hold `code` or *italic*: parse it, all bold
            continue
        elif part.startswith("`") and part.endswith("`"):
            r, b, it, code = p.add_run(part[1:-1]), bold_all, False, True
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            r, b, it, code = p.add_run(part[1:-1]), bold_all, True, False
        else:
            r, b, it, code = p.add_run(part), bold_all, False, False
        set_font(r, size, b or None)
        r.italic = it or None
        if code:
            r.font.name = "Consolas"
            r.element.rPr.rFonts.set(qn("w:ascii"), "Consolas")
            r.element.rPr.rFonts.set(qn("w:hAnsi"), "Consolas")
            r.font.color.rgb = RGBColor(0x33, 0x33, 0x55)


def shade(cell, hexcolor):
    tcpr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), hexcolor)
    tcpr.append(sh)


def table(rows):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    head, body = cells[0], [r for r in cells[2:]]
    n = len(head)
    size = 9 if n <= 5 else 8 if n <= 8 else 7.5
    t = doc.add_table(rows=1 + len(body), cols=n)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    mar = OxmlElement("w:tblCellMar")           # narrower left/right cell padding so short numbers do not wrap
    for side, v in (("left", 45), ("right", 45)):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:w"), str(v))
        e.set(qn("w:type"), "dxa")
        mar.append(e)
    t._tbl.tblPr.append(mar)
    # column widths: proportional to the widest body cell (Korean characters count double; headers may wrap,
    # so they count at half weight), within the text width
    def dw(s):
        s = re.sub(r"\*\*|`", "", s)
        return sum(2 if ord(ch) > 0x2E80 else 1 for ch in s)
    lens = [max([dw(r[i]) for r in body if i < len(r)] + [dw(head[i]) / 2]) + 3 for i in range(n)]
    tot = sum(lens)
    need = [l * size * 0.5 / 28.35 for l in lens]    # approx. cm a cell needs on one line (half-em per display unit)
    if sum(need) > TEXT_W:
        # too wide for the page: keep the label column on one line (up to 40% of the width), the rest share what is left
        w0 = min(need[0], 0.4 * TEXT_W)
        rest = sum(lens[1:])
        widths = [Cm(w0)] + [Cm(max(1.1, (TEXT_W - w0) * l / rest)) for l in lens[1:]]
    else:
        widths = [Cm(max(1.1, TEXT_W * l / tot)) for l in lens]
    t.autofit = False
    for i, r in enumerate([head] + body):
        for j in range(n):
            c = t.cell(i, j)
            c.width = widths[j]
            p = c.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            add_runs(p, r[j] if j < len(r) else "", size, bold_all=(i == 0))
            if i == 0:
                shade(c, "DCE6F2")
    trpr = t.rows[0]._tr.get_or_add_trPr()   # repeat the header row on each page
    h = OxmlElement("w:tblHeader")
    h.set(qn("w:val"), "true")
    trpr.append(h)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def image(path, caption):
    p_svg = os.path.join(BASE, path)
    png = os.path.splitext(p_svg)[0] + ".png"
    if p_svg.endswith(".svg"):
        pymupdf.open(p_svg)[0].get_pixmap(dpi=200).save(png)
    doc.add_picture(png, width=Cm(TEXT_W))
    cp = doc.add_paragraph()
    add_runs(cp, caption, 9)
    for r in cp.runs:
        r.italic = True


i = 0
while i < len(lines):
    l = lines[i]
    s = l.strip()
    if not s:
        i += 1
        continue
    if s.startswith("|"):
        block = []
        while i < len(lines) and lines[i].strip().startswith("|"):
            block.append(lines[i])
            i += 1
        table(block)
        continue
    m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", s)
    if m:
        cap = m.group(1)
        i += 1
        while i < len(lines) and not lines[i].strip():
            i += 1
        if i < len(lines) and lines[i].strip().startswith("*") and lines[i].strip().endswith("*"):
            cap = lines[i].strip().strip("*")
            i += 1
        image(m.group(2), cap)
        continue
    if s.startswith("```"):
        i += 1
        while i < len(lines) and not lines[i].strip().startswith("```"):
            p = doc.add_paragraph()
            r = p.add_run(lines[i])
            r.font.name, r.font.size = "Consolas", Pt(8.5)
            p.paragraph_format.space_after = Pt(0)
            i += 1
        i += 1
        continue
    hm = re.match(r"^(#{1,4}) (.*)", l)
    if hm:
        level = len(hm.group(1))
        text = hm.group(2)
        if level == 1 and text.strip() == "부록":
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        p = doc.add_paragraph(style="Title" if (level == 1 and i == 0) else f"Heading {min(level, 4) if level > 1 else 1}")
        add_runs(p, text)
        i += 1
        continue
    if s.startswith(">"):
        p = doc.add_paragraph(style="Quote")
        add_runs(p, s.lstrip("> ").strip())
        i += 1
        continue
    bm = re.match(r"^( *)([-*]|\d+(?:-\d+)?\.) (.*)", l)
    if bm:
        depth = len(bm.group(1)) // 2
        if bm.group(2) in ("-", "*"):
            style = ["List Bullet", "List Bullet 2", "List Bullet 3"][min(depth, 2)]
            p = doc.add_paragraph(style=style)
            if depth >= 3:   # the template has no "List Bullet 4": indent level 4+ one step further per level than level 3
                base = st["List Bullet 3"].paragraph_format.left_indent or Cm(1.9)
                p.paragraph_format.left_indent = base + Cm(0.63 * (depth - 2))
                p.paragraph_format.first_line_indent = Cm(-0.63)
            add_runs(p, bm.group(3))
        else:
            p = doc.add_paragraph(style="List Bullet" if depth == 0 else "List Bullet 2")
            p.style = st["Normal"]
            p.paragraph_format.left_indent = Cm(0.6 + 0.6 * depth)
            p.paragraph_format.first_line_indent = Cm(-0.6)
            add_runs(p, f"{bm.group(2)} {bm.group(3)}")
        i += 1
        continue
    p = doc.add_paragraph()
    add_runs(p, s)
    i += 1

doc.core_properties.title = "다단계 질의응답 에이전트 기말 프로젝트 보고서"
doc.save(OUT)
print("wrote", OUT, "| paragraphs", len(doc.paragraphs), "| tables", len(doc.tables), "| images", len(doc.inline_shapes))
