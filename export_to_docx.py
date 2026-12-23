#!/usr/bin/env python3
"""
Convert SCIENTIFIC_PUBLICATION_CLAIM2024.md and CLAIM_2024_CHECKLIST.md
into publication-styled Microsoft Word (.docx) documents with embedded figures,
formatted tables, and clean Unicode mathematical notation.
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

BASE_DIR = Path(__file__).resolve().parent


def clean_latex_math(text: str) -> str:
    """Convert inline LaTeX ($...$) in the manuscript into clean Unicode academic text."""
    def replace_math(match: re.Match) -> str:
        s = match.group(1)
        # Fractions
        s = s.replace(r"\frac{2|P \cap G|}{|P| + |G|}", "2|P ∩ G| / (|P| + |G|)")
        s = s.replace(r"\frac{|P \cap G|}{|P \cup G|}", "|P ∩ G| / |P ∪ G|")
        s = s.replace(r"\frac{\pi^{1/3}(6V)^{2/3}}{A}", "π^(1/3)(6V)^(2/3) / A")
        # Common commands
        replacements = [
            (r"\text{ nm}^3", " nm³"),
            (r"\text{ nm}", " nm"),
            (r"\text{ }\mu\text{m}^3", " μm³"),
            (r"\text{ }\mu\text{m}", " μm"),
            (r"\text{ s}", " s"),
            (r"\text{ GB}", " GB"),
            (r"\text{–}", "–"),
            (r"\text{DSC}", "DSC"),
            (r"\text{IoU}", "IoU"),
            (r"\text{vox}", "vox"),
            (r"\mu\text{m}^3", "μm³"),
            (r"\mu\text{m}", "μm"),
            (r"\mu", "μ"),
            (r"\alpha", "α"),
            (r"\delta", "δ"),
            (r"\Psi", "Ψ"),
            (r"\Delta", "Δ"),
            (r"\times", "×"),
            (r"\pm", "±"),
            (r"\cup", "∪"),
            (r"\cap", "∩"),
            (r"\ge", "≥"),
            (r"\le", "≤"),
            (r"\%", "%"),
            (r"10^{-6}", "10⁻⁶"),
            (r"10^{-5}", "10⁻⁵"),
            (r"10^{-9}", "10⁻⁹"),
            (r"10^{-11}", "10⁻¹¹"),
            (r"10^{-13}", "10⁻¹³"),
            (r"10^{-14}", "10⁻¹⁴"),
            (r"10^9", "10⁹"),
            ("{,}", ","),
            (r"\rightarrow", "→"),
            (r"\to", "→"),
        ]
        for old, new in replacements:
            s = s.replace(old, new)
        s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
        # Real super/subscripts: wrap in sentinels that emit_runs turns into Word formatting
        s = re.sub(r"\^\{([^{}]*)\}", lambda m: SUP_OPEN + m.group(1) + SUP_CLOSE, s)
        s = re.sub(r"_\{([^{}]*)\}", lambda m: SUB_OPEN + m.group(1) + SUB_CLOSE, s)
        s = re.sub(r"\^\(([^()]*)\)", lambda m: SUP_OPEN + m.group(1) + SUP_CLOSE, s)  # e.g. \frac output π^(1/3)
        s = re.sub(r"(?<![A-Za-z0-9])-(?=\d)", "−", s)
        s = s.replace("{", "").replace("}", "")
        return s

    return re.sub(r"\$([^$]+)\$", replace_math, text)


SUP_OPEN, SUP_CLOSE, SUB_OPEN, SUB_CLOSE = "\x01", "\x02", "\x03", "\x04"
_SCRIPT_RE = re.compile(r"(\x01[^\x02]*\x02|\x03[^\x04]*\x04)")


def emit_runs(paragraph, text: str, size_pt: float, bold=False, italic=False, color=None):
    """Add text as runs, turning super/subscript sentinels into Word super/subscript."""
    for part in _SCRIPT_RE.split(text):
        if not part:
            continue
        run = paragraph.add_run(part.strip("\x01\x02\x03\x04"))
        run.font.size = Pt(size_pt)
        run.bold = bold or None
        run.italic = italic or None
        if color is not None:
            run.font.color.rgb = color
        if part[0] == SUP_OPEN:
            run.font.superscript = True
        elif part[0] == SUB_OPEN:
            run.font.subscript = True


def clean_plain(text: str) -> str:
    """Math cleanup plus removal of Markdown code/escape marks, for headings and table headers."""
    return clean_latex_math(text).replace("`", "").replace("\\*", "*")


def add_formatted_runs(paragraph, text: str, base_size_pt: float = 11.0, italic_default: bool = False):
    """Parse **bold**, *italic*, `code`, and superscripts (^1,^2,^*) into Word runs."""
    text = clean_latex_math(text).replace("`", "").replace("\\*", "\u2020")

    # Tokenize **bold** and *italic*
    pattern = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*)")
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            emit_runs(paragraph, text[pos:m.start()], base_size_pt, italic=italic_default)
        tok = m.group(0)
        if tok.startswith("**"):
            emit_runs(paragraph, tok[2:-2], base_size_pt, bold=True, italic=italic_default)
        else:
            emit_runs(paragraph, tok[1:-1], base_size_pt, italic=True)
        pos = m.end()
    if pos < len(text):
        emit_runs(paragraph, text[pos:], base_size_pt, italic=italic_default)


def set_cell_shading(cell, hex_color: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="44546A"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="44546A"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="D9D9D9"/>'
        '<w:left w:val="none"/>'
        '<w:right w:val="none"/>'
        '<w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def add_page_number(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = "PAGE"
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "end")
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(0x66, 0x66, 0x66)


def parse_markdown_table(lines: list[str], start_idx: int) -> tuple[list[list[str]], int]:
    rows = []
    i = start_idx
    while i < len(lines) and lines[i].strip().startswith("|"):
        line = lines[i].strip()
        cells = [c.strip() for c in line.strip("|").split("|")]
        # Skip separator row (---, :---, :---:)
        if not all(re.fullmatch(r":?-+:?", c.replace(" ", "")) for c in cells):
            rows.append(cells)
        i += 1
    return rows, i


def convert_md_to_docx(md_path: Path, docx_path: Path, compact_tables: bool = False):
    doc = Document()

    # Page layout: Letter, 1-inch margins
    for sec in doc.sections:
        sec.top_margin = Inches(0.9)
        sec.bottom_margin = Inches(0.9)
        sec.left_margin = Inches(0.95)
        sec.right_margin = Inches(0.95)
        add_page_number(sec)

    # Base Normal style
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.font.color.rgb = RGBColor(0x1F, 0x23, 0x28)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15

    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        raw = lines[i]
        line = raw.strip()

        if not line or line == "---":
            i += 1
            continue

        # Headings
        if line.startswith("# "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(10)
            emit_runs(p, clean_plain(line[2:].strip()), 16, bold=True, color=RGBColor(0x1B, 0x36, 0x5D))
            i += 1
            continue
        if line.startswith("## "):
            heading_text = clean_plain(line[3:].strip())
            if heading_text in ("Tables", "Figures"):
                doc.add_page_break()
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(14)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.keep_with_next = True
            emit_runs(p, heading_text, 13, bold=True, color=RGBColor(0x1B, 0x36, 0x5D))
            i += 1
            continue
        if line.startswith("#### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            emit_runs(p, clean_plain(line[5:].strip()), 10.5, bold=True, italic=True, color=RGBColor(0x2B, 0x4C, 0x7E))
            i += 1
            continue
        if line.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            emit_runs(p, clean_plain(line[4:].strip()), 11.5, bold=True, color=RGBColor(0x2B, 0x4C, 0x7E))
            i += 1
            continue

        # Image: ![alt](path)
        img_match = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", line)
        if img_match:
            img_rel = img_match.group(2)
            img_file = (md_path.parent / img_rel).resolve()
            if img_file.exists():
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(8)
                p.paragraph_format.space_after = Pt(3)
                p.paragraph_format.keep_with_next = True
                run = p.add_run()
                run.add_picture(str(img_file), width=Inches(5.6))
            i += 1
            continue

        # Markdown pipe table
        if line.startswith("|"):
            rows, next_i = parse_markdown_table(lines, i)
            if rows:
                n_cols = max(len(r) for r in rows)
                tbl = doc.add_table(rows=len(rows), cols=n_cols)
                tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
                set_table_borders(tbl)
                font_sz = 8.5 if compact_tables or n_cols >= 6 else 9.5

                for r_idx, row in enumerate(rows):
                    tr = tbl.rows[r_idx]
                    for c_idx in range(n_cols):
                        cell = tr.cells[c_idx]
                        cell.text = ""
                        cp = cell.paragraphs[0]
                        cp.paragraph_format.space_before = Pt(2)
                        cp.paragraph_format.space_after = Pt(2)
                        cp.paragraph_format.line_spacing = 1.05
                        if c_idx > 0 and not compact_tables:
                            cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        val = row[c_idx] if c_idx < len(row) else ""
                        if r_idx == 0:
                            set_cell_shading(cell, "1B365D")
                            emit_runs(cp, clean_plain(val.replace("**", "")), font_sz, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))
                        else:
                            if r_idx % 2 == 0:
                                set_cell_shading(cell, "F4F6F9")
                            add_formatted_runs(cp, val, base_size_pt=font_sz)
                # Small spacer after table
                sp = doc.add_paragraph()
                sp.paragraph_format.space_before = Pt(0)
                sp.paragraph_format.space_after = Pt(4)
            i = next_i
            continue

        # Numbered reference list (e.g. "1. Pokrovskaya...")
        if re.match(r"^\d+\.\s+", line):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.3)
            p.paragraph_format.first_line_indent = Inches(-0.3)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.1
            add_formatted_runs(p, line, base_size_pt=9.5)
            i += 1
            continue

        # Figure / Table caption styling
        if line.startswith("**Figure ") or line.startswith("**Table "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            if line.startswith("**Table "):
                p.paragraph_format.keep_with_next = True
            add_formatted_runs(p, line, base_size_pt=9.5)
            i += 1
            continue

        # Regular paragraph (merge consecutive non-blank lines ending with two spaces as soft breaks)
        p = doc.add_paragraph()
        while i < len(lines):
            cur_raw = lines[i]
            cur = cur_raw.strip()
            if (
                not cur
                or cur == "---"
                or cur.startswith("#")
                or cur.startswith("|")
                or cur.startswith("![")
                or re.match(r"^\d+\.\s+", cur)
            ):
                break
            add_formatted_runs(p, cur, base_size_pt=10.5)
            if cur_raw.endswith("  "):
                p.add_run().add_break()
                i += 1
            else:
                i += 1
                break

    doc.save(str(docx_path))
    print(f"[OK] Saved {docx_path} ({docx_path.stat().st_size / 1024:.1f} KB)")


def main():
    convert_md_to_docx(
        BASE_DIR / "SCIENTIFIC_PUBLICATION_CLAIM2024.md",
        BASE_DIR / "SCIENTIFIC_PUBLICATION_CLAIM2024.docx",
        compact_tables=False,
    )
    convert_md_to_docx(
        BASE_DIR / "SUPPLEMENTARY_MATERIAL.md",
        BASE_DIR / "SUPPLEMENTARY_MATERIAL.docx",
        compact_tables=True,
    )
    convert_md_to_docx(
        BASE_DIR / "CLAIM_2024_CHECKLIST.md",
        BASE_DIR / "CLAIM_2024_CHECKLIST.docx",
        compact_tables=True,
    )


if __name__ == "__main__":
    main()

