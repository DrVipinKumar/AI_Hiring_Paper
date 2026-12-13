# -*- coding: utf-8 -*-
"""Helpers for build_paper.py: result loading, keyed citations, Word formatting."""
import json
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

R, P = "results_paper", "results_paper/primary"
REFS = json.load(open("refs_keyed.json", encoding="utf-8"))

# ------------------------------------------------------------------ results
t1 = pd.read_csv(f"{P}/table1_main.csv").set_index("pipeline")
pw = pd.read_csv(f"{P}/table2_pairwise_tests.csv")
pwa = pd.read_csv(f"{P}/table2b_ablation_tests.csv")
fair = pd.read_csv(f"{P}/table3_fairness.csv")
fdiff = pd.read_csv(f"{P}/table3b_fairness_pairwise_diff.csv")
bands = pd.read_csv(f"{P}/table4_hac_bands.csv").set_index("band")
gee1 = pd.read_csv(f"{P}/table4b_hac_gee_logit.csv")
gee2 = pd.read_csv(f"{P}/table4c_hac_gee_value_added.csv")
hyp = pd.read_csv(f"{P}/table6_hypotheses.csv").set_index("hypothesis")
sens_thr = pd.read_csv(f"{P}/table5_threshold_sensitivity.csv")
rep = pd.read_csv(f"{R}/replications.csv")
grid = pd.read_csv(f"{R}/sensitivity_grid.csv")
params = json.load(open(f"{R}/simulation_parameters.json"))
numbers = json.load(open(f"{R}/numbers.json"))
reviewers = pd.read_csv(f"{R}/SIMULATED_reviewer_profiles.csv")
sessions = pd.read_csv(f"{R}/SIMULATED_reviewer_session_log.csv")
cand = pd.read_csv(f"{R}/simulated_candidates.csv")


def f(x, d=3):
    return f"{x:.{d}f}"


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def pfmt(p):
    return "p < .001" if p < 0.001 else "p = " + f"{p:.3f}".replace("0.", ".", 1)


def pw_get(a, b, col, table=None):
    """Value of a paired-comparison column for 'a vs b' (sign flipped if the table has 'b vs a')."""
    table = pw if table is None else table
    r = table[table.comparison == f"{a} vs {b}"]
    if len(r):
        return float(r[col].iloc[0])
    r = table[table.comparison == f"{b} vs {a}"]
    v = float(r[col].iloc[0])
    return -v if col in ("dAUC", "d_validity", "Cohens_q", "DeLong_Z", "Williams_t") else v


def fair_get(pipe, att, met, col="gap"):
    r = fair[(fair.pipeline == pipe) & (fair.attribute == att) & (fair.metric == met)]
    return float(r[col].iloc[0])


def rep_summary(pipe, col):
    s = rep[rep.pipeline == pipe][col]
    return s.mean(), s.std()


def rep_wins(col, a, b, larger_is_better=True):
    w = rep.pivot(index="rep", columns="pipeline", values=col)
    return float(((w[a] > w[b]) if larger_is_better else (w[a] < w[b])).mean())


# ------------------------------------------------------------------ citations (numbered by first use)
_order = []


def C(*keys):
    for k in keys:
        if k not in REFS:
            raise KeyError(f"unknown reference key: {k}")
        if k not in _order:
            _order.append(k)
    nums = sorted(_order.index(k) + 1 for k in keys)
    parts, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        parts.append(f"{nums[i]}\u2013{nums[j]}" if j - i >= 2 else ", ".join(str(n) for n in nums[i:j + 1]))
        i = j + 1
    return "[" + ", ".join(parts) + "]"


def _tidy(t):
    """two-author entries: 'A, and B' -> 'A and B' (IEEE style)"""
    import re as _re
    head, sep, tail = t.partition('"')
    if head.rstrip(", ").count(",") == 1 and ", and " in head:
        head = head.replace(", and ", " and ", 1)
    return head + sep + tail


def ref_list():
    return [(i + 1, _tidy(REFS[k])) for i, k in enumerate(_order)]


def unused_refs():
    return [k for k in REFS if k not in _order]


# ------------------------------------------------------------------ docx helpers
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Inches(1)
st = doc.styles["Normal"]
st.font.name = "Times New Roman"
st.font.size = Pt(11)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
st.paragraph_format.space_after = Pt(6)
st.paragraph_format.line_spacing = 1.15
for name, size in [("Heading 1", 14), ("Heading 2", 12), ("Heading 3", 11)]:
    h = doc.styles[name]
    h.font.name, h.font.size, h.font.bold = "Times New Roman", Pt(size), True
    h.font.color.rgb = RGBColor(0, 0, 0)
    h.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    h.paragraph_format.space_before, h.paragraph_format.space_after = Pt(12), Pt(4)

fp = sec.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = fp.add_run()
for t, txt in (("begin", None), (None, "PAGE"), ("end", None)):
    if t:
        e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), t)
    else:
        e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt
    run._r.append(e)


def H1(t): return doc.add_heading(t, 1)
def H2(t): return doc.add_heading(t, 2)
def H3(t): return doc.add_heading(t, 3)


def P(text, bold=False, italic=False, align=None, size=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold, r.italic = bold, italic
    if size:
        r.font.size = Pt(size)
    if align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "justify":
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


def BUL(text): return doc.add_paragraph(text, style="List Bullet")
def NUMD(text): return doc.add_paragraph(text, style="List Number")


def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), color)
    tcPr.append(shd)


def TABLE(headers, rows, caption, widths=None, size=8.5):
    cap = doc.add_paragraph()
    cap.paragraph_format.keep_with_next = True
    r = cap.add_run(caption); r.bold = True; r.font.size = Pt(10)
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        c = t.rows[0].cells[i]
        c.text = ""
        rr = c.paragraphs[0].add_run(str(h)); rr.bold = True; rr.font.size = Pt(size)
        shade(c, "D9E2F3")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            rr = cells[i].paragraphs[0].add_run(str(v)); rr.font.size = Pt(size)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(1)
                p.paragraph_format.line_spacing = 1.0
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def FIG(path, caption, width=6.3):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(path, width=Inches(width))
    c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = c.add_run(caption); r.italic = True; r.font.size = Pt(9.5)


TN = {k: i + 1 for i, k in enumerate(["params", "reviewers", "main", "pairwise", "fairness", "efficiency", "bands",
                                      "gee1", "gee2", "ablation", "replications", "hyp"])}
FN = {k: i + 1 for i, k in enumerate(["arch", "algo", "accuracy", "fairness", "efficiency", "sens", "rep"])}
