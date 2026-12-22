from __future__ import annotations
from pathlib import Path
"""Export 100% native vector editable PowerPoint (.pptx) for Figure 1:
  - Slide 1: China CHARLS Discovery Cohort (exact editable vector version of Figure 1)
  - Slide 2: China (CHARLS 2011-2023) + UK (ELSA 2004-2024, Waves 2-11) Dual-Cohort Figure 1
Every shape, timeline dot, arrow, and text box is native editable PowerPoint vector XML.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.xmlchemy import OxmlElement

OUT_PPTX = str(Path(os.environ.get("STUDY_ROOT", Path(__file__).resolve().parents[2])) / "figures" / "Figure1_Editable_Study_Design_and_Flowchart.pptx")
OUT_PNG  = str(Path(os.environ.get("STUDY_ROOT", Path(__file__).resolve().parents[2])) / "figures" / "Figure1_Study_Timeline_and_Flowchart.png")
OUT_PDF  = str(Path(os.environ.get("STUDY_ROOT", Path(__file__).resolve().parents[2])) / "figures" / "Figure1_Study_Timeline_and_Flowchart.pdf")

# Nature / JAMA colorblind-safe palette
NAVY      = RGBColor(0x1E, 0x3A, 0x5F)
BLUE      = RGBColor(0x2B, 0x5C, 0x8F)
BLUE_BG   = RGBColor(0xEB, 0xF3, 0xFA)
BLUE_BG2  = RGBColor(0xF3, 0xF8, 0xFC)
RED       = RGBColor(0xB9, 0x2B, 0x27)
RED_BG    = RGBColor(0xFD, 0xF2, 0xF2)
AMBER     = RGBColor(0xC9, 0x82, 0x12)
AMBER_BG  = RGBColor(0xFF, 0xF9, 0xEB)
TEAL      = RGBColor(0x0D, 0x8A, 0x6A)
TEAL_BG   = RGBColor(0xEC, 0xFA, 0xF5)
SLATE     = RGBColor(0x33, 0x41, 0x55)
DARK      = RGBColor(0x0F, 0x17, 0x2A)
WHITE     = RGBColor(0xFF, 0xFF, 0xFF)
GRAY_LINE = RGBColor(0x47, 0x55, 0x69)


def set_arrow_end(connector, arrow_type="triangle", w="med", len_="med"):
    ln = connector.line._get_or_add_ln()
    tail = OxmlElement("a:tailEnd")
    tail.set("type", arrow_type)
    tail.set("w", w)
    tail.set("len", len_)
    ln.append(tail)


def add_title(slide, left, top, width, height, text, size=14, color=DARK):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.text = text
    p.font.name = "Arial"
    p.font.size = Pt(size)
    p.font.bold = True
    p.font.color.rgb = color
    return tb


def add_box(slide, left, top, width, height, lines, fill=WHITE, border=SLATE, border_pt=1.2,
            radius=0.08, align=PP_ALIGN.CENTER, default_size=9.5, default_color=DARK):
    """lines: list of (text, bold, size_or_None, color_or_None)"""
    sh = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    sh.adjustments[0] = radius
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = border
    sh.line.width = Pt(border_pt)
    sh.shadow.inherit = False

    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.08)
    tf.margin_right = Inches(0.08)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)

    for idx, item in enumerate(lines):
        txt, bold, sz, col = item
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_before = Pt(0)
        p.space_after = Pt(1.5 if idx < len(lines) - 1 else 0)
        run = p.add_run()
        run.text = txt
        run.font.name = "Arial"
        run.font.bold = bold
        run.font.size = Pt(sz if sz is not None else default_size)
        run.font.color.rgb = col if col is not None else default_color
    return sh


def add_arrow(slide, x1, y1, x2, y2, color=GRAY_LINE, width_pt=1.35):
    conn = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    conn.line.color.rgb = color
    conn.line.width = Pt(width_pt)
    set_arrow_end(conn)
    return conn


def add_line(slide, x1, y1, x2, y2, color=NAVY, width_pt=2.5):
    conn = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    conn.line.color.rgb = color
    conn.line.width = Pt(width_pt)
    return conn


def add_dot(slide, cx, cy, diam, fill_color, border_color=WHITE, border_pt=1.8):
    sh = slide.shapes.add_shape(
        MSO_SHAPE.OVAL, Inches(cx - diam / 2), Inches(cy - diam / 2), Inches(diam), Inches(diam)
    )
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_color
    sh.line.color.rgb = border_color
    sh.line.width = Pt(border_pt)
    sh.shadow.inherit = False
    return sh


def build_slide1_charls(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank layout

    # ---------------- PANEL A: 12-Year Prospective Study Design ----------------
    add_title(slide, 0.35, 0.18, 12.6, 0.34,
              "A. 12-Year Prospective Two-Stage Landmark Study Design (CHARLS Waves 1–6, 2011–2023)", size=13.5)

    # Phase 1 & Phase 2 background containers
    add_box(slide, 0.45, 0.52, 4.65, 1.54, [], fill=BLUE_BG2, border=BLUE, border_pt=1.5, radius=0.05)
    add_box(slide, 5.25, 0.52, 7.60, 1.54, [], fill=RED_BG, border=RED, border_pt=1.5, radius=0.05)

    # Phase headers
    tb1 = add_title(slide, 0.55, 0.58, 4.45, 0.44,
                    "Phase 1: Exposure Assessment (2011–2015)\n3 Physical Exams: Serial Measured Height, Grip & 5-Chair",
                    size=9.8, color=BLUE)
    for p in tb1.text_frame.paragraphs:
        p.alignment = PP_ALIGN.CENTER

    tb2 = add_title(slide, 5.35, 0.58, 7.40, 0.44,
                    "Phase 2: Prospective Follow-up (2015–2023; Median 6.00 yr, Max 8.2 yr)\nIncident Hip Fracture (+2020 Exit), 6-Item ADL Disability, Mortality & Medically Attended Falls",
                    size=9.8, color=RED)
    for p in tb2.text_frame.paragraphs:
        p.alignment = PP_ALIGN.CENTER

    # Timeline bar + wave dots
    y_tl = 1.32
    add_line(slide, 1.05, y_tl, 11.95, y_tl, color=NAVY, width_pt=2.6)

    waves = [
        (1.05, BLUE, 0.18, "Wave 1\n2011\n(Exam 1)", False),
        (2.75, BLUE, 0.18, "Wave 2\n2013\n(Exam 2)", False),
        (4.45, BLUE, 0.23, "Wave 3\n2015\nLandmark", True),
        (7.15, RED,  0.18, "Wave 4\n2018\n(FU 1)", False),
        (9.55, RED,  0.18, "Wave 5\n2020\n(FU 2 + Exit)", False),
        (11.95, RED, 0.18, "Wave 6\n2021–2023\n(FU 3)", False),
    ]
    for wx, col, diam, lbl, is_bold in waves:
        add_dot(slide, wx, y_tl, diam, col, WHITE, 1.8)
        tb = slide.shapes.add_textbox(Inches(wx - 0.72), Inches(y_tl + 0.12), Inches(1.44), Inches(0.58))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.01)
        for idx, line in enumerate(lbl.split("\n")):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text = line
            r.font.name = "Arial"
            r.font.size = Pt(8.5)
            r.font.bold = is_bold
            r.font.color.rgb = DARK

    # ---------------- PANEL B: Participant Selection Flowchart ----------------
    add_title(slide, 0.35, 2.20, 12.6, 0.32,
              "B. Participant Selection Flowchart (CHARLS Strict Primary Cohort & Parallel Sensitivity Cohorts)", size=13.2)

    lx, lw = 0.45, 6.75
    rx, rw = 7.75, 5.10
    h_std = 0.48
    h_fin = 0.86
    ys = [2.56, 3.24, 3.92, 4.60, 5.28, 6.44]

    left_boxes = [
        [( "CHARLS 2015 Health Questionnaire & Harmonized Match (n = 20,967)", False, 9.5, DARK )],
        [( "Older adults aged ≥60 years with no recorded 2011/2013/2015 hip fracture (n = 9,340)", False, 9.5, DARK )],
        [( "≥2 valid measured heights (120–200 cm) across 2011, 2013, and 2015 (n = 7,229)", False, 9.5, DARK )],
        [( "Complete non-missing prior hip fracture history across 2011, 2013 & 2015 (n = 6,319)", False, 9.5, DARK )],
        [( "Classifiable 2015 AWGS 2019 Possible Sarcopenia status (n = 5,531)", False, 9.5, DARK )],
        [
            ("Strict Primary Geriatric Cohort (Age ≥60: n = 5,479; AWGS 2019 & ELSA-Aligned)", True, 9.4, NAVY),
            ("Incident Hip Fracture: 175 (Health: 169 + 2020 Exit: 6)  |  Model 3 complete case: 5,091 / 150 fractures", True, 8.5, DARK),
            ("All-Cause Deaths: 972  |  Incident 6-Item ADL Disability: 1,355 / 4,097  |  Falls: 986", False, 8.5, SLATE),
        ],
    ]

    for i, lines in enumerate(left_boxes):
        is_last = (i == len(left_boxes) - 1)
        add_box(slide, lx, ys[i], lw, h_fin if is_last else h_std, lines,
                fill=BLUE_BG if is_last else WHITE,
                border=BLUE if is_last else SLATE,
                border_pt=1.6 if is_last else 1.15, radius=0.08)

    # Vertical arrows between left boxes
    mid_lx = lx + lw / 2.0
    for i in range(len(ys) - 1):
        y_top = ys[i] + h_std
        y_bot = ys[i + 1]
        add_arrow(slide, mid_lx, y_top, mid_lx, y_bot, color=GRAY_LINE, width_pt=1.35)

    # Right exclusion boxes (centered vertically between left box i and i+1)
    right_excl = [
        [("Excluded (n = 11,627):", True, 8.8, DARK),
         ("• Age <60 yrs or missing (n = 11,173)  |  Recorded 2011/13/15 hip fracture (n = 454)", False, 8.3, SLATE)],
        [("Excluded (n = 2,111):", True, 8.8, DARK),
         ("• <2 valid measured heights across 2011–2015", False, 8.4, SLATE)],
        [("Excluded for strict primary cohort (n = 910):", True, 8.8, DARK),
         ("• Missing 2011/2013/2015 prior hip fracture answer (retained in Broad Cohort, n = 6,549)", False, 8.2, SLATE)],
        [("Excluded (n = 788):", True, 8.8, DARK),
         ("• Unclassifiable 2015 possible sarcopenia (+124 unable-to-stand rescued in S2a)", False, 8.3, SLATE)],
        [("Excluded (n = 52):", True, 8.8, DARK),
         ("• No 2018–2023 hip fracture response and no death record", False, 8.4, SLATE)],
    ]
    h_ex = 0.50
    for i, lines in enumerate(right_excl):
        if i < 4:
            y_mid = (ys[i] + h_std + ys[i + 1]) / 2.0
        else:
            y_mid = ys[4] + h_std + 0.34
        y_box = y_mid - h_ex / 2.0
        add_box(slide, rx, y_box, rw, h_ex, lines, fill=AMBER_BG, border=AMBER, border_pt=1.2, radius=0.08, align=PP_ALIGN.LEFT)
        add_arrow(slide, mid_lx, y_mid, rx, y_mid, color=GRAY_LINE, width_pt=1.25)

    # Bottom right parallel sensitivity cohorts box
    par_lines = [
        ("Parallel Sensitivity & Landmark Cohorts:", True, 8.8, TEAL),
        ("• Broad ≥60: n = 6,549 (201 fractures)  |  Single-Visit ≥60: n = 7,213 (210 fractures)", False, 8.0, DARK),
        ("• S2a Rescued: n = 5,603 (180 fractures)  |  All-Age ≥45 (S1d): n = 9,248  |  2013 S7: 4,339", False, 7.8, DARK),
    ]
    add_box(slide, rx, ys[-1], rw, h_fin, par_lines, fill=TEAL_BG, border=TEAL, border_pt=1.4, radius=0.08, align=PP_ALIGN.LEFT)


def build_slide2_dual_cohort(prs: Presentation):
    """Bonus Slide 2: Complete China (CHARLS) + UK (ELSA) Dual-Cohort Figure 1 (100% Editable)."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    # ---------------- PANEL A: Synchronized Cross-National Landmark Timelines ----------------
    add_title(slide, 0.35, 0.16, 12.6, 0.32,
              "A. Synchronized Two-Stage Landmark Prospective Design Across China (CHARLS) and the UK (ELSA)", size=13.0)

    # Row 1: China CHARLS
    add_box(slide, 0.40, 0.52, 5.15, 0.96, [], fill=BLUE_BG2, border=BLUE, border_pt=1.35, radius=0.06)
    add_box(slide, 5.65, 0.52, 7.25, 0.96, [], fill=RED_BG, border=RED, border_pt=1.35, radius=0.06)
    add_title(slide, 0.48, 0.55, 5.00, 0.25, "China Discovery — CHARLS Exposure (2011–2015, 4-yr HL + AWGS 2019)", size=8.6, color=BLUE)
    add_title(slide, 5.75, 0.55, 7.05, 0.25, "Prospective Follow-up (2015–2023; Median 6.00 yr; Waves 4–6 + 2020 Exit)", size=8.6, color=RED)
    y1 = 1.00
    add_line(slide, 0.95, y1, 12.25, y1, color=NAVY, width_pt=2.1)
    for wx, col, diam, lbl, bld in [
        (0.95, BLUE, 0.15, "W1 (2011)", False),
        (2.85, BLUE, 0.15, "W2 (2013)", False),
        (4.80, BLUE, 0.20, "W3 (2015) Landmark", True),
        (7.35, RED,  0.15, "W4 (2018)", False),
        (9.80, RED,  0.15, "W5 (2020 + Exit)", False),
        (12.25, RED, 0.15, "W6 (2021–2023)", False),
    ]:
        add_dot(slide, wx, y1, diam, col, WHITE, 1.4)
        tb = slide.shapes.add_textbox(Inches(wx - 0.72), Inches(y1 + 0.11), Inches(1.44), Inches(0.26))
        p = tb.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = lbl; r.font.name = "Arial"; r.font.size = Pt(7.8); r.font.bold = bld; r.font.color.rgb = DARK

    # Row 2: UK ELSA
    add_box(slide, 0.40, 1.56, 5.15, 0.96, [], fill=TEAL_BG, border=TEAL, border_pt=1.35, radius=0.06)
    add_box(slide, 5.65, 1.56, 7.25, 0.96, [], fill=AMBER_BG, border=AMBER, border_pt=1.35, radius=0.06)
    add_title(slide, 0.48, 1.59, 5.00, 0.25, "UK External Validation — ELSA Exposure (2004–2008, 4-yr HL + EWGSOP2)", size=8.6, color=TEAL)
    add_title(slide, 5.75, 1.59, 7.05, 0.25, "Prospective Follow-up From Exposure Completion (2008–2024; Median 10.00 yr; W5–W11)", size=8.5, color=AMBER)
    y2 = 2.04
    add_line(slide, 1.25, y2, 12.25, y2, color=SLATE, width_pt=2.1)
    for wx, col, diam, lbl, bld in [
        (1.25, TEAL,  0.16, "W2 Nurse (2004–05)", False),
        (4.55, TEAL,  0.20, "W4 Landmark (2008–09)", True),
        (6.65, AMBER, 0.14, "W5–W6 (ONS)", False),
        (8.60, AMBER, 0.14, "W7–W8", False),
        (10.45, AMBER, 0.14, "W9–W10", False),
        (12.25, AMBER, 0.16, "W11 (2023–24)", True),
    ]:
        add_dot(slide, wx, y2, diam, col, WHITE, 1.4)
        tb = slide.shapes.add_textbox(Inches(wx - 0.78), Inches(y2 + 0.11), Inches(1.56), Inches(0.26))
        p = tb.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = lbl; r.font.name = "Arial"; r.font.size = Pt(7.8); r.font.bold = bld; r.font.color.rgb = DARK

    # ---------------- PANEL B (Left): China CHARLS Flowchart ----------------
    add_title(slide, 0.35, 2.62, 6.2, 0.28, "B. China Discovery Cohort — CHARLS (Age ≥60, 2011–2023)", size=11.8, color=BLUE)
    c_steps = [
        ("CHARLS 2015 Health & Harmonized Match (n = 20,967)", "Excluded: Age <60 or missing (11,173); Prior hip fracture (454)"),
        ("Aged ≥60 yrs, No Prior Hip Fracture (n = 9,340)", "Excluded: <2 valid measured heights (2,111)"),
        ("≥2 Valid Measured Heights 2011–2015 (n = 7,229)", "Excluded: Missing prior fracture history (910)"),
        ("Complete Prior Hip Fracture History (n = 6,319)", "Excluded: Missing PS (788); No follow-up (52)"),
    ]
    ys_s2 = [2.98, 3.80, 4.62, 5.44]
    y_fin_s2 = 6.46
    h_s2 = 0.50
    h_fin_s2 = 0.64
    cx_l, cw_l = 0.40, 3.55
    cx_r, cw_r = 4.15, 2.35
    for idx, (ltxt, rtxt) in enumerate(c_steps):
        y0 = ys_s2[idx]
        y_next = ys_s2[idx + 1] if idx < 3 else y_fin_s2
        add_box(slide, cx_l, y0, cw_l, h_s2, [(ltxt, False, 8.2, DARK)], fill=WHITE, border=SLATE, border_pt=1.0)
        add_arrow(slide, cx_l + cw_l / 2, y0 + h_s2, cx_l + cw_l / 2, y_next, color=GRAY_LINE, width_pt=1.15)
        y_mid = (y0 + h_s2 + y_next) / 2.0
        add_box(slide, cx_r, y_mid - 0.24, cw_r, 0.48, [(rtxt, False, 7.3, SLATE)], fill=AMBER_BG, border=AMBER, border_pt=1.0, align=PP_ALIGN.LEFT)
        add_arrow(slide, cx_l + cw_l / 2, y_mid, cx_r, y_mid, color=GRAY_LINE, width_pt=1.05)

    add_box(slide, cx_l, y_fin_s2, 6.10, h_fin_s2, [
        ("CHARLS Primary Older-Adult Cohort (Age ≥60): n = 5,479 (Median follow-up 6.00 yr)", True, 9.0, NAVY),
    ], fill=BLUE_BG, border=BLUE, border_pt=1.6, radius=0.07)

    # ---------------- PANEL C (Right): UK ELSA Flowchart ----------------
    add_title(slide, 6.80, 2.62, 6.2, 0.28, "C. UK External Validation Cohort — ELSA (Age ≥60, 2004–2024)", size=11.8, color=TEAL)
    e_steps = [
        ("ELSA Wave 4 Interviewed Cohort (n = 11,050)", "Excluded: Age <60 yrs (3,729); Prior hip fracture (146)"),
        ("Aged ≥60 yrs, No Prior Hip Fracture (n = 7,175)", "Excluded: <2 valid nurse heights W2/W4 (3,120)"),
        ("≥2 Valid Nurse Heights W2→W4 (n = 4,055)", "Excluded: Missing W4 EWGSOP2 status (47)"),
        ("Classifiable W4 Possible Sarcopenia (n = 4,008)", "Excluded: No post-exposure follow-up (129)"),
    ]
    ex_l, ew_l = 6.85, 3.50
    ex_r, ew_r = 10.55, 2.35
    for idx, (ltxt, rtxt) in enumerate(e_steps):
        y0 = ys_s2[idx]
        y_next = ys_s2[idx + 1] if idx < 3 else y_fin_s2
        add_box(slide, ex_l, y0, ew_l, h_s2, [(ltxt, False, 8.2, DARK)], fill=WHITE, border=SLATE, border_pt=1.0)
        add_arrow(slide, ex_l + ew_l / 2, y0 + h_s2, ex_l + ew_l / 2, y_next, color=GRAY_LINE, width_pt=1.15)
        y_mid = (y0 + h_s2 + y_next) / 2.0
        add_box(slide, ex_r, y_mid - 0.24, ew_r, 0.48, [(rtxt, False, 7.3, SLATE)], fill=AMBER_BG, border=AMBER, border_pt=1.0, align=PP_ALIGN.LEFT)
        add_arrow(slide, ex_l + ew_l / 2, y_mid, ex_r, y_mid, color=GRAY_LINE, width_pt=1.05)

    add_box(slide, ex_l, y_fin_s2, 6.05, h_fin_s2, [
        ("ELSA Primary W4 External Validation Cohort: n = 3,879 (Median follow-up 10.00 yr)", True, 9.0, TEAL),
    ], fill=TEAL_BG, border=TEAL, border_pt=1.6, radius=0.07)


def render_dual_cohort_figure1_png_pdf():
    """Render exact 600-DPI PNG + vector PDF matching the Dual-Cohort Slide (China CHARLS + UK ELSA)."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    W, H = 13.333, 7.5
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    def y_m(y_top, h=0.0):
        return H - y_top - h

    def rbox(left, top, w, h, fc, ec, lw=1.2, r=0.07):
        p = mpatches.FancyBboxPatch(
            (left, y_m(top, h)), w, h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
        )
        ax.add_patch(p)

    def mtext(x, y_top, txt, size=9.0, bold=False, color="#0F172A", ha="left", va="top", z=5):
        ax.text(x, H - y_top, txt, fontsize=size, fontweight=("bold" if bold else "normal"),
                color=color, ha=ha, va=va, zorder=z, linespacing=1.22)

    def marrow(x1, y1_t, x2, y2_t, color="#475569", lw=1.15):
        ax.annotate(
            "", xy=(x2, H - y2_t), xytext=(x1, H - y1_t),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=11, shrinkA=0, shrinkB=0),
            zorder=4
        )

    def box_with_text(left, top, w, h, txt, fc="#FFFFFF", ec="#334155", lw=1.05,
                      size=8.3, bold=False, color="#0F172A", ha="center", r=0.07):
        rbox(left, top, w, h, fc, ec, lw=lw, r=r)
        if ha == "center":
            tx = left + w / 2.0
        else:
            tx = left + 0.09
        ax.text(tx, y_m(top, h) + h / 2.0, txt, fontsize=size,
                fontweight=("bold" if bold else "normal"),
                color=color, ha=ha, va="center", zorder=5, linespacing=1.20)

    # ---------------- PANEL A: Synchronized Cross-National Landmark Timelines ----------------
    mtext(0.35, 0.16, "A. Synchronized Two-Stage Landmark Prospective Design Across China (CHARLS) and the UK (ELSA)",
          size=13.0, bold=True, color="#0F172A")

    # Row 1: China CHARLS
    rbox(0.40, 0.52, 5.15, 0.96, "#F3F8FC", "#2B5C8F", lw=1.35, r=0.06)
    rbox(5.65, 0.52, 7.25, 0.96, "#FDF2F2", "#B92B27", lw=1.35, r=0.06)
    mtext(0.50, 0.58, "China Discovery — CHARLS Exposure (2011–2015, 4-yr HL + AWGS 2019)", size=8.6, bold=True, color="#2B5C8F")
    mtext(5.77, 0.58, "Prospective Follow-up (2015–2023; Median 6.00 yr; Waves 4–6 + 2020 Exit)", size=8.6, bold=True, color="#B92B27")
    y1 = 1.00
    ax.plot([0.95, 12.25], [H - y1, H - y1], color="#1E3A5F", lw=2.1, zorder=3)
    for wx, col, ms, lbl, bld in [
        (0.95, "#2B5C8F", 8.5, "W1 (2011)", False),
        (2.85, "#2B5C8F", 8.5, "W2 (2013)", False),
        (4.80, "#2B5C8F", 11.2, "W3 (2015) Landmark", True),
        (7.35, "#B92B27", 8.5, "W4 (2018)", False),
        (9.80, "#B92B27", 8.5, "W5 (2020 + Exit)", False),
        (12.25, "#B92B27", 8.5, "W6 (2021–2023)", False),
    ]:
        ax.plot([wx], [H - y1], marker="o", markersize=ms, markerfacecolor=col,
                markeredgecolor="white", markeredgewidth=1.4, zorder=4)
        mtext(wx, y1 + 0.14, lbl, size=7.9, bold=bld, color="#0F172A", ha="center", va="top")

    # Row 2: UK ELSA
    rbox(0.40, 1.56, 5.15, 0.96, "#ECFAF5", "#0D8A6A", lw=1.35, r=0.06)
    rbox(5.65, 1.56, 7.25, 0.96, "#FFF9EB", "#C98212", lw=1.35, r=0.06)
    mtext(0.50, 1.62, "UK External Validation — ELSA Exposure (2004–2008, 4-yr HL + EWGSOP2)", size=8.6, bold=True, color="#0D8A6A")
    mtext(5.77, 1.62, "Prospective Follow-up From Exposure Completion (2008–2024; Median 10.00 yr; W5–W11)", size=8.5, bold=True, color="#C98212")
    y2 = 2.04
    ax.plot([1.25, 12.25], [H - y2, H - y2], color="#334155", lw=2.1, zorder=3)
    for wx, col, ms, lbl, bld in [
        (1.25, "#0D8A6A", 8.8, "W2 Nurse (2004–05)", False),
        (4.55, "#0D8A6A", 11.2, "W4 Landmark (2008–09)", True),
        (6.65, "#C98212", 8.2, "W5–W6 (ONS)", False),
        (8.60, "#C98212", 8.2, "W7–W8", False),
        (10.45, "#C98212", 8.2, "W9–W10", False),
        (12.25, "#C98212", 9.0, "W11 (2023–24)", True),
    ]:
        ax.plot([wx], [H - y2], marker="o", markersize=ms, markerfacecolor=col,
                markeredgecolor="white", markeredgewidth=1.4, zorder=4)
        mtext(wx, y2 + 0.14, lbl, size=7.9, bold=bld, color="#0F172A", ha="center", va="top")

    # ---------------- PANEL B (Left): China CHARLS Flowchart ----------------
    mtext(0.35, 2.66, "B. China Discovery Cohort — CHARLS (Age ≥60, 2011–2023)", size=11.6, bold=True, color="#2B5C8F")
    c_steps = [
        ("CHARLS 2015 Health & Harmonized Match (n = 20,967)", "Excluded: Age <60 or missing (11,173);\nPrior hip fracture (454)"),
        ("Aged ≥60 yrs, No Prior Hip Fracture (n = 9,340)", "Excluded: <2 valid measured heights (2,111)"),
        ("≥2 Valid Measured Heights 2011–2015 (n = 7,229)", "Excluded: Missing prior fracture history (910)"),
        ("Complete Prior Hip Fracture History (n = 6,319)", "Excluded: Missing PS (788); No follow-up (52)"),
    ]
    ys_s2 = [2.98, 3.80, 4.62, 5.44]
    y_fin_s2 = 6.46
    h_s2 = 0.50
    h_fin_s2 = 0.64
    cx_l, cw_l = 0.40, 3.55
    cx_r, cw_r = 4.15, 2.35
    for idx, (ltxt, rtxt) in enumerate(c_steps):
        y0 = ys_s2[idx]
        y_next = ys_s2[idx + 1] if idx < 3 else y_fin_s2
        box_with_text(cx_l, y0, cw_l, h_s2, ltxt, fc="#FFFFFF", ec="#334155", lw=1.0, size=8.2)
        marrow(cx_l + cw_l / 2, y0 + h_s2, cx_l + cw_l / 2, y_next, lw=1.15)
        y_mid = (y0 + h_s2 + y_next) / 2.0
        box_with_text(cx_r, y_mid - 0.24, cw_r, 0.48, rtxt, fc="#FFF9EB", ec="#C98212", lw=1.0,
                      size=7.3, color="#334155", ha="left")
        marrow(cx_l + cw_l / 2, y_mid, cx_r, y_mid, lw=1.05)

    box_with_text(cx_l, y_fin_s2, 6.10, h_fin_s2,
                  "CHARLS Primary Older-Adult Cohort (Age ≥60): n = 5,479 (Median follow-up 6.00 yr)",
                  fc="#EBF3FA", ec="#2B5C8F", lw=1.6, size=9.1, bold=True, color="#1E3A5F", r=0.07)

    # ---------------- PANEL C (Right): UK ELSA Flowchart ----------------
    mtext(6.80, 2.66, "C. UK External Validation Cohort — ELSA (Age ≥60, 2004–2024)", size=11.6, bold=True, color="#0D8A6A")
    e_steps = [
        ("ELSA Wave 4 Interviewed Cohort (n = 11,050)", "Excluded: Age <60 yrs (3,729);\nPrior hip fracture (146)"),
        ("Aged ≥60 yrs, No Prior Hip Fracture (n = 7,175)", "Excluded: <2 valid nurse heights W2/W4 (3,120)"),
        ("≥2 Valid Nurse Heights W2→W4 (n = 4,055)", "Excluded: Missing W4 EWGSOP2 status (47)"),
        ("Classifiable W4 Possible Sarcopenia (n = 4,008)", "Excluded: No post-exposure follow-up (129)"),
    ]
    ex_l, ew_l = 6.85, 3.50
    ex_r, ew_r = 10.55, 2.35
    for idx, (ltxt, rtxt) in enumerate(e_steps):
        y0 = ys_s2[idx]
        y_next = ys_s2[idx + 1] if idx < 3 else y_fin_s2
        box_with_text(ex_l, y0, ew_l, h_s2, ltxt, fc="#FFFFFF", ec="#334155", lw=1.0, size=8.2)
        marrow(ex_l + ew_l / 2, y0 + h_s2, ex_l + ew_l / 2, y_next, lw=1.15)
        y_mid = (y0 + h_s2 + y_next) / 2.0
        box_with_text(ex_r, y_mid - 0.24, ew_r, 0.48, rtxt, fc="#FFF9EB", ec="#C98212", lw=1.0,
                      size=7.3, color="#334155", ha="left")
        marrow(ex_l + ew_l / 2, y_mid, ex_r, y_mid, lw=1.05)

    box_with_text(ex_l, y_fin_s2, 6.05, h_fin_s2,
                  "ELSA Primary W4 External Validation Cohort: n = 3,879 (Median follow-up 10.00 yr)",
                  fc="#ECFAF5", ec="#0D8A6A", lw=1.6, size=9.1, bold=True, color="#0D8A6A", r=0.07)

    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig.savefig(OUT_PNG, dpi=600)
    fig.savefig(OUT_PDF)
    plt.close(fig)
    print(f"Saved Dual-Cohort Figure 1 PNG (600 DPI): {OUT_PNG}")
    print(f"Saved Dual-Cohort Figure 1 PDF (vector):  {OUT_PDF}")


def main():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    # Slide 1: Dual-Cohort China (CHARLS) + UK (ELSA) Figure 1 (primary manuscript figure)
    build_slide2_dual_cohort(prs)
    # Slide 2: CHARLS-only archive reference
    build_slide1_charls(prs)
    os.makedirs(os.path.dirname(OUT_PPTX), exist_ok=True)
    prs.save(OUT_PPTX)
    print(f"Saved editable vector PPTX: {OUT_PPTX}")
    print(f"Slides: {len(prs.slides)} | Slide 1 (Dual-Cohort) shapes: {len(prs.slides[0].shapes)} | Slide 2 (Archive) shapes: {len(prs.slides[1].shapes)}")
    render_dual_cohort_figure1_png_pdf()


if __name__ == "__main__":
    main()
