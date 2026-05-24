"""Generate deck.pptx for the NTT DATA capability validation submission.

16-slide widescreen executive deck. Theme: navy + white + teal accent.
"""

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

# ---------- Theme ----------
NAVY = RGBColor(0x0B, 0x2A, 0x4A)
TEAL = RGBColor(0x14, 0xB8, 0xA6)
LIGHT = RGBColor(0xF5, 0xF7, 0xFA)
GREY = RGBColor(0x6B, 0x72, 0x80)
DARK = RGBColor(0x1F, 0x29, 0x37)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ACCENT_BG = RGBColor(0xE6, 0xF7, 0xF5)

# ---------- Setup ----------
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
SLIDE_W, SLIDE_H = prs.slide_width, prs.slide_height

BLANK = prs.slide_layouts[6]

DECK_TITLE = "Enterprise Multi-Agent RAG for AML Investigation"
AUTHOR = "Siva  |  NTT DATA — Data & GenAI Capability Validation"

# ---------- Helpers ----------
def add_rect(slide, x, y, w, h, fill, line=None):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = line if line else fill
    return shape

def add_text(slide, x, y, w, h, text, size=14, bold=False, color=DARK,
             align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, font="Calibri"):
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Emu(0)
    tf.margin_right = Emu(0)
    tf.margin_top = Emu(0)
    tf.margin_bottom = Emu(0)
    lines = text.split("\n") if isinstance(text, str) else text
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        run = p.add_run()
        run.text = line
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
        run.font.name = font
    return box

def add_bullets(slide, x, y, w, h, bullets, size=16, color=DARK):
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Emu(0)
    for i, b in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(6)
        run = p.add_run()
        run.text = "•  " + b
        run.font.size = Pt(size)
        run.font.color.rgb = color
        run.font.name = "Calibri"
    return box

def add_header(slide, slide_num, title, track=None):
    # Top navy bar
    add_rect(slide, 0, 0, SLIDE_W, Inches(0.9), NAVY)
    # Title text
    add_text(slide, Inches(0.5), Inches(0.18), Inches(11), Inches(0.55),
             title, size=24, bold=True, color=WHITE)
    # Track tag (right)
    if track:
        tag_w = Inches(1.6)
        tag = add_rect(slide, SLIDE_W - tag_w - Inches(0.4), Inches(0.25),
                       tag_w, Inches(0.4), TEAL)
        add_text(slide, SLIDE_W - tag_w - Inches(0.4), Inches(0.28),
                 tag_w, Inches(0.4), track, size=11, bold=True,
                 color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

def add_footer(slide, n):
    add_text(slide, Inches(0.4), SLIDE_H - Inches(0.35), Inches(10), Inches(0.3),
             f"{DECK_TITLE}  |  {AUTHOR}",
             size=9, color=GREY)
    add_text(slide, SLIDE_W - Inches(0.8), SLIDE_H - Inches(0.35),
             Inches(0.4), Inches(0.3),
             str(n), size=9, color=GREY, align=PP_ALIGN.RIGHT)

def add_table(slide, x, y, w, h, data, header_fill=NAVY, header_color=WHITE,
              body_size=10, header_size=11, col_widths=None):
    rows, cols = len(data), len(data[0])
    table = slide.shapes.add_table(rows, cols, x, y, w, h).table
    if col_widths:
        for i, cw in enumerate(col_widths):
            table.columns[i].width = cw
    for r, row in enumerate(data):
        for c, val in enumerate(row):
            cell = table.cell(r, c)
            cell.text = ""
            tf = cell.text_frame
            tf.margin_left = Emu(60000)
            tf.margin_right = Emu(60000)
            tf.margin_top = Emu(30000)
            tf.margin_bottom = Emu(30000)
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            run = p.add_run()
            run.text = str(val)
            if r == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = header_fill
                run.font.bold = True
                run.font.color.rgb = header_color
                run.font.size = Pt(header_size)
            else:
                cell.fill.solid()
                cell.fill.fore_color.rgb = WHITE if r % 2 == 1 else LIGHT
                run.font.color.rgb = DARK
                run.font.size = Pt(body_size)
            run.font.name = "Calibri"
    return table

def set_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text

# ============================================================
# Slide 1 — Title
# ============================================================
s = prs.slides.add_slide(BLANK)
add_rect(s, 0, 0, SLIDE_W, SLIDE_H, NAVY)
add_rect(s, 0, Inches(3.0), SLIDE_W, Inches(0.08), TEAL)
add_text(s, Inches(0.8), Inches(2.0), Inches(12), Inches(1.2),
         DECK_TITLE, size=42, bold=True, color=WHITE)
add_text(s, Inches(0.8), Inches(3.2), Inches(12), Inches(0.6),
         "Capability validation across Architecture, Build, and Operate layers",
         size=20, color=LIGHT)
add_text(s, Inches(0.8), Inches(4.2), Inches(12), Inches(0.4),
         "Anchor use case: Transaction Monitoring (TM) alert investigation  |  BFSI · Regulated",
         size=14, color=TEAL, bold=True)
add_text(s, Inches(0.8), SLIDE_H - Inches(0.8), Inches(12), Inches(0.4),
         AUTHOR, size=12, color=LIGHT)
set_notes(s, "Open with: this is a capability validation, not theoretical. "
            "Anchor use case AML — regulated, multi-modal, naturally exercises all 7 tracks.")

# ============================================================
# Slide 2 — Business Context
# ============================================================
s = prs.slides.add_slide(BLANK)
add_header(s, 2, "Business Context & Problem")
add_text(s, Inches(0.5), Inches(1.1), Inches(12), Inches(0.5),
         "AML investigation is high-volume, high-cost, and regulator-facing.",
         size=18, bold=True, color=NAVY)

add_bullets(s, Inches(0.5), Inches(1.9), Inches(8), Inches(4),
            ["~90–95% of TM alerts are false positives — analyst time is the dominant cost",
             "Average investigation: 4–7 minutes of analyst tool-switching + narrative writing",
             "Every disposition is regulator-facing: must be cited, audited, reproducible",
             "Pure LLM automation fails compliance bar; pure rules miss novel typologies"],
            size=15)

# Outcome callout (teal box, right)
add_rect(s, Inches(9), Inches(1.9), Inches(3.8), Inches(2.5), ACCENT_BG, line=TEAL)
add_text(s, Inches(9.2), Inches(2.05), Inches(3.5), Inches(0.4),
         "Target outcome", size=12, bold=True, color=TEAL)
add_text(s, Inches(9.2), Inches(2.55), Inches(3.5), Inches(1.8),
         "Reduce analyst time per alert by\n60–70%\nwhile preserving full auditability",
         size=16, bold=True, color=NAVY)

# Funnel
funnel_y = Inches(5.2)
labels = ["Alerts", "Triaged", "Investigated", "Disposed"]
widths = [Inches(3.0), Inches(2.4), Inches(1.8), Inches(1.2)]
x = Inches(1.0)
for lbl, w in zip(labels, widths):
    add_rect(s, x, funnel_y, w, Inches(0.7), TEAL)
    add_text(s, x, funnel_y + Inches(0.15), w, Inches(0.4),
             lbl, size=11, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    x += w + Inches(0.15)
add_text(s, Inches(1.0), funnel_y + Inches(0.85), Inches(10), Inches(0.3),
         "~90–95% drop-off at FP stage",
         size=11, color=GREY)

add_footer(s, 2)
set_notes(s, "Frame as reduce analyst time, not replace analyst. Removal is v3+ "
            "with regulator engagement, not an engineering call.")

# ============================================================
# Slide 3 — Solution at a Glance
# ============================================================
s = prs.slides.add_slide(BLANK)
add_header(s, 3, "Solution at a Glance")
add_text(s, Inches(0.5), Inches(1.1), Inches(12), Inches(0.5),
         "A regulated-grade multi-agent RAG platform on a lakehouse foundation.",
         size=18, bold=True, color=NAVY)

pillars = [
    ("Multi-agent core", "Router → Retriever → Reasoner → Validator with deterministic supervisor"),
    ("Grounded RAG", "Hybrid vector + keyword retrieval over policy, regulations, prior cases"),
    ("Lakehouse data plane", "Delta tables, PySpark ETL, Unity Catalog lineage & governance"),
    ("Production-grade ops", "MLflow versioning, audit trail, RBAC, observability dashboards"),
]
col_w = Inches(2.9)
col_h = Inches(3.5)
gap = Inches(0.2)
start_x = Inches(0.5)
y = Inches(2.2)
for i, (title, body) in enumerate(pillars):
    x = start_x + i * (col_w + gap)
    add_rect(s, x, y, col_w, col_h, LIGHT, line=NAVY)
    add_rect(s, x, y, col_w, Inches(0.5), NAVY)
    add_text(s, x, y + Inches(0.08), col_w, Inches(0.4),
             f"  {i+1}.  {title}", size=14, bold=True, color=WHITE)
    add_text(s, x + Inches(0.2), y + Inches(0.7), col_w - Inches(0.4),
             col_h - Inches(0.8), body, size=12, color=DARK)

add_footer(s, 3)
set_notes(s, "The four pillars map directly to the NTT track buckets. "
            "Each gets its own slide downstream.")

# ============================================================
# Slide 4 — HLD Architecture
# ============================================================
s = prs.slides.add_slide(BLANK)
add_header(s, 4, "HLD — System Architecture")

layers = [
    ("INGESTION",
     "MVP: batch + scheduled micro-batch (Auto Loader, hourly)  |  v2: streaming (Kafka → Delta)\n"
     "Sources: Policy PDFs · Regulations · Sanctions lists · KYC docs · Alerts",
     RGBColor(0xE0, 0xF2, 0xFE)),
    ("LAKEHOUSE — Databricks + Delta (Unity Catalog)",
     "Bronze (raw) → Silver (cleansed) → Gold (curated for AI)\n"
     "Tables: docs · chunks · embeddings · cases · audit_ledger · token_usage",
     RGBColor(0xDB, 0xEA, 0xFE)),
    ("RAG INDEX",
     "Chunked · BGE-large-en (1024-dim) · Hybrid index (FAISS / pgvector + BM25)",
     RGBColor(0xC7, 0xD2, 0xFE)),
    ("MULTI-AGENT ORCHESTRATOR  (deterministic controller · MCP tool surface)",
     "Router → Retriever → Reasoner → Validator → Disposition\n"
     "Guardrails wrap every stage · Immutable Delta audit ledger underneath",
     RGBColor(0xDD, 0xD6, 0xFE)),
    ("SERVING & OBSERVABILITY",
     "FastAPI · MLflow · Prompt registry · Cost tracker · Power BI dashboards",
     RGBColor(0xE9, 0xD5, 0xFF)),
]
y = Inches(1.1)
h = Inches(1.05)
gap = Inches(0.1)
for title, body, fill in layers:
    add_rect(s, Inches(0.5), y, Inches(12.3), h, fill, line=NAVY)
    add_text(s, Inches(0.7), y + Inches(0.08), Inches(11.9), Inches(0.35),
             title, size=13, bold=True, color=NAVY)
    add_text(s, Inches(0.7), y + Inches(0.42), Inches(11.9), Inches(0.6),
             body, size=10, color=DARK)
    y += h + gap

add_footer(s, 4)
set_notes(s, "Top-down: data lands, gets refined, gets indexed, gets reasoned over, gets observed. "
            "Five layers, one diagram.")

# ============================================================
# Slide 5 — LLD Multi-Agent Design
# ============================================================
s = prs.slides.add_slide(BLANK)
add_header(s, 5, "LLD — Multi-Agent Design", track="Track 1")
add_text(s, Inches(0.5), Inches(1.0), Inches(12), Inches(0.4),
         "Four agents, one deterministic controller, full audit trail.",
         size=14, bold=True, color=NAVY)

# Agent contracts
add_text(s, Inches(0.5), Inches(1.5), Inches(6), Inches(0.3),
         "Agent contracts", size=11, bold=True, color=TEAL)
agent_tbl = [
    ["Agent", "Tools", "Output"],
    ["Router", "Classifier prompt", "plan_id (typology)"],
    ["Retriever", "Hybrid search, KYC, txn graph", "Ranked evidence + citations"],
    ["Reasoner", "Reasoning prompt", "Draft narrative + disposition"],
    ["Validator", "Citation/schema/policy gate", "Pass/Fail + reasons"],
]
add_table(s, Inches(0.5), Inches(1.85), Inches(6.2), Inches(2.2),
          agent_tbl, body_size=9, header_size=10)

# MCP surface
add_text(s, Inches(7.0), Inches(1.5), Inches(6), Inches(0.3),
         "MCP servers (concrete contracts)", size=11, bold=True, color=TEAL)
mcp_tbl = [
    ["Server", "Tool", "Swap rationale"],
    ["evidence-mcp", "search_policy(...)", "Swappable retriever"],
    ["kyc-mcp", "lookup_customer(...)", "RBAC scope via MCP"],
    ["graph-mcp", "traverse_counterparties(...)", "Bounded server-side"],
    ["sanctions-mcp", "screen(name, dob, country)", "LexisNexis ↔ Refinitiv"],
]
add_table(s, Inches(7.0), Inches(1.85), Inches(5.8), Inches(2.2),
          mcp_tbl, body_size=9, header_size=10)

# A2A box
add_rect(s, Inches(0.5), Inches(4.3), Inches(12.3), Inches(1.0), ACCENT_BG, line=TEAL)
add_text(s, Inches(0.7), Inches(4.4), Inches(12), Inches(0.3),
         "A2A use — narrow + audited", size=11, bold=True, color=TEAL)
add_text(s, Inches(0.7), Inches(4.7), Inches(12), Inches(0.6),
         "Validator → Reasoner: re_draft_request{reasons[], evidence_subset[]}  ·  bounded retry (max 2)  ·  "
         "every hop logged to audit ledger. No free-form agent-to-agent talk; allowlisted edges only.",
         size=10, color=DARK)

# Trade-off quote
add_rect(s, Inches(0.5), Inches(5.5), Inches(12.3), Inches(1.3), NAVY)
add_text(s, Inches(0.7), Inches(5.6), Inches(12), Inches(0.3),
         "Honest trade-off", size=11, bold=True, color=TEAL)
add_text(s, Inches(0.7), Inches(5.9), Inches(12), Inches(0.8),
         '"Pure multi-agent autonomy costs auditability — regulated domains can\'t pay it. '
         'Multi-agent for parallelizable specialization and swappability via MCP, '
         'but controller stays deterministic and A2A graph stays narrow. Decision authority in one place."',
         size=11, color=WHITE)

add_footer(s, 5)
set_notes(s, "This slide is the senior-engineer differentiator. The trade-off framing "
            "matters — be ready to defend it in Q&A.")

# ============================================================
# Slide 6 — Demo: One Alert, End-to-End
# ============================================================
s = prs.slides.add_slide(BLANK)
add_header(s, 6, "Demo — One Alert, End-to-End")
add_text(s, Inches(0.5), Inches(1.0), Inches(12), Inches(0.4),
         "A real investigation in 90 seconds, narrated.",
         size=14, bold=True, color=NAVY)

# Scenario box
add_rect(s, Inches(0.5), Inches(1.5), Inches(12.3), Inches(0.95), ACCENT_BG, line=TEAL)
add_text(s, Inches(0.7), Inches(1.6), Inches(12), Inches(0.3),
         "Scenario", size=11, bold=True, color=TEAL)
add_text(s, Inches(0.7), Inches(1.9), Inches(12), Inches(0.6),
         "Alert TM-2025-04891 fires at 09:23:14 — rapid sub-threshold cash deposits across 3 branches "
         "by customer C-77231. Detection risk score 0.71. Typology hypothesis: structuring.",
         size=11, color=DARK)

# Trace table
trace = [
    ["t+", "Agent", "Action", "Output"],
    ["0.0s", "Router", "Classifies typology → loads plan_id=structuring_v3", "Plan with 6 evidence tasks"],
    ["0.4s", "Retriever", "Parallel MCP calls: policy, KYC, counterparty graph, sanctions", "4 evidence items + citations"],
    ["3.2s", "Reasoner", "Synthesizes evidence → draft narrative + draft disposition", "Narrative w/ 7 inline citations"],
    ["4.8s", "Validator", "Citation check (7/7 trace) · schema OK · policy gate pass", "Pass"],
    ["5.0s", "Orchestrator", "Writes immutable audit record · surfaces to analyst", "UI render"],
    ["+85s", "Analyst", "Reads draft + evidence · accepts disposition", "Closed"],
]
add_table(s, Inches(0.5), Inches(2.6), Inches(12.3), Inches(3.3),
          trace, body_size=10, header_size=11,
          col_widths=[Inches(0.9), Inches(1.6), Inches(6.0), Inches(3.8)])

# Result + failure variant
add_rect(s, Inches(0.5), Inches(6.05), Inches(6.0), Inches(0.95), TEAL)
add_text(s, Inches(0.7), Inches(6.15), Inches(5.6), Inches(0.3),
         "Result", size=11, bold=True, color=WHITE)
add_text(s, Inches(0.7), Inches(6.45), Inches(5.6), Inches(0.5),
         "~90s analyst-facing time vs 4–7 min baseline  ·  citation rate 100%  ·  validator pass",
         size=10, color=WHITE)

add_rect(s, Inches(6.8), Inches(6.05), Inches(6.0), Inches(0.95), LIGHT, line=GREY)
add_text(s, Inches(7.0), Inches(6.15), Inches(5.6), Inches(0.3),
         "Failure variant", size=11, bold=True, color=GREY)
add_text(s, Inches(7.0), Inches(6.45), Inches(5.6), Inches(0.5),
         "Validator fails citation check → A2A re-draft (max 2) → human-only fallback (audit-logged)",
         size=10, color=DARK)

add_footer(s, 6)
set_notes(s, "This is the slide the exec will remember. Land the 90s vs 4-7min number cleanly.")

# ============================================================
# Slide 7 — RAG Pipeline
# ============================================================
s = prs.slides.add_slide(BLANK)
add_header(s, 7, "RAG Pipeline", track="Track 2")
add_text(s, Inches(0.5), Inches(1.0), Inches(12), Inches(0.4),
         "Retrieval quality is the ceiling on answer quality — so we measured everything.",
         size=14, bold=True, color=NAVY)

# Pipeline flow
stages = ["Doc", "Chunk\n(4 strategies)", "Embed\nBGE-1024", "Hybrid Index\n(vector+BM25)",
          "Retrieve\nTop-K", "Re-rank\n(cross-enc)", "Prompt", "LLM", "Citation\ncheck"]
sx, sy = Inches(0.5), Inches(1.65)
sw, sh = Inches(1.35), Inches(0.8)
gap = Inches(0.07)
for i, st in enumerate(stages):
    x = sx + i * (sw + gap)
    add_rect(s, x, sy, sw, sh, NAVY)
    add_text(s, x, sy + Inches(0.12), sw, Inches(0.6),
             st, size=9, bold=True, color=WHITE,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

# Tuning
add_text(s, Inches(0.5), Inches(2.8), Inches(6), Inches(0.3),
         "Tuning approach", size=11, bold=True, color=TEAL)
add_bullets(s, Inches(0.5), Inches(3.1), Inches(6), Inches(1.5),
            ["Grid search: 24 runs (chunk × size × k × LLM)",
             "Bayesian (Hyperopt): 10 trials, focuses on promising regions",
             "Mandatory citation per claim (validator-enforced)",
             "I-don't-know fallback when retrieval confidence below threshold"],
            size=11)

# Measured impact table
add_text(s, Inches(7.0), Inches(2.8), Inches(6), Inches(0.3),
         "Measured impact (27k-doc regulated corpus)", size=11, bold=True, color=TEAL)
impact = [
    ["Config", "ROUGE-1 F1", "Δ"],
    ["Baseline (recursive, k=3, 8B, single source)", "0.3455", "—"],
    ["Tuned hybrid (k=5, 70B, multi-source)", "0.5278", "+52.8%"],
]
add_table(s, Inches(7.0), Inches(3.1), Inches(5.8), Inches(1.1),
          impact, body_size=10, header_size=11)

# Provenance footnote (grey box)
add_rect(s, Inches(0.5), Inches(5.5), Inches(12.3), Inches(1.5), LIGHT, line=GREY)
add_text(s, Inches(0.7), Inches(5.6), Inches(12), Inches(0.3),
         "Benchmark provenance (honest disclosure)", size=11, bold=True, color=GREY)
add_text(s, Inches(0.7), Inches(5.9), Inches(12), Inches(1.0),
         "Numbers above are from a comparable regulated-document corpus (US legal case law, 27k docs) "
         "on Databricks Foundation Models. AML policy/regulation corpus is smaller (~3-5k docs) but higher-update-"
         "frequency — expected re-embedding cadence weekly, not one-time. Production cost reality on slide 10.",
         size=10, color=DARK)

add_footer(s, 7)
set_notes(s, "Lead with the measured improvement. Be ready to discuss why ROUGE is limited "
            "(paraphrase penalty) and why we complement with LLM-judge.")

# ============================================================
# Slide 8 — Data Engineering
# ============================================================
s = prs.slides.add_slide(BLANK)
add_header(s, 8, "Data Engineering & Lakehouse", track="Track 3")
add_text(s, Inches(0.5), Inches(1.0), Inches(12), Inches(0.4),
         "Curated, governed, lineage-tracked data is what makes the AI defensible.",
         size=14, bold=True, color=NAVY)

add_text(s, Inches(0.5), Inches(1.55), Inches(12), Inches(0.3),
         "Stack: Databricks · Delta Lake · Unity Catalog · PySpark · Auto Loader",
         size=11, color=GREY)

# Medallion blocks
labels = [("BRONZE", "Raw ingest — PDFs, txns, alerts (+ source, ingest_ts)", RGBColor(0xCD, 0x7F, 0x32)),
          ("SILVER", "Cleansed · deduped · PII-tagged", RGBColor(0xC0, 0xC0, 0xC0)),
          ("GOLD", "Curated for AI — chunks, embeddings, case features", RGBColor(0xD4, 0xAF, 0x37))]
y = Inches(2.0)
w = Inches(4.0)
h = Inches(1.3)
for i, (lbl, body, color) in enumerate(labels):
    x = Inches(0.5) + i * (w + Inches(0.2))
    add_rect(s, x, y, w, h, color)
    add_text(s, x, y + Inches(0.15), w, Inches(0.4), lbl,
             size=16, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_text(s, x + Inches(0.2), y + Inches(0.6), w - Inches(0.4), Inches(0.6),
             body, size=11, color=WHITE, align=PP_ALIGN.CENTER)

# Delta tables + governance
add_text(s, Inches(0.5), Inches(3.7), Inches(12), Inches(0.3),
         "Delta tables (reference impl)", size=11, bold=True, color=TEAL)
add_text(s, Inches(0.5), Inches(4.0), Inches(12), Inches(0.5),
         "docs · chunks · embeddings · cases · evaluation_results · feedback · token_usage · audit_ledger",
         size=11, color=DARK)

gov = [
    ["Control", "Implementation"],
    ["Lineage", "Unity Catalog column-level lineage end-to-end"],
    ["Quality", "DLT expectations / Great Expectations at every layer boundary"],
    ["Schema evolution", "Delta schema enforcement + per-table evolution policy"],
    ["Access", "UC table ACLs + row-level filters per business domain"],
    ["Performance", "Photon queries · Z-order on customer_id + event_date"],
]
add_table(s, Inches(0.5), Inches(4.7), Inches(12.3), Inches(2.2),
          gov, body_size=10, header_size=11,
          col_widths=[Inches(2.5), Inches(9.8)])

add_footer(s, 8)
set_notes(s, "Medallion is the standard and signals Databricks fluency. "
            "Be ready to discuss column-level lineage in Unity Catalog vs. file-based approaches.")

# ============================================================
# Slide 9 — IDP
# ============================================================
s = prs.slides.add_slide(BLANK)
add_header(s, 9, "Intelligent Document Processing", track="Track 4")
add_text(s, Inches(0.5), Inches(1.0), Inches(12), Inches(0.4),
         "Semi-structured docs are first-class citizens, not a preprocessing afterthought.",
         size=14, bold=True, color=NAVY)

# Pipeline boxes
steps = [
    ("PDF / image / scan", "Inputs"),
    ("Docling parser", "Tables + narrative"),
    ("Doc classifier", "KYC / policy / reg / news"),
    ("Extraction agent", "Typed schema per class"),
    ("Confidence scoring", "Per-field score"),
]
y = Inches(1.7)
w = Inches(2.4)
h = Inches(1.1)
gap = Inches(0.1)
for i, (title, sub) in enumerate(steps):
    x = Inches(0.5) + i * (w + gap)
    add_rect(s, x, y, w, h, NAVY)
    add_text(s, x, y + Inches(0.2), w, Inches(0.4), title,
             size=11, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_text(s, x, y + Inches(0.6), w, Inches(0.4), sub,
             size=9, color=TEAL, align=PP_ALIGN.CENTER)

# Routing fan-out
add_text(s, Inches(0.5), Inches(3.3), Inches(12), Inches(0.3),
         "Confidence routing", size=11, bold=True, color=TEAL)

routes = [("High", "Auto-feed downstream", TEAL),
          ("Medium", "Human-in-the-loop review queue", RGBColor(0xF5, 0x9E, 0x0B)),
          ("Low", "Exception flow + audit log", RGBColor(0xDC, 0x26, 0x26))]
ry = Inches(3.7)
for i, (lvl, body, color) in enumerate(routes):
    x = Inches(0.5) + i * Inches(4.2)
    add_rect(s, x, ry, Inches(4.0), Inches(1.4), color)
    add_text(s, x, ry + Inches(0.15), Inches(4.0), Inches(0.4),
             lvl + " confidence", size=14, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_text(s, x + Inches(0.2), ry + Inches(0.7), Inches(3.6), Inches(0.6),
             body, size=11, color=WHITE, align=PP_ALIGN.CENTER)

# Why-it-matters
add_rect(s, Inches(0.5), Inches(5.6), Inches(12.3), Inches(1.0), ACCENT_BG, line=TEAL)
add_text(s, Inches(0.7), Inches(5.72), Inches(12), Inches(0.3),
         "Why this matters for AML", size=11, bold=True, color=TEAL)
add_text(s, Inches(0.7), Inches(6.0), Inches(12), Inches(0.6),
         "KYC pay-stubs, sanctions PDFs, beneficial-ownership filings — these are where structured-table "
         "extraction makes or breaks the investigation.",
         size=11, color=DARK)

add_footer(s, 9)
set_notes(s, "Docling is from the reference implementation. The confidence-routing pattern is the "
            "key thing to call out — it shows you've thought about exceptions, not just happy path.")

# ============================================================
# Slide 10 — LLMOps & Observability
# ============================================================
s = prs.slides.add_slide(BLANK)
add_header(s, 10, "LLMOps & Observability", track="Track 5")
add_text(s, Inches(0.5), Inches(1.0), Inches(12), Inches(0.4),
         "Models are products. Treat prompts, configs, and evals like code.",
         size=14, bold=True, color=NAVY)

# Two columns: Versioning / Monitoring
add_text(s, Inches(0.5), Inches(1.5), Inches(6), Inches(0.3),
         "What we version", size=11, bold=True, color=TEAL)
add_bullets(s, Inches(0.5), Inches(1.85), Inches(6.3), Inches(1.8),
            ["Prompts: registry, semver, hash-pinned per release",
             "Models: MLflow Model Registry, staging → prod with approvals",
             "Datasets: Delta time-travel — every eval reproducible"],
            size=11)

add_text(s, Inches(7.0), Inches(1.5), Inches(6), Inches(0.3),
         "What we monitor (live)", size=11, bold=True, color=TEAL)
add_bullets(s, Inches(7.0), Inches(1.85), Inches(5.8), Inches(1.8),
            ["Latency: p50/p95/p99 per agent stage",
             "Quality: validator pass rate, citation rate, I-don't-know rate",
             "Cost: per-investigation token cost, agent-stage breakdown",
             "Drift: embedding distribution, retrieval diversity, response length"],
            size=11)

# Cost table — the honest one
add_text(s, Inches(0.5), Inches(3.8), Inches(12), Inches(0.3),
         "Cost reality — AML corpus, recalculated honestly", size=11, bold=True, color=TEAL)
cost = [
    ["Component", "Unit", "Cadence", "Monthly @ 1k queries/day"],
    ["Embedding (initial)", "$0.10", "One-time", "$0.10 amortized"],
    ["Embedding (re-index)", "$0.10", "Weekly", "$0.40"],
    ["LLM (70B reasoner)", "$0.0007/q", "Per query", "$22.42"],
    ["LLM (8B router+validator)", "$0.0002/q", "2× per query", "$10.64"],
    ["MCP tool calls (sanctions vendor)", "$0.05", "Per query", "$1,500  ← dominant"],
    ["TOTAL", "", "", "~$1,533/mo"],
]
add_table(s, Inches(0.5), Inches(4.1), Inches(12.3), Inches(2.3),
          cost, body_size=9, header_size=10,
          col_widths=[Inches(4.3), Inches(1.6), Inches(2.0), Inches(4.4)])

add_text(s, Inches(0.5), Inches(6.55), Inches(12), Inches(0.4),
         "CI/CD: PR → unit tests → eval-suite gate → staging → canary → prod. Eval regression blocks merge.",
         size=11, color=DARK, bold=True)

add_footer(s, 10)
set_notes(s, "The honest cost story: vendor tool calls dominate, not LLMs. "
            "This is the slide that pre-empts the reviewer asking 'you hid re-embed cost.'")

# ============================================================
# Slide 11 — Security & Governance
# ============================================================
s = prs.slides.add_slide(BLANK)
add_header(s, 11, "Security & Governance", track="Track 6")
add_text(s, Inches(0.5), Inches(1.0), Inches(12), Inches(0.4),
         "Production GenAI in BFSI is a governance problem first, an engineering problem second.",
         size=14, bold=True, color=NAVY)

# Threat / mitigation table
add_text(s, Inches(0.5), Inches(1.55), Inches(12), Inches(0.3),
         "Threat model", size=11, bold=True, color=TEAL)
threats = [
    ["Threat", "Mitigation"],
    ["Prompt injection (in docs)", "Input filtering · system-prompt isolation · output schema validation"],
    ["Data exfiltration via prompt", "Tenant-aware retrieval filters · output PII scanner"],
    ["Citation fabrication", "Validator agent — every claim must trace to retrieved chunk"],
    ["Tool misuse", "Allowlisted tool surface per role · parameter schema enforcement"],
    ["Model drift / silent regression", "Eval gate in CI · drift monitors with auto-rollback"],
]
add_table(s, Inches(0.5), Inches(1.85), Inches(12.3), Inches(2.4),
          threats, body_size=10, header_size=11,
          col_widths=[Inches(3.8), Inches(8.5)])

# Controls stripe
add_text(s, Inches(0.5), Inches(4.4), Inches(12), Inches(0.3),
         "Identity, access & Responsible AI controls", size=11, bold=True, color=TEAL)

controls = [
    ("Auditability", "Immutable Delta ledger — every prompt, response, tool call, citation, decision"),
    ("Access", "OIDC/SSO · role-based retrieval filters · UC row-level security mirrors retrieval scopes"),
    ("Explainability", "Every disposition links to the evidence DAG it was built from"),
    ("MRM", "Validator ≠ builder sign-off · judge LLM is itself a managed model"),
]
y = Inches(4.75)
cw = Inches(3.0)
gap = Inches(0.1)
for i, (title, body) in enumerate(controls):
    x = Inches(0.5) + i * (cw + gap)
    add_rect(s, x, y, cw, Inches(2.0), NAVY)
    add_text(s, x, y + Inches(0.15), cw, Inches(0.4),
             title, size=12, bold=True, color=TEAL, align=PP_ALIGN.CENTER)
    add_text(s, x + Inches(0.2), y + Inches(0.65), cw - Inches(0.4), Inches(1.3),
             body, size=10, color=WHITE, align=PP_ALIGN.CENTER)

add_footer(s, 11)
set_notes(s, "BCBS 239, FATF Rec 10/11, OCC SR 11-7 — be ready to name the specific regs. "
            "The auditability story is the differentiator.")

# ============================================================
# Slide 12 — Reporting & Insights
# ============================================================
s = prs.slides.add_slide(BLANK)
add_header(s, 12, "Reporting & Insights", track="Track 7")
add_text(s, Inches(0.5), Inches(1.0), Inches(12), Inches(0.4),
         "Power BI dashboards for the three audiences that ask different questions.",
         size=14, bold=True, color=NAVY)

dashboards = [
    ("Operations",
     "Analyst leads · ops managers",
     ["Alerts/day · time-to-disposition",
      "SLA breach %",
      "FP rate trend",
      "Top reasons for validator rejection"]),
    ("Quality",
     "Data science · MRM",
     ["Retrieval Recall@k",
      "Citation faithfulness",
      "LLM-judge score trend",
      "Drift indicators",
      "Disposition disagreement queue"]),
    ("Cost & Capacity",
     "Finance · platform",
     ["Token spend per agent stage",
      "Inference $ per closed alert",
      "Capacity headroom (LLM, vector store)",
      "Vendor tool cost breakdown"]),
]

y = Inches(1.7)
cw = Inches(4.1)
ch = Inches(4.8)
gap = Inches(0.1)
for i, (title, audience, metrics) in enumerate(dashboards):
    x = Inches(0.5) + i * (cw + gap)
    add_rect(s, x, y, cw, ch, LIGHT, line=NAVY)
    add_rect(s, x, y, cw, Inches(0.5), NAVY)
    add_text(s, x, y + Inches(0.08), cw, Inches(0.4),
             f"  Dashboard {i+1} — {title}", size=12, bold=True, color=WHITE)
    add_text(s, x + Inches(0.2), y + Inches(0.6), cw - Inches(0.4), Inches(0.3),
             audience, size=10, color=TEAL, bold=True)
    # mini chart bars (visual)
    bar_y = y + Inches(1.05)
    for j, h_pct in enumerate([0.55, 0.8, 0.45, 0.7, 0.6]):
        bw = Inches(0.4)
        bh = Inches(0.9 * h_pct)
        bx = x + Inches(0.3) + j * Inches(0.55)
        add_rect(s, bx, bar_y + Inches(0.9) - bh, bw, bh, TEAL)
    # metrics list
    add_bullets(s, x + Inches(0.2), y + Inches(2.2), cw - Inches(0.4), Inches(2.5),
                metrics, size=10)

add_footer(s, 12)
set_notes(s, "Three dashboards = three audiences. Ops cares about throughput, "
            "Quality cares about model behavior, Finance cares about unit economics.")

# ============================================================
# Slide 13 — Trade-offs
# ============================================================
s = prs.slides.add_slide(BLANK)
add_header(s, 13, "Trade-offs & Design Decisions")
add_text(s, Inches(0.5), Inches(1.0), Inches(12), Inches(0.4),
         "Where I chose, and why.",
         size=14, bold=True, color=NAVY)

trades = [
    ["Decision", "Chose", "Rejected", "Why"],
    ["Agent topology", "Deterministic supervisor + specialists",
     "Free-form A2A multi-agent", "Auditability cost too high in BFSI"],
    ["Vector store", "pgvector (prod) / FAISS (proto)",
     "Pinecone / Weaviate", "Lakehouse co-location · no extra vendor · SQL governance"],
    ["Eval", "ROUGE + LLM-judge + human-sampled",
     "ROUGE only", "ROUGE penalizes paraphrase · LLM-judge needs calibration"],
    ["Re-ranking", "BGE cross-encoder, top-20 → top-5",
     "Skip re-rank", "~5–10% recall gain at modest latency cost"],
    ["Re-derive features", "Consume detection-time evidence",
     "Re-run feature pipelines in agent", "Two numbers for same fact = regulator-facing failure"],
    ["Web search tool", "Excluded from MVP",
     "Live web search in retriever", "Prompt-injection surface · non-reproducible · citation-fragile"],
]
add_table(s, Inches(0.5), Inches(1.6), Inches(12.3), Inches(5.0),
          trades, body_size=10, header_size=11,
          col_widths=[Inches(2.1), Inches(3.5), Inches(2.8), Inches(3.9)])

add_footer(s, 13)
set_notes(s, "This slide signals senior judgment more than any other. "
            "Be ready to discuss each row in 30 seconds in Q&A.")

# ============================================================
# Slide 14 — Risks, Failure Modes & RCA
# ============================================================
s = prs.slides.add_slide(BLANK)
add_header(s, 14, "Risks, Failure Modes & RCA Approach")
add_text(s, Inches(0.5), Inches(1.0), Inches(12), Inches(0.4),
         "What breaks, how we know, how we fix.",
         size=14, bold=True, color=NAVY)

failures = [
    ["Failure", "Detection", "Mitigation", "RCA path"],
    ["Retrieval returns irrelevant chunks",
     "Recall@k drop · validator rejections",
     "Re-rank threshold · chunking review",
     "Replay query → inspect top-K → vs golden set"],
    ["Hallucinated citation",
     "Validator citation-trace fail",
     "Block disposition · route to analyst",
     "Audit ledger → reasoner prompt + chunks diff"],
    ["Cost explosion",
     "Per-investigation $ alert > threshold",
     "Auto-rollback smaller model · throttle",
     "MLflow run compare → token attribution per stage"],
    ["Drift in disposition agreement",
     "LLM-judge agreement vs analyst drops",
     "Eval gate trips · no-deploy",
     "Compare prompt/model/data versions"],
    ["Silent doc-corpus change",
     "Embedding-distribution drift alarm",
     "Halt indexing · trigger re-validation",
     "Bronze/Silver lineage → upstream diff"],
]
add_table(s, Inches(0.5), Inches(1.6), Inches(12.3), Inches(3.5),
          failures, body_size=10, header_size=11,
          col_widths=[Inches(3.0), Inches(3.0), Inches(3.0), Inches(3.3)])

# RCA discipline callout
add_rect(s, Inches(0.5), Inches(5.4), Inches(12.3), Inches(1.4), NAVY)
add_text(s, Inches(0.7), Inches(5.55), Inches(12), Inches(0.4),
         "RCA discipline", size=12, bold=True, color=TEAL)
add_text(s, Inches(0.7), Inches(5.95), Inches(12), Inches(0.8),
         "Every prod incident must reproduce from the audit ledger. If it can't be reproduced, "
         "the audit ledger has a gap — that's a P1 in its own right.\n"
         "Loop: Detect → Reproduce → Diff → Fix → Add eval case.",
         size=11, color=WHITE)

add_footer(s, 14)
set_notes(s, "The 'if it can't be reproduced, audit ledger has a gap = P1' framing is the "
            "operational maturity signal — emphasize it.")

# ============================================================
# Slide 15 — Delivery Model
# ============================================================
s = prs.slides.add_slide(BLANK)
add_header(s, 15, "Delivery Model & Engagement Approach")
add_text(s, Inches(0.5), Inches(1.0), Inches(12), Inches(0.4),
         "Aligned to NTT DATA's Design → Build → Deploy → Operate delivery model.",
         size=14, bold=True, color=NAVY)

# Phase swimlanes
phases = [
    ("Discover", "Wk 1–2", "Scope · data inventory · reg mapping · success metrics"),
    ("Design", "Wk 3–4", "HLD/LLD · MCP contracts · eval taxonomy · threat model"),
    ("Build", "Wk 5–9", "Agents · RAG · lakehouse · MLflow · audit ledger"),
    ("Deploy", "Wk 10–11", "Canary 1 analyst pod · shadow-mode historical replay"),
    ("Operate", "Wk 12+", "Drift monitors · weekly MRM · monthly retro · handover"),
]
y = Inches(1.55)
w = Inches(2.45)
h = Inches(1.55)
gap = Inches(0.1)
for i, (phase, weeks, body) in enumerate(phases):
    x = Inches(0.5) + i * (w + gap)
    add_rect(s, x, y, w, h, NAVY)
    add_text(s, x, y + Inches(0.1), w, Inches(0.35), phase,
             size=14, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_text(s, x, y + Inches(0.45), w, Inches(0.25), weeks,
             size=10, color=TEAL, align=PP_ALIGN.CENTER, bold=True)
    add_text(s, x + Inches(0.15), y + Inches(0.75), w - Inches(0.3), Inches(0.8),
             body, size=9, color=WHITE, align=PP_ALIGN.CENTER)

# Team composition
add_text(s, Inches(0.5), Inches(3.3), Inches(7), Inches(0.3),
         "Team composition (NTT DATA delivery pod)", size=11, bold=True, color=TEAL)
team = [
    ["Role", "FTE", "Responsibility"],
    ["Solution Architect", "0.5", "HLD/LLD · trade-offs · stakeholder alignment"],
    ["ML/GenAI Engineer (Lead)", "1.0", "Agent orchestration · RAG tuning · evals"],
    ["Data Engineer", "1.0", "Lakehouse · ingestion · lineage · UC governance"],
    ["MLOps / Platform", "0.5", "CI/CD · MLflow · observability · cost controls"],
    ["Security / Compliance", "0.25", "RBAC · threat model · MRM coordination"],
    ["Delivery Lead", "0.25", "Sprint cadence · RAID · client comms"],
]
add_table(s, Inches(0.5), Inches(3.65), Inches(8.5), Inches(2.8),
          team, body_size=9, header_size=10,
          col_widths=[Inches(2.2), Inches(0.8), Inches(5.5)])

# Governance forums
add_text(s, Inches(9.2), Inches(3.3), Inches(4), Inches(0.3),
         "Governance forums", size=11, bold=True, color=TEAL)
add_rect(s, Inches(9.2), Inches(3.65), Inches(3.6), Inches(2.8), ACCENT_BG, line=TEAL)
add_bullets(s, Inches(9.4), Inches(3.8), Inches(3.4), Inches(2.5),
            ["Weekly — delivery standup + eval gate review",
             "Bi-weekly — client steering committee",
             "Monthly — MRM model review board (independent)",
             "RAID tracked from week 1; top-3 risks visible to steering weekly"],
            size=10)

add_footer(s, 15)
set_notes(s, "This is the NTT-specific slide. Naming actual roles, FTEs, "
            "and governance forums shows you've delivered before.")

# ============================================================
# Slide 16 — Roadmap
# ============================================================
s = prs.slides.add_slide(BLANK)
add_header(s, 16, "Roadmap & Next Steps")
add_text(s, Inches(0.5), Inches(1.0), Inches(12), Inches(0.4),
         "What's in MVP, what's next, what unblocks scale.",
         size=14, bold=True, color=NAVY)

phases = [
    ("MVP",
     "This submission",
     ["Multi-agent core (4 agents + supervisor)",
      "Hybrid RAG over policy/regulation corpus",
      "Lakehouse · medallion · UC lineage · 8 Delta tables",
      "MLflow versioning · eval gate · cost tracker",
      "RBAC · audit ledger · validator gate",
      "3 Power BI dashboards"],
     NAVY),
    ("v2",
     "Next 6–8 weeks",
     ["Whitelist auto-close (deterministic rules + sampling)",
      "Tiered model selection (Haiku triage, Sonnet synthesis)",
      "Composite-typology plans (multi-typology alerts)",
      "Vendor adverse-media (LexisNexis/Refinitiv)"],
     TEAL),
    ("v3",
     "With regulator engagement",
     ["Automated disposition for top-tier-low-risk alerts",
      "Cross-bank typology learning (privacy-preserving)",
      "Reduced-supervision tier with MRM sign-off"],
     RGBColor(0x6B, 0x46, 0xC1)),
]
y = Inches(1.7)
w = Inches(4.1)
h = Inches(4.5)
gap = Inches(0.1)
for i, (phase, when, items, color) in enumerate(phases):
    x = Inches(0.5) + i * (w + gap)
    add_rect(s, x, y, w, h, LIGHT, line=color)
    add_rect(s, x, y, w, Inches(0.7), color)
    add_text(s, x, y + Inches(0.1), w, Inches(0.4), phase,
             size=18, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_text(s, x, y + Inches(0.45), w, Inches(0.25), when,
             size=10, color=WHITE, align=PP_ALIGN.CENTER)
    add_bullets(s, x + Inches(0.2), y + Inches(0.9), w - Inches(0.4), Inches(3.5),
                items, size=10)

# Asks
add_rect(s, Inches(0.5), Inches(6.3), Inches(12.3), Inches(0.7), ACCENT_BG, line=TEAL)
add_text(s, Inches(0.7), Inches(6.4), Inches(12), Inches(0.5),
         "Asks to proceed:  dataset access · environment access · "
         "analyst time for golden-set labelling · MRM stakeholder identified",
         size=11, bold=True, color=NAVY)

add_footer(s, 16)
set_notes(s, "Close with concrete asks — shows you're ready to start, not just talk about it.")

# ============================================================
out = "/Users/siva/Desktop/notes/interviewprp/company/purview/takehome/deck.pptx"
prs.save(out)
print(f"Saved: {out}")
print(f"Slides: {len(prs.slides)}")
