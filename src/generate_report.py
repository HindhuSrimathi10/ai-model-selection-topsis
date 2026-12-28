"""
generate_report.py
------------------
Generates the final Week 3 Word report (.docx) at:
  `reports/Week3_Dataset_Exploration_and_Requirement_Analysis.docx`

All dataset counts, statistics, tables, charts, and observations are loaded
directly from `reports/eda_metrics.json`, which is computed by the EDA scripts
on the real downloaded datasets. Zero fabricated numbers are used.
"""

from pathlib import Path
from datetime import date
import json

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls


PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIZ_DIR = PROJECT_ROOT / "visualizations"
REPORT_DIR = PROJECT_ROOT / "reports"
METRICS_PATH = REPORT_DIR / "eda_metrics.json"
OUTPUT_DOCX = REPORT_DIR / "Week3_Dataset_Exploration_and_Requirement_Analysis.docx"

# Consistent accent palette (navy + slate + soft tint)
NAVY_HEX = "1E3A5F"
BLUE_HEX = "2563EB"
LIGHT_BG_HEX = "F1F5F9"
ALT_ROW_HEX = "F8FAFC"
WARN_BG_HEX = "FEF3C7"
WARN_BORDER_HEX = "D97706"
NAVY_RGB = RGBColor(0x1E, 0x3A, 0x5F)
SLATE_RGB = RGBColor(0x47, 0x55, 0x69)
BODY_RGB = RGBColor(0x1E, 0x29, 0x3B)


def _set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def _set_cell_margins(cell, top=80, bottom=80, left=110, right=110) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table, color="CBD5E1") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="{NAVY_HEX}"/>'
        f'<w:left w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def _add_callout(doc: Document, title: str, text: str, bg_hex=WARN_BG_HEX, border_hex=WARN_BORDER_HEX) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    _set_cell_shading(cell, bg_hex)
    _set_cell_margins(cell, top=120, bottom=120, left=180, right=160)
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{border_hex}"/>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'</w:tcBorders>'
    )
    tcPr.append(tcBorders)
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2)
    r_title = p.add_run(title + ": ")
    r_title.bold = True
    r_title.font.size = Pt(9.5)
    r_title.font.color.rgb = BODY_RGB
    r_body = p.add_run(text)
    r_body.font.size = Pt(9.5)
    r_body.font.color.rgb = BODY_RGB
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(6)


def _add_styled_table(doc: Document, headers: list[str], rows: list[list[str]], col_widths=None, font_size=8.5) -> None:
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_borders(tbl)

    # Header row
    hdr_cells = tbl.rows[0].cells
    for j, h in enumerate(headers):
        cell = hdr_cells[j]
        _set_cell_shading(cell, NAVY_HEX)
        _set_cell_margins(cell, top=90, bottom=90, left=90, right=90)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        r.bold = True
        r.font.size = Pt(font_size)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        if col_widths:
            cell.width = Inches(col_widths[j])

    # Data rows
    for i, row_data in enumerate(rows):
        cells = tbl.rows[i + 1].cells
        bg = ALT_ROW_HEX if i % 2 == 1 else None
        for j, val in enumerate(row_data):
            cell = cells[j]
            if bg:
                _set_cell_shading(cell, bg)
            _set_cell_margins(cell, top=65, bottom=65, left=85, right=85)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            r.font.size = Pt(font_size)
            r.font.color.rgb = BODY_RGB
            if col_widths:
                cell.width = Inches(col_widths[j])

    # Add table spacing after
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(6)


def _add_heading_1(doc: Document, text: str) -> None:
    p = doc.add_heading(text, level=1)
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    for r in p.runs:
        r.font.color.rgb = NAVY_RGB
        r.font.size = Pt(15)
        r.bold = True
    # Bottom accent border under H1
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:bottom w:val="single" w:sz="12" w:space="3" w:color="{BLUE_HEX}"/>'
        f'</w:pBdr>'
    )
    pPr.append(pBdr)


def _add_heading_2(doc: Document, text: str) -> None:
    p = doc.add_heading(text, level=2)
    p.paragraph_format.space_before = Pt(11)
    p.paragraph_format.space_after = Pt(4)
    for r in p.runs:
        r.font.color.rgb = NAVY_RGB
        r.font.size = Pt(12)
        r.bold = True


def _add_body(doc: Document, text: str, bold_prefix: str = None, space_after=5) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.size = Pt(9.8)
        rb.font.color.rgb = BODY_RGB
    r = p.add_run(text)
    r.font.size = Pt(9.8)
    r.font.color.rgb = BODY_RGB


def _add_figure(doc: Document, fig_num: int, filename: str, title: str, observation: str, width_in=6.4) -> None:
    img_path = VIZ_DIR / filename
    if not img_path.exists():
        _add_body(doc, f"[Missing chart image: {filename}]")
        return

    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(3)
    rc = p_cap.add_run(f"Figure {fig_num}: {title}")
    rc.bold = True
    rc.italic = True
    rc.font.size = Pt(8.8)
    rc.font.color.rgb = SLATE_RGB

    _add_body(doc, observation, bold_prefix="Observation: ", space_after=8)


def _add_page_number_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = p.add_run("Week 3 – Dataset Exploration & Requirement Analysis   |   Page ")
    r1.font.size = Pt(8)
    r1.font.color.rgb = SLATE_RGB
    fld = parse_xml(r'<w:fldSimple %s w:instr="PAGE"/>' % nsdecls("w"))
    p._p.append(fld)


def generate_word_report(metrics: dict = None) -> Path:
    """Create the formatted Word report from real EDA metrics and charts."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    if metrics is None:
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)

    xb = metrics["xroutebench"]
    b77 = metrics["banking77"]
    sam = metrics["samsum"]

    doc = Document()

    # Global page margins & Normal style
    section = doc.sections[0]
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.72)
    section.right_margin = Inches(0.72)
    section.different_first_page_header_footer = True
    _add_page_number_footer(section)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10)
    normal.font.color.rgb = BODY_RGB

    # =========================================================================
    # COVER PAGE
    # =========================================================================
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(65)

    p_kicker = doc.add_paragraph()
    p_kicker.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rk = p_kicker.add_run("WEEK 3 ASSIGNMENT REPORT")
    rk.bold = True
    rk.font.size = Pt(12)
    rk.font.color.rgb = RGBColor(0x25, 0x63, 0xEB)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(10)
    p_title.paragraph_format.space_after = Pt(10)
    rt = p_title.add_run("Dataset Exploration and\nRequirement Analysis")
    rt.bold = True
    rt.font.size = Pt(28)
    rt.font.color.rgb = NAVY_RGB

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(35)
    rs = p_sub.add_run(
        "Project: Multi-Criteria AI Model Selection for Business Workloads\n"
        "Using TOPSIS with Cost Optimization"
    )
    rs.font.size = Pt(13)
    rs.font.color.rgb = SLATE_RGB

    # Metadata box on cover page
    meta_rows = [
        ["Deliverable", "Week 3 – Dataset Exploration, Preprocessing, EDA & Requirements Specification"],
        ["Datasets Analysed", "xRouteBench (ulab-ai/xRouteBench), BANKING77 (PolyAI/banking77), SAMSum (knkarthick/samsum mirror)"],
        ["Environment", "Python (.py scripts via VS Code terminal); Pandas, NumPy, Matplotlib, Seaborn, python-docx"],
        ["Report Generated", date.today().strftime("%B %d, %Y")],
        ["Scope Boundary", "Data exploration & requirement analysis only (no LLM API calls; TOPSIS implementation planned next)"],
    ]
    _add_styled_table(doc, ["Field", "Details"], meta_rows, col_widths=[1.8, 5.1], font_size=9.5)

    doc.add_paragraph().paragraph_format.space_before = Pt(55)
    _add_callout(
        doc,
        "Data Integrity Guarantee",
        "Every table, statistic, chart, and observation in this report is computed programmatically from the "
        "actual downloaded Hugging Face datasets (`reports/eda_metrics.json`). No synthetic or fabricated "
        "measurements are included, and xRouteBench generic benchmark scores are never mixed with BANKING77 "
        "classification accuracy or SAMSum summarization quality.",
        bg_hex=LIGHT_BG_HEX,
        border_hex=BLUE_HEX,
    )

    doc.add_page_break()

    # =========================================================================
    # SECTION 1: EXECUTIVE SUMMARY & SCOPE
    # =========================================================================
    _add_heading_1(doc, "1. Executive Summary & Project Scope")
    _add_body(
        doc,
        "Businesses deploying Large Language Models (LLMs) face a multi-criteria trade-off across quality, "
        "inference latency, and token pricing. The overarching project — Multi-Criteria AI Model Selection "
        "for Business Workloads Using TOPSIS with Cost Optimization — will build a decision-support tool "
        "that filters candidate models against business constraints and ranks feasible options using TOPSIS "
        "(Technique for Order of Preference by Similarity to Ideal Solution)."
    )
    _add_body(
        doc,
        "This Week 3 report establishes the empirical foundation for that tool through three activities: "
        "(1) downloading and inspecting three real-world public datasets from Hugging Face, "
        "(2) performing transparent preprocessing, exploratory data analysis (EDA), and visualization using "
        "reproducible Python scripts, and (3) specifying complete functional and non-functional requirements "
        "before system implementation begins."
    )

    summary_rows = [
        [
            "xRouteBench",
            f"{xb['num_models']} models | {xb['raw_generic_shape'][0]:,} generic eval rows",
            f"Top generic score: {xb['key_findings']['top_model']}; input price spread {xb['key_findings']['input_price_spread_x']}×",
        ],
        [
            "BANKING77",
            f"{b77['num_intents']} intents | {b77['cleaned_shape'][0]:,} customer queries",
            f"Short queries (mean {b77['word_len_stats']['mean']} words; ~{b77['approx_input_tokens_mean']} est. input tokens)",
        ],
        [
            "SAMSum",
            f"{sam['cleaned_shape'][0]:,} dialogue–summary pairs",
            f"Longer inputs (mean {sam['dialogue_words']['mean']} words) & ~{sam['compression_ratio']['median']:.2f} median summary ratio",
        ],
    ]
    _add_styled_table(
        doc,
        ["Dataset", "Scale Inspected", "Headline Empirical Takeaway"],
        summary_rows,
        col_widths=[1.4, 2.5, 3.1],
        font_size=8.8,
    )

    _add_callout(
        doc,
        "Methodological Warning (No Cross-Metric Mixing)",
        "xRouteBench's `performance` score measures accuracy/exact-match/F1 across 13 generic benchmarks "
        "(e.g., MMLU, GSM8K, MATH, MBPP, HumanEval, SQuAD). It does NOT measure BANKING77 intent-classification "
        "accuracy or SAMSum summarization quality (such as ROUGE or BERTScore). In this project, BANKING77 and "
        "SAMSum are used strictly to profile real business workload characteristics (intent counts, query/dialogue "
        "lengths, turn counts, and approximate token ratios) without running paid LLM evaluations."
    )

    # =========================================================================
    # SECTION 2: DATASET IDENTIFICATION
    # =========================================================================
    _add_heading_1(doc, "2. Dataset Identification")
    _add_body(
        doc,
        "All three datasets were downloaded directly from Hugging Face via `src/download_data.py` and preserved "
        "unmodified inside `datasets/original/`. Cleaned tabular versions are written separately to `datasets/cleaned/`."
    )

    id_rows = [
        [
            "xRouteBench",
            "ulab-ai/xRouteBench\n(configs: llm_candidates, llmrouter_generic)",
            "Parquet\n(train + test)",
            f"Candidates: {xb['raw_candidates_shape'][0]}×{xb['raw_candidates_shape'][1]}\nGeneric: {xb['raw_generic_shape'][0]:,}×{xb['raw_generic_shape'][1]}",
            "Provides candidate LLM metadata, token pricing ($/1M in/out), latency, token usage, and generic benchmark scores.",
        ],
        [
            "BANKING77",
            "PolyAI/banking77",
            "Parquet\n(train + test)",
            f"Train: {b77['raw_train_rows']:,}\nTest: {b77['raw_test_rows']:,}\nTotal: {b77['raw_shape'][0]:,}×{b77['raw_shape'][1]}",
            "Represents a customer-enquiry intent classification business workload across 77 banking support intents.",
        ],
        [
            "SAMSum",
            "Requested: Samsung/samsum*\nUsed mirror: knkarthick/samsum",
            "CSV\n(train + val + test)",
            f"Train: {sam['raw_split_counts'].get('train', 0):,}\nVal: {sam['raw_split_counts'].get('validation', 0):,}\nTest: {sam['raw_split_counts'].get('test', 0):,}",
            "Represents a conversation summarization business workload pairing chat dialogues with human-written summaries.",
        ],
    ]
    _add_styled_table(
        doc,
        ["Dataset", "Source Repository", "Format / Splits", "Raw Dimensions", "Role in Project"],
        id_rows,
        col_widths=[1.0, 1.8, 1.0, 1.25, 1.95],
        font_size=8.2,
    )
    _add_body(
        doc,
        f"*Source Transparency Note (SAMSum): {sam['source_note']}",
        space_after=8,
    )

    # =========================================================================
    # SECTION 3: DATA PREPROCESSING SUMMARY
    # =========================================================================
    _add_heading_1(doc, "3. Data Preprocessing & Quality Checks")
    _add_body(
        doc,
        "Each dataset underwent dedicated inspection for shape, columns, data types, missing values, duplicates, "
        "and domain-specific anomalies before generating cleaned outputs."
    )

    xb_miss = ", ".join(f"{k}: {v:,}" for k, v in xb["raw_generic_missing"].items() if v > 0) or "None"
    b77_miss = ", ".join(f"{k}: {v:,}" for k, v in b77["raw_missing"].items() if v > 0) or "None"
    sam_miss = ", ".join(f"{k}: {v:,}" for k, v in sam["raw_missing"].items() if v > 0) or "None"

    prep_rows = [
        [
            "xRouteBench\n(candidates)",
            f"{xb['raw_candidates_shape'][0]} rows × {xb['raw_candidates_shape'][1]} cols",
            "None",
            f"Dups: {xb['raw_candidates_duplicates']}",
            "Trimmed strings; parsed parameter size (`size_billions`); computed `avg_price_per_1m` and output/input price ratio.",
            "xroutebench_candidates_cleaned.csv",
        ],
        [
            "xRouteBench\n(generic)",
            f"{xb['raw_generic_shape'][0]:,} rows × {xb['raw_generic_shape'][1]} cols",
            xb_miss,
            f"Dups: {xb['raw_generic_duplicates']}\nEmpty resp: {xb['quality_checks']['empty_responses']:,}\nNeg tokens: {xb['quality_checks']['negative_tokens']}\nLat≤0: {xb['quality_checks']['non_positive_latency']}",
            "Preserved rows with null optional metadata (`choices`, `task_id`); merged candidate pricing; computed `estimated_cost_usd`; recorded prompt/response lengths; dropped bulky raw text columns from cleaned CSV (preserved in original parquet).",
            "xroutebench_generic_cleaned.csv\nxroutebench_model_summary.csv",
        ],
        [
            "BANKING77",
            f"{b77['raw_shape'][0]:,} rows × {b77['raw_shape'][1]} cols",
            b77_miss,
            f"Within-split dups removed: {b77['duplicates_within_split_removed']}\nEmpty: {b77['empty_texts']}",
            "Decoded all 77 intent names from Arrow metadata; normalized whitespace; computed `char_len`, `word_len`, and heuristic `approx_tokens_heuristic` (chars/4).",
            "banking77_cleaned.csv",
        ],
        [
            "SAMSum",
            f"{sam['raw_shape'][0]:,} rows × {sam['raw_shape'][1]} cols",
            sam_miss,
            f"Missing dropped: {sam['missing_rows_dropped']}\nEmpty dropped: {sam['empty_rows_dropped']}\nWithin-split dups removed: {sam['dups_removed_within_split']}",
            "Normalized line endings (`\\r\\n` → `\\n`); stripped whitespace; engineered `dialogue_words`, `summary_words`, `dialogue_turns`, `compression_ratio`, and heuristic token estimates.",
            "samsum_cleaned.csv",
        ],
    ]
    _add_styled_table(
        doc,
        ["Dataset", "Raw Shape", "Missing Values", "Duplicates / Anomalies", "Preprocessing Actions", "Saved Cleaned File"],
        prep_rows,
        col_widths=[0.95, 0.95, 0.95, 1.15, 1.85, 1.2],
        font_size=7.6,
    )

    _add_body(
        doc,
        "Data Quality Observation: On xRouteBench, missing values appear exclusively in `choices` (non-multiple-choice tasks) "
        "and `task_id` (tasks without explicit IDs). Blindly calling `dropna()` would have discarded valid evaluations; instead, "
        "those rows were retained with an explicit `has_choices` indicator. All numeric evaluation columns "
        "(`input_tokens`, `output_tokens`, `token_num`, `response_time`, `performance`) are 100% populated. "
        f"Additionally, `token_num` mismatch count is {xb['quality_checks']['token_sum_mismatch']} and out-of-bounds performance score count is "
        f"{xb['quality_checks']['perf_out_of_bounds']}.",
        space_after=4,
    )

    doc.add_page_break()

    # =========================================================================
    # SECTION 4: EXPLORATORY DATA ANALYSIS & VISUALIZATIONS
    # =========================================================================
    _add_heading_1(doc, "4. Exploratory Data Analysis & Visualizations")

    # ---- 4.1 xRouteBench ----
    _add_heading_2(doc, "4.1 xRouteBench: Candidate LLMs, Pricing, Latency & Generic Benchmarks")
    _add_body(
        doc,
        f"xRouteBench evaluates {xb['num_models']} candidate LLMs hosted across {', '.join(f'{k} ({v} models)' for k, v in xb['service_counts'].items())}, "
        f"each tested on exactly {xb['evals_per_model']:,} queries across {xb['num_tasks']} benchmark tasks "
        f"({', '.join(sorted(xb['task_counts'].keys()))}). "
        f"Across all evaluations, input tokens average {xb['token_stats']['mean_input_tokens']:.1f} (median {xb['token_stats']['median_input_tokens']:.0f}, "
        f"P95 {xb['token_stats']['p95_input_tokens']:.0f}) and output tokens average {xb['token_stats']['mean_output_tokens']:.1f} "
        f"(median {xb['token_stats']['median_output_tokens']:.0f}, P95 {xb['token_stats']['p95_output_tokens']:.0f})."
    )

    # Full 18-model summary table
    ms_rows = []
    for r in xb["model_summary_records"]:
        ms_rows.append([
            r["model_name"],
            r["service"],
            r["size"],
            f"${r['input_price_per_1m']:.2f} / ${r['output_price_per_1m']:.2f}",
            f"{r['mean_performance']:.3f}",
            f"{r['median_latency_s']:.2f}s / {r['p95_latency_s']:.2f}s",
            f"${r['cost_per_1k_queries_usd']:.3f}",
            f"{r['empty_response_rate']*100:.2f}%",
        ])
    _add_styled_table(
        doc,
        ["Model", "Provider", "Size", "In / Out ($/1M)", "Mean Score*", "Med / P95 Lat.", "Est. $/1k Q", "Empty %"],
        ms_rows,
        col_widths=[1.85, 0.72, 0.55, 0.95, 0.72, 0.98, 0.72, 0.56],
        font_size=7.4,
    )
    _add_body(doc, "*Mean Score reflects generic benchmark performance across 13 xRouteBench tasks (NOT BANKING77 or SAMSum scores).", space_after=4)

    fig_num = 1
    xb_chart_titles = [
        ("xb_01_model_performance.png", "Candidate Model Mean Generic Benchmark Performance (xRouteBench)"),
        ("xb_02_model_pricing.png", "Input vs. Output Token Pricing per 1 Million Tokens (xRouteBench)"),
        ("xb_03_model_latency.png", "Response Latency Spread — Median vs. P95 (xRouteBench)"),
        ("xb_04_perf_cost_latency_tradeoff.png", "Performance vs. Cost Trade-off with Median Latency Bubble Size (xRouteBench)"),
        ("xb_05_task_performance_heatmap.png", "Mean Generic Benchmark Score by Candidate Model and Task (xRouteBench)"),
    ]
    for fname, ftitle in xb_chart_titles:
        _add_figure(doc, fig_num, fname, ftitle, xb["observations"][fname], width_in=6.35)
        fig_num += 1

    doc.add_page_break()

    # ---- 4.2 BANKING77 ----
    _add_heading_2(doc, "4.2 BANKING77: Customer Enquiry Classification Workload")
    _add_body(
        doc,
        "BANKING77 captures real-world online banking customer support queries categorized into 77 fine-grained intents. "
        "It represents a high-volume, short-text classification workload where models typically receive a brief user message "
        "plus a classification prompt and return a single intent label."
    )
    b77_rows = [
        ["Cleaned Rows", f"{b77['cleaned_shape'][0]:,} (train: {b77['cleaned_train_rows']:,}, test: {b77['cleaned_test_rows']:,})"],
        ["Number of Intents", f"{b77['num_intents']}"],
        ["Train Samples / Intent", f"min={b77['intent_stats_train']['min']}, max={b77['intent_stats_train']['max']}, mean={b77['intent_stats_train']['mean']}, median={b77['intent_stats_train']['median']} (imbalance ratio {b77['intent_stats_train']['imbalance_ratio']}×)"],
        ["Test Samples / Intent", f"min={b77['intent_stats_test']['min']}, max={b77['intent_stats_test']['max']} (balanced={b77['intent_stats_test']['is_perfectly_balanced']})"],
        ["Query Length (Words)", f"mean={b77['word_len_stats']['mean']}, median={b77['word_len_stats']['median']}, P95={b77['word_len_stats']['p95']}, min={b77['word_len_stats']['min']}, max={b77['word_len_stats']['max']}"],
        ["Query Length (Chars)", f"mean={b77['char_len_stats']['mean']}, median={b77['char_len_stats']['median']}, P95={b77['char_len_stats']['p95']}, max={b77['char_len_stats']['max']}"],
        ["Heuristic Input Tokens*", f"mean ≈ {b77['approx_input_tokens_mean']} tokens, P95 ≈ {b77['approx_input_tokens_p95']} tokens (raw query only, excluding system prompt)"],
    ]
    _add_styled_table(doc, ["Metric", "Value (Computed from Cleaned Dataset)"], b77_rows, col_widths=[2.1, 4.9], font_size=8.6)
    _add_body(doc, "*Heuristic estimate computed as characters / 4 for workload sizing — not measured with a model-specific tokenizer.", space_after=4)

    b77_chart_titles = [
        ("b77_01_intent_distribution.png", "Top 15 and Bottom 15 Intent Counts in BANKING77 Training Split"),
        ("b77_02_query_length_distribution.png", "BANKING77 Query Length Distributions in Words and Characters"),
        ("b77_03_length_by_intent.png", "BANKING77 Shortest 10 vs. Longest 10 Intents by Median Word Count"),
    ]
    for fname, ftitle in b77_chart_titles:
        _add_figure(doc, fig_num, fname, ftitle, b77["observations"][fname], width_in=6.4)
        fig_num += 1

    doc.add_page_break()

    # ---- 4.3 SAMSum ----
    _add_heading_2(doc, "4.3 SAMSum: Conversation Summarization Workload")
    _add_body(
        doc,
        "SAMSum consists of messenger-style multi-turn conversations paired with concise human-written abstractive summaries. "
        "It represents a business workload such as call/chat wrap-up or support ticket summarization, where both input "
        "and output token volumes significantly exceed short intent classification."
    )
    sam_rows = [
        ["Cleaned Rows", f"{sam['cleaned_shape'][0]:,} (splits: train={sam['raw_split_counts'].get('train', 0):,}, val={sam['raw_split_counts'].get('validation', 0):,}, test={sam['raw_split_counts'].get('test', 0):,} before minor cleaning)"],
        ["Dialogue Length (Words)", f"mean={sam['dialogue_words']['mean']}, median={sam['dialogue_words']['median']}, P95={sam['dialogue_words']['p95']}, min={sam['dialogue_words']['min']}, max={sam['dialogue_words']['max']}"],
        ["Summary Length (Words)", f"mean={sam['summary_words']['mean']}, median={sam['summary_words']['median']}, P95={sam['summary_words']['p95']}, min={sam['summary_words']['min']}, max={sam['summary_words']['max']}"],
        ["Dialogue Turns", f"mean={sam['dialogue_turns']['mean']}, median={sam['dialogue_turns']['median']}, P95={sam['dialogue_turns']['p95']}, max={sam['dialogue_turns']['max']}"],
        ["Compression Ratio", f"mean={sam['compression_ratio']['mean']}, median={sam['compression_ratio']['median']}, P95={sam['compression_ratio']['p95']} (summary_words / dialogue_words)"],
        ["Length Correlation", f"Pearson r = {sam['correlation_pearson']}, Spearman ρ = {sam['correlation_spearman']} (slope ≈ {sam['regression_slope']})"],
        ["Heuristic Tokens*", f"mean input ≈ {sam['approx_input_tokens_mean']} tokens | mean output ≈ {sam['approx_output_tokens_mean']} tokens (raw text only)"],
    ]
    _add_styled_table(doc, ["Metric", "Value (Computed from Cleaned Dataset)"], sam_rows, col_widths=[2.1, 4.9], font_size=8.6)
    _add_body(doc, "*Heuristic estimate computed as characters / 4 for workload sizing — not measured with a model-specific tokenizer.", space_after=4)

    sam_chart_titles = [
        ("sam_01_dialogue_summary_lengths.png", "SAMSum Dialogue and Human Summary Word Length Distributions"),
        ("sam_02_dialogue_vs_summary_scatter.png", "Relationship Between Dialogue Length and Summary Length (SAMSum)"),
        ("sam_03_turns_and_compression.png", "SAMSum Dialogue Turns and Summary-to-Dialogue Compression Ratio"),
    ]
    for fname, ftitle in sam_chart_titles:
        _add_figure(doc, fig_num, fname, ftitle, sam["observations"][fname], width_in=6.35)
        fig_num += 1

    # ---- 4.4 Workload Profile Comparison ----
    _add_heading_2(doc, "4.4 Business Workload Implications (Token Profiles Only)")
    _add_body(
        doc,
        "Comparing workload token profiles (without conflating quality metrics) clarifies why a single model "
        "choice is rarely optimal across different business use cases:"
    )
    cmp_rows = [
        [
            "Customer Enquiry Classification (BANKING77)",
            f"~{b77['approx_input_tokens_mean']} est. tokens (raw query)",
            "Very small (single intent label)",
            "Latency-sensitive & input-heavy; high request volume favours low-cost, low-latency models.",
        ],
        [
            "Conversation Summarization (SAMSum)",
            f"~{sam['approx_input_tokens_mean']} est. tokens (raw dialogue)",
            f"~{sam['approx_output_tokens_mean']} est. tokens (raw summary)",
            "Output-price sensitive; asymmetric models (e.g., much higher $/1M output) heavily impact monthly spend.",
        ],
    ]
    _add_styled_table(
        doc,
        ["Workload Archetype", "Mean Raw Input", "Mean Raw Output", "Cost / Latency Implication for TOPSIS"],
        cmp_rows,
        col_widths=[1.85, 1.35, 1.45, 2.35],
        font_size=8.4,
    )

    doc.add_page_break()

    # =========================================================================
    # SECTION 5: REQUIREMENTS ANALYSIS
    # =========================================================================
    _add_heading_1(doc, "5. System Requirements Analysis")
    _add_body(
        doc,
        "The following requirements define the planned decision-support application for Multi-Criteria AI Model "
        "Selection using TOPSIS with Cost Optimization. Requirements are separated into Functional Requirements (FR) "
        "describing system capabilities and Non-Functional Requirements (NFR) describing quality attributes."
    )

    _add_heading_2(doc, "5.1 Functional Requirements")
    fr_rows = [
        [
            "FR-01", "Workload Selection", "High",
            "Allow users to select a target business workload profile (e.g., Customer Enquiry Classification "
            "modeled after BANKING77, Conversation Summarization modeled after SAMSum, or Custom workload) so "
            "default token assumptions and criterion weights reflect the task characteristics.",
        ],
        [
            "FR-02", "Monthly Request Volume & Token Input", "High",
            "Accept user-specified monthly request volume (e.g., 10,000 to 10,000,000 requests/month), average "
            "input tokens per request (including prompt overhead), and average output tokens per request. "
            "Pre-populate realistic defaults grounded in EDA findings while permitting manual override.",
        ],
        [
            "FR-03", "Budget & Quality / Latency / Reliability Constraints", "High",
            "Let users define hard feasibility thresholds: maximum monthly budget (USD/month), minimum acceptable "
            "quality/benchmark score, maximum acceptable latency (median and/or P95 seconds), and maximum tolerable "
            "failure/empty-response rate as a reliability proxy.",
        ],
        [
            "FR-04", "Candidate Model Database", "High",
            "Maintain a structured, editable catalog of candidate LLMs populated from cleaned xRouteBench metadata "
            "(model name, provider, parameter size, input/output price per 1M tokens, latency statistics, token "
            "usage, empty-response rate, and benchmark scores). Clearly label benchmark scores as generic unless "
            "task-specific evaluations are uploaded.",
        ],
        [
            "FR-05", "Model Evaluation & Constraint Filtering", "High",
            "Evaluate every candidate model against the user's workload parameters and hard constraints "
            "(budget, minimum quality, max latency, reliability). Automatically filter out infeasible models "
            "and record the exact reason each excluded model failed (e.g., 'Exceeds monthly budget by $X').",
        ],
        [
            "FR-06", "TOPSIS-Based Model Ranking", "High",
            "Apply the TOPSIS multi-criteria decision method to the feasible model set: build the decision matrix, "
            "normalize criterion values, apply user-defined or workload-preset weights (benefit criteria: quality, "
            "reliability; cost criteria: monthly cost, latency), compute ideal best/worst solutions, calculate "
            "Euclidean distances and relative closeness scores (0 to 1), and rank models accordingly.",
        ],
        [
            "FR-07", "Model Recommendations & Alternatives", "High",
            "Display the top-ranked recommended model alongside transparent rationale (score breakdown by criterion), "
            "plus top alternative choices (e.g., lowest-cost feasible model, fastest feasible model, highest-quality "
            "feasible model) to support informed human decision-making.",
        ],
        [
            "FR-08", "Monthly Cost Estimation", "High",
            "Calculate projected monthly cost per candidate model using separate input and output token pricing: "
            "Monthly Cost = Requests × [(Avg_Input_Tokens × Price_In / 1e6) + (Avg_Output_Tokens × Price_Out / 1e6)]. "
            "Break down input vs. output cost share and flag asymmetric pricing models.",
        ],
        [
            "FR-09", "What-If Analysis", "Medium",
            "Enable interactive scenario testing so users can adjust criterion weights (e.g., prioritize cost over "
            "latency), request volume, token length (e.g., P95 instead of mean), or budget cap, and immediately "
            "observe how model rankings, feasibility, and projected monthly costs change.",
        ],
    ]
    _add_styled_table(
        doc,
        ["ID", "Requirement", "Priority", "Detailed Description"],
        fr_rows,
        col_widths=[0.6, 1.55, 0.7, 4.15],
        font_size=8.4,
    )

    _add_heading_2(doc, "5.2 Non-Functional Requirements")
    nfr_rows = [
        [
            "NFR-01", "Performance",
            "Constraint filtering, cost computation, and TOPSIS ranking over the candidate catalog (dozens to hundreds "
            "of models) should complete in under 1 second on a standard laptop CPU, enabling responsive interactive "
            "what-if adjustments without noticeable lag.",
        ],
        [
            "NFR-02", "Usability",
            "Present inputs, constraints, rankings, cost breakdowns, and charts with clear business-friendly labels, "
            "tooltips, and sensible defaults so non-technical stakeholders can compare models and interpret why a "
            "model was recommended or filtered out without needing to understand matrix algebra.",
        ],
        [
            "NFR-03", "Accuracy & Correctness",
            "Ensure exact, verified mathematical implementation of monthly token-cost formulas (separating input and "
            "output prices), vector normalization, weight sums, and TOPSIS closeness scores. Prevent conflation of "
            "generic benchmark scores with task-specific metrics; validate outputs via unit tests.",
        ],
        [
            "NFR-04", "Reliability",
            "Handle edge cases gracefully — including zero feasible models after strict filtering (explaining which "
            "constraint to relax), missing/null metadata fields, division-by-zero when all candidate values are equal, "
            "and invalid user inputs (negative budgets or volumes) — without crashing.",
        ],
        [
            "NFR-05", "Scalability",
            "Design the candidate model database schema and ranking pipeline to seamlessly scale beyond the initial "
            "18 xRouteBench models to hundreds of models, additional providers, and new workload datasets or "
            "evaluation criteria without refactoring core TOPSIS logic.",
        ],
        [
            "NFR-06", "Maintainability",
            "Organize code into clean, modular, well-documented Python modules (separate data ingestion, cost engine, "
            "TOPSIS ranker, and UI layer) using standard libraries (`pandas`, `numpy`, `matplotlib`/`seaborn`). "
            "Externalize model catalog and pricing data into CSV/JSON/Parquet so pricing updates do not require code edits.",
        ],
        [
            "NFR-07", "Security",
            "Validate and sanitize all user-supplied inputs and uploaded dataset files (file type, schema, size bounds). "
            "Do not hardcode API keys or credentials; operate offline on local catalog data by default so sensitive "
            "business prompts or internal volume figures are never transmitted externally.",
        ],
    ]
    _add_styled_table(
        doc,
        ["ID", "Category", "Description & Verification Expectation"],
        nfr_rows,
        col_widths=[0.65, 1.25, 5.1],
        font_size=8.4,
    )

    # =========================================================================
    # SECTION 6: CONCLUSION & NEXT STEPS
    # =========================================================================
    _add_heading_1(doc, "6. Conclusion & Next Steps")
    _add_body(
        doc,
        "This Week 3 study downloaded, cleaned, analysed, and documented all three target datasets using real, "
        "reproducible Python scripts. Key takeaways directly shape the upcoming implementation:"
    )
    bullets = [
        f"xRouteBench provides a clean, balanced pool of {xb['num_models']} candidate LLMs ({xb['evals_per_model']:,} generic evaluations each) with an {xb['key_findings']['input_price_spread_x']}× input price spread and notable asymmetric pricing — proving that single-metric selection is insufficient.",
        f"Right-skewed latency tails (peak P95 latency of {xb['key_findings']['highest_p95_s']:.2f}s vs. overall median {xb['latency_stats']['overall_median_s']:.2f}s) justify exposing both median and P95 latency constraints.",
        f"BANKING77 ({b77['num_intents']} intents, mean {b77['word_len_stats']['mean']} words) and SAMSum (mean {sam['dialogue_words']['mean']} dialogue words, ~{sam['compression_ratio']['median']:.2f} median summary ratio) exhibit sharply different token footprints, confirming the necessity of workload-specific cost estimation.",
        "Next Phase (Week 4+): Implement the constraint-filtering engine, monthly cost calculator, TOPSIS ranking module with unit tests, and an interactive what-if interface — optionally adding task-specific evaluation benchmarks once available.",
    ]
    for b in bullets:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(4)
        rb = p.add_run(b)
        rb.font.size = Pt(9.6)
        rb.font.color.rgb = BODY_RGB

    doc.save(str(OUTPUT_DOCX))
    print(f"\nSaved Word report to: {OUTPUT_DOCX}")
    return OUTPUT_DOCX


if __name__ == "__main__":
    generate_word_report()
