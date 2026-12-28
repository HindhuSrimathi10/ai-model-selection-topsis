# Week 3 – Dataset Exploration and Requirement Analysis

**Project:** Multi-Criteria AI Model Selection for Business Workloads Using TOPSIS with Cost Optimization

This repository contains the complete, reproducible **Week 3** workflow built for VS Code (pure `.py` scripts — no Jupyter notebooks). It downloads three real datasets from Hugging Face, performs preprocessing and exploratory data analysis (EDA), saves cleaned datasets and publication-quality charts, and generates a formatted Word report containing all findings plus functional and non-functional requirements.

> **Important Scope Note:** This Week 3 deliverable does **not** make paid LLM API calls and does **not** implement the full TOPSIS ranking tool yet. It also strictly separates `xRouteBench` generic benchmark scores from `BANKING77` classification accuracy and `SAMSum` summarization quality.

---

## Project Structure

```text
.
├── datasets/
│   ├── original/          # Unmodified raw files downloaded from Hugging Face
│   │   ├── xroutebench/
│   │   ├── banking77/
│   │   └── samsum/
│   └── cleaned/           # Preprocessed CSV files + xRouteBench model summary
├── src/
│   ├── __init__.py
│   ├── download_data.py   # Downloads raw datasets from Hugging Face Hub
│   ├── eda_xroutebench.py # Cleaning, stats, and 5 charts for xRouteBench
│   ├── eda_banking77.py   # Cleaning, stats, and 3 charts for BANKING77
│   ├── eda_samsum.py      # Cleaning, stats, and 3 charts for SAMSum
│   └── generate_report.py # Builds the Word (.docx) report from real metrics
├── visualizations/        # 11 saved PNG charts (300 DPI)
├── reports/
│   ├── eda_metrics.json   # Exact computed statistics feeding the Word report
│   └── Week3_Dataset_Exploration_and_Requirement_Analysis.docx
├── main.py                # Single entry point to run the entire workflow
├── requirements.txt
└── README.md
```

---

## Datasets Used

1. **xRouteBench (`ulab-ai/xRouteBench`)**
   - `llm_candidates`: 18 candidate LLMs with provider, parameter size, and input/output pricing (`$/1M` tokens).
   - `llmrouter_generic` (`train` + `test`): 147,924 model evaluations across 13 generic NLP, math, reasoning, and coding benchmarks with token counts, latency, and generic scores.
2. **BANKING77 (`PolyAI/banking77`)**
   - Customer enquiry intent classification dataset across 77 intent categories (`train` + `test` Parquet files).
3. **SAMSum (`knkarthick/samsum` mirror)**
   - Conversation summarization dataset with human-written summaries (`train`, `validation`, `test` CSV files).
   - *Note:* The original `Samsung/samsum` repository currently returns `401 / Not Found` on Hugging Face, so `src/download_data.py` uses the standard public mirror `knkarthick/samsum`.

---

## Installation (VS Code Terminal)

Make sure Python 3.10+ is installed, then open the project folder in VS Code and run:

```powershell
# Optional: create and activate a virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

*(On macOS/Linux, activate the virtual environment with `source .venv/bin/activate`.)*

---

## Execution

Run the full Week 3 pipeline (download → preprocess → EDA → charts → Word report) with one command:

```powershell
python main.py
```

### Useful Flags & Individual Scripts

```powershell
# Force re-downloading raw datasets from Hugging Face
python main.py --force-download

# Or run individual stages separately
python -m src.download_data
python -m src.eda_xroutebench
python -m src.eda_banking77
python -m src.eda_samsum
python -m src.generate_report
```

---

## Outputs Produced

- **Cleaned datasets (`datasets/cleaned/`):**
  - `xroutebench_candidates_cleaned.csv`
  - `xroutebench_generic_cleaned.csv`
  - `xroutebench_model_summary.csv`
  - `banking77_cleaned.csv`
  - `samsum_cleaned.csv`
- **Visualizations (`visualizations/`):** 11 PNG charts covering model performance, pricing, latency, performance-vs-cost trade-offs, task heatmaps, intent distributions, query lengths, dialogue/summary lengths, scatter/trend correlation, turns, and compression ratios.
- **Metrics JSON (`reports/eda_metrics.json`):** Machine-readable record of every statistic cited in the report.
- **Final Word Report (`reports/Week3_Dataset_Exploration_and_Requirement_Analysis.docx`):** Contains dataset identification, preprocessing summary, EDA findings with embedded charts and observations, all 9 functional requirements, and all 7 non-functional requirements.