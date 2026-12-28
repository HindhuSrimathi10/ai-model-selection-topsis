# Multi-Criteria AI Model Selection for Business Workloads Using TOPSIS

Two-member project. Rank AI models for a business workload using TOPSIS across
accuracy, cost, latency and reliability, under budget and constraint filters.

## Setup
```
pip install -r requirements.txt
python scripts/download_datasets.py
python scripts/preprocess_eda.py
streamlit run app/streamlit_app.py
```

## Structure
- `data/raw/` raw downloads (git-ignored)
- `data/processed/` cleaned tables
- `src/` core logic (preprocess, topsis)
- `app/` Streamlit dashboard
- `notebooks/` EDA and experiments
- `docs/` requirements and reports

## Team split
- Member 1: data, preprocessing, evaluation  -> `src/preprocess.py`, `src/evaluate.py`
- Member 2: TOPSIS engine, dashboard, docs    -> `src/topsis.py`, `app/`

## Datasets
- xRouteBench (model prices, latency, quality) - Hugging Face
- Banking77 (customer enquiry classification) - Hugging Face, CC BY 4.0
- SAMSum (conversation summarisation) - Hugging Face, CC BY-NC-ND 4.0
