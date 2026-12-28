"""
main.py
-------
Runs the complete Week 3 Dataset Exploration and Requirement Analysis workflow:
  1. Downloads original datasets from Hugging Face (xRouteBench, BANKING77, SAMSum)
  2. Runs preprocessing, EDA statistics, and chart generation for each dataset
  3. Saves structured real metrics to `reports/eda_metrics.json`
  4. Generates the final Word report in `reports/`

Usage (from VS Code terminal at the project root):
    python main.py

Optional flag:
    python main.py --force-download   # Re-download raw files even if present
"""

import argparse
import json
from pathlib import Path

from src.download_data import download_all_datasets
from src.eda_xroutebench import run_xroutebench_eda
from src.eda_banking77 import run_banking77_eda
from src.eda_samsum import run_samsum_eda
from src.generate_report import generate_word_report


PROJECT_ROOT = Path(__file__).resolve().parent
METRICS_PATH = PROJECT_ROOT / "reports" / "eda_metrics.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 3 EDA & Requirements Workflow")
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download original datasets even if they already exist locally.",
    )
    args = parser.parse_args()

    # Step 1: Download original datasets (skips existing files by default)
    download_all_datasets(force=args.force_download)

    # Step 2: Preprocess & run EDA separately for each dataset
    all_metrics = {
        "xroutebench": run_xroutebench_eda(),
        "banking77": run_banking77_eda(),
        "samsum": run_samsum_eda(),
    }

    # Step 3: Persist exact computed metrics for transparency and report generation
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2, ensure_ascii=False)
    print(f"\nSaved structured EDA metrics to: {METRICS_PATH.relative_to(PROJECT_ROOT)}")

    # Step 4: Generate final Word report (.docx) with embedded charts & requirements
    print("\n" + "=" * 70)
    print("STEP 3: GENERATING FINAL WORD REPORT")
    print("=" * 70)
    report_path = generate_word_report(all_metrics)

    print("\n" + "=" * 70)
    print("WEEK 3 WORKFLOW COMPLETED SUCCESSFULLY")
    print("=" * 70)
    print(f"  Original datasets : datasets/original/")
    print(f"  Cleaned datasets  : datasets/cleaned/")
    print(f"  Charts (PNG)      : visualizations/")
    print(f"  Metrics JSON      : {METRICS_PATH.relative_to(PROJECT_ROOT)}")
    print(f"  Final Word report : {report_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
