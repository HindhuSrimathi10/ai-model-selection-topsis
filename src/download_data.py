"""
download_data.py
----------------
Downloads the three datasets required for Week 3 Dataset Exploration
and Requirement Analysis from Hugging Face into `datasets/original/`.

Datasets:
1. xRouteBench (ulab-ai/xRouteBench)
   - `llm_candidates/train.parquet`: candidate LLM metadata and pricing
   - `llmrouter_generic/train.parquet` & `test.parquet`: generic routing evaluations
2. BANKING77 (PolyAI/banking77)
   - `data/train-00000-of-00001.parquet` & `data/test-00000-of-00001.parquet`
3. SAMSum (original repo Samsung/samsum is currently unavailable/401 on Hugging Face;
   we fall back automatically to the widely used public mirror `knkarthick/samsum`).
   - `train.csv`, `validation.csv`, `test.csv`

All files are saved unchanged under `datasets/original/<dataset_name>/`.
Re-running this script skips files that already exist unless `force=True`.
"""

from pathlib import Path
import shutil
from huggingface_hub import hf_hub_download


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ORIGINAL_DIR = PROJECT_ROOT / "datasets" / "original"


def _download_file(repo_id: str, remote_path: str, local_path: Path, force: bool = False) -> Path:
    """Download a single file from a Hugging Face dataset repo into local_path."""
    local_path.parent.mkdir(parents=True, exist_ok=True)
    if local_path.exists() and not force:
        print(f"  [SKIP] Already exists: {local_path.relative_to(PROJECT_ROOT)}")
        return local_path

    print(f"  [GET ] {repo_id} :: {remote_path}")
    cached_path = hf_hub_download(
        repo_id=repo_id,
        filename=remote_path,
        repo_type="dataset",
        force_download=force,
    )
    shutil.copy2(cached_path, local_path)
    size_mb = local_path.stat().st_size / (1024 * 1024)
    print(f"  [SAVE] {local_path.relative_to(PROJECT_ROOT)} ({size_mb:.2f} MB)")
    return local_path


def download_all_datasets(force: bool = False) -> dict:
    """Download xRouteBench, BANKING77, and SAMSum into datasets/original/."""
    print("=" * 70)
    print("STEP 1: DOWNLOADING ORIGINAL DATASETS FROM HUGGING FACE")
    print("=" * 70)

    downloaded = {}

    # 1. xRouteBench (candidate pool + generic routing benchmark splits)
    print("\n[1/3] Downloading xRouteBench (ulab-ai/xRouteBench)...")
    xb_dir = ORIGINAL_DIR / "xroutebench"
    downloaded["xroutebench"] = {
        "candidates": _download_file("ulab-ai/xRouteBench", "llm_candidates/train.parquet", xb_dir / "llm_candidates_train.parquet", force),
        "generic_train": _download_file("ulab-ai/xRouteBench", "llmrouter_generic/train.parquet", xb_dir / "llmrouter_generic_train.parquet", force),
        "generic_test": _download_file("ulab-ai/xRouteBench", "llmrouter_generic/test.parquet", xb_dir / "llmrouter_generic_test.parquet", force),
        "readme": _download_file("ulab-ai/xRouteBench", "README.md", xb_dir / "README.md", force),
    }

    # 2. BANKING77 (parquet files directly available in PolyAI/banking77)
    print("\n[2/3] Downloading BANKING77 (PolyAI/banking77)...")
    b77_dir = ORIGINAL_DIR / "banking77"
    downloaded["banking77"] = {
        "train": _download_file("PolyAI/banking77", "data/train-00000-of-00001.parquet", b77_dir / "train.parquet", force),
        "test": _download_file("PolyAI/banking77", "data/test-00000-of-00001.parquet", b77_dir / "test.parquet", force),
        "readme": _download_file("PolyAI/banking77", "README.md", b77_dir / "README.md", force),
    }

    # 3. SAMSum (try official repo note; download active mirror knkarthick/samsum)
    print("\n[3/3] Downloading SAMSum...")
    print("  [NOTE] Official repo 'Samsung/samsum' is deprecated/unavailable on Hugging Face;")
    print("         using the public mirror 'knkarthick/samsum' (original SAMSum corpus, Gliwa et al., 2019).")
    sam_dir = ORIGINAL_DIR / "samsum"
    downloaded["samsum"] = {
        "train": _download_file("knkarthick/samsum", "train.csv", sam_dir / "train.csv", force),
        "validation": _download_file("knkarthick/samsum", "validation.csv", sam_dir / "validation.csv", force),
        "test": _download_file("knkarthick/samsum", "test.csv", sam_dir / "test.csv", force),
        "readme": _download_file("knkarthick/samsum", "README.md", sam_dir / "README.md", force),
    }

    print("\nAll original datasets are ready in:", ORIGINAL_DIR)
    return downloaded


if __name__ == "__main__":
    download_all_datasets()
