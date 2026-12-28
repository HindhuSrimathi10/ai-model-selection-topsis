"""
eda_banking77.py
----------------
Preprocesses and performs Exploratory Data Analysis (EDA) on BANKING77
(PolyAI/banking77), representing a real-world customer enquiry intent
classification workload (77 intent categories).

Outputs:
- Cleaned CSV: `datasets/cleaned/banking77_cleaned.csv`
- Charts in `visualizations/`:
  * b77_01_intent_distribution.png
  * b77_02_query_length_distribution.png
  * b77_03_length_by_intent.png
- Returns a dictionary of real computed metrics for the Word report.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ORIG_DIR = PROJECT_ROOT / "datasets" / "original" / "banking77"
CLEAN_DIR = PROJECT_ROOT / "datasets" / "cleaned"
VIZ_DIR = PROJECT_ROOT / "visualizations"


def _configure_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "font.size": 9,
    })


def _extract_label_names(parquet_path: Path) -> list[str]:
    """Read exact 77 intent names from the Hugging Face Arrow schema metadata."""
    meta = pq.read_table(parquet_path).schema.metadata
    if meta and b"huggingface" in meta:
        hf_info = json.loads(meta[b"huggingface"].decode("utf-8"))
        names = hf_info.get("info", {}).get("features", {}).get("label", {}).get("names")
        if names:
            return list(names)
    return []


def run_banking77_eda() -> dict:
    """Execute inspection, cleaning, statistics, and charts for BANKING77."""
    _configure_style()
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    VIZ_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("STEP 2B: PREPROCESSING & EDA — BANKING77 (PolyAI/banking77)")
    print("=" * 70)

    train_path = ORIG_DIR / "train.parquet"
    test_path = ORIG_DIR / "test.parquet"

    label_names = _extract_label_names(train_path)
    train_raw = pd.read_parquet(train_path)
    test_raw = pd.read_parquet(test_path)

    train_raw["split"] = "train"
    test_raw["split"] = "test"
    df_raw = pd.concat([train_raw, test_raw], ignore_index=True)

    raw_shape = list(df_raw.shape)
    raw_train_rows = int(len(train_raw))
    raw_test_rows = int(len(test_raw))
    raw_dtypes = {k: str(v) for k, v in df_raw.dtypes.items()}
    raw_missing = {k: int(v) for k, v in df_raw.isna().sum().items()}
    raw_dups_within_split = int(df_raw.duplicated(subset=["split", "text", "label"]).sum())
    raw_dups_text_all = int(df_raw.duplicated(subset=["text"]).sum())
    empty_texts = int((df_raw["text"].fillna("").astype(str).str.strip() == "").sum())

    print(f"Raw shape: {df_raw.shape} (train={raw_train_rows:,}, test={raw_test_rows:,})")
    print(f"Decoded intent names: {len(label_names)}")
    print(f"Missing values: {raw_missing} | Empty texts: {empty_texts}")
    print(f"Exact duplicates within split (text+label): {raw_dups_within_split} | Duplicate texts overall: {raw_dups_text_all}")

    # Clean dataset
    df_clean = df_raw.copy()
    df_clean["text"] = df_clean["text"].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    df_clean = df_clean[df_clean["text"] != ""].copy()
    before_dedup = len(df_clean)
    df_clean = df_clean.drop_duplicates(subset=["split", "text", "label"]).reset_index(drop=True)
    dups_removed_actual = int(before_dedup - len(df_clean))
    print(f"Duplicates removed after whitespace normalization (within split): {dups_removed_actual}")

    # Map numeric label IDs to human-readable intent names
    if label_names:
        df_clean["intent_name"] = df_clean["label"].map(lambda idx: label_names[int(idx)])
    else:
        df_clean["intent_name"] = df_clean["label"].astype(str)

    # Add length features useful for workload sizing (approx tokens clearly labeled as heuristic!)
    df_clean["char_len"] = df_clean["text"].str.len()
    df_clean["word_len"] = df_clean["text"].str.split().str.len()
    df_clean["approx_tokens_heuristic"] = (df_clean["char_len"] / 4.0).round(1)

    # Save cleaned dataset
    clean_cols = ["split", "label", "intent_name", "text", "char_len", "word_len", "approx_tokens_heuristic"]
    df_clean = df_clean[clean_cols]
    df_clean.to_csv(CLEAN_DIR / "banking77_cleaned.csv", index=False, encoding="utf-8")

    # Compute real intent & length statistics
    train_df = df_clean[df_clean["split"] == "train"]
    test_df = df_clean[df_clean["split"] == "test"]
    train_intent_counts = train_df["intent_name"].value_counts()
    test_intent_counts = test_df["intent_name"].value_counts()
    all_intent_counts = df_clean["intent_name"].value_counts()

    # Imbalance ratio (max / min)
    imbalance_ratio_train = float(train_intent_counts.max() / train_intent_counts.min())

    # Length stats by intent (minimum count ensured by all 77 intents having >= 40 rows)
    intent_word_med = df_clean.groupby("intent_name")["word_len"].median().sort_values()

    # Charts
    print("Generating BANKING77 charts...")
    charts = []

    # --- Chart 1: Top 15 vs Bottom 15 Intent Counts (Train Split) ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2))
    top15 = train_intent_counts.head(15).sort_values(ascending=True)
    bot15 = train_intent_counts.tail(15).sort_values(ascending=True)

    bars1 = axes[0].barh(top15.index, top15.values, color="#2563EB", edgecolor="white")
    for b in bars1:
        axes[0].text(b.get_width() + 2, b.get_y() + b.get_height() / 2, f"{int(b.get_width())}", va="center", fontsize=8)
    axes[0].set_title("Top 15 Most Frequent Intents (Train)")
    axes[0].set_xlabel("Number of Queries")
    axes[0].set_xlim(0, top15.max() * 1.16)

    bars2 = axes[1].barh(bot15.index, bot15.values, color="#F59E0B", edgecolor="white")
    for b in bars2:
        axes[1].text(b.get_width() + 2, b.get_y() + b.get_height() / 2, f"{int(b.get_width())}", va="center", fontsize=8)
    axes[1].set_title("Bottom 15 Least Frequent Intents (Train)")
    axes[1].set_xlabel("Number of Queries")
    axes[1].set_xlim(0, top15.max() * 1.16)

    fig.suptitle(
        f"BANKING77: Intent Class Distribution (77 Intents | Train n={len(train_df):,} | Test = {int(test_intent_counts.iloc[0])}/intent)",
        fontsize=13, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    c1_path = VIZ_DIR / "b77_01_intent_distribution.png"
    plt.savefig(c1_path)
    plt.close(fig)
    charts.append(str(c1_path.name))

    # --- Chart 2: Query Length Distribution (Words & Characters) ---
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2))
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    sns.histplot(data=df_clean, x="word_len", hue="split", bins=35, kde=True, stat="density", common_norm=False, palette={"train": "#2563EB", "test": "#10B981"}, alpha=0.45, legend=False, ax=axes[0])
    med_w = float(df_clean["word_len"].median())
    p95_w = float(np.percentile(df_clean["word_len"], 95))
    axes[0].axvline(med_w, color="#0F172A", linestyle="--", linewidth=1.3)
    axes[0].axvline(p95_w, color="#EF4444", linestyle=":", linewidth=1.5)
    axes[0].set_title("Query Length Distribution (Words)")
    axes[0].set_xlabel("Words per Query")
    axes[0].set_ylabel("Density")
    axes[0].legend(handles=[
        Patch(facecolor="#2563EB", alpha=0.6, label="Train"),
        Patch(facecolor="#10B981", alpha=0.6, label="Test"),
        Line2D([0], [0], color="#0F172A", linestyle="--", lw=1.3, label=f"Median ({med_w:.0f} words)"),
        Line2D([0], [0], color="#EF4444", linestyle=":", lw=1.5, label=f"P95 ({p95_w:.0f} words)"),
    ], fontsize=8, loc="upper right")

    sns.histplot(data=df_clean, x="char_len", hue="split", bins=35, kde=True, stat="density", common_norm=False, palette={"train": "#2563EB", "test": "#10B981"}, alpha=0.45, legend=False, ax=axes[1])
    med_c = float(df_clean["char_len"].median())
    p95_c = float(np.percentile(df_clean["char_len"], 95))
    axes[1].axvline(med_c, color="#0F172A", linestyle="--", linewidth=1.3)
    axes[1].axvline(p95_c, color="#EF4444", linestyle=":", linewidth=1.5)
    axes[1].set_title("Query Length Distribution (Characters)")
    axes[1].set_xlabel("Characters per Query")
    axes[1].set_ylabel("Density")
    axes[1].legend(handles=[
        Patch(facecolor="#2563EB", alpha=0.6, label="Train"),
        Patch(facecolor="#10B981", alpha=0.6, label="Test"),
        Line2D([0], [0], color="#0F172A", linestyle="--", lw=1.3, label=f"Median ({med_c:.0f} chars)"),
        Line2D([0], [0], color="#EF4444", linestyle=":", lw=1.5, label=f"P95 ({p95_c:.0f} chars)"),
    ], fontsize=8, loc="upper right")

    fig.suptitle(f"BANKING77: Customer Enquiry Length Distribution (n={len(df_clean):,})", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    c2_path = VIZ_DIR / "b77_02_query_length_distribution.png"
    plt.savefig(c2_path)
    plt.close(fig)
    charts.append(str(c2_path.name))

    # --- Chart 3: Shortest vs Longest Intents (Median Query Word Count) ---
    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    short10 = intent_word_med.head(10)
    long10 = intent_word_med.tail(10)
    combined = pd.concat([short10, long10])
    colors = ["#0EA5E9"] * len(short10) + ["#EC4899"] * len(long10)
    bars = ax.barh(combined.index, combined.values, color=colors, edgecolor="white")
    for b in bars:
        ax.text(b.get_width() + 0.25, b.get_y() + b.get_height() / 2, f"{b.get_width():.1f}", va="center", fontsize=8)
    ax.axhline(len(short10) - 0.5, color="#475569", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Median Query Length (words)")
    ax.set_title("BANKING77: Top 10 Shortest vs. Top 10 Longest Intents")
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor="#0EA5E9", label="Shortest 10 Intents"),
        Patch(facecolor="#EC4899", label="Longest 10 Intents"),
    ], loc="lower right", frameon=True)
    plt.tight_layout()
    c3_path = VIZ_DIR / "b77_03_length_by_intent.png"
    plt.savefig(c3_path)
    plt.close(fig)
    charts.append(str(c3_path.name))

    metrics = {
        "repo_id": "PolyAI/banking77",
        "raw_shape": raw_shape,
        "raw_train_rows": raw_train_rows,
        "raw_test_rows": raw_test_rows,
        "cleaned_shape": list(df_clean.shape),
        "cleaned_train_rows": int(len(train_df)),
        "cleaned_test_rows": int(len(test_df)),
        "raw_dtypes": raw_dtypes,
        "raw_missing": raw_missing,
        "empty_texts": empty_texts,
        "duplicates_within_split_removed": dups_removed_actual,
        "duplicate_texts_across_all": raw_dups_text_all,
        "num_intents": int(df_clean["intent_name"].nunique()),
        "intent_stats_train": {
            "min": int(train_intent_counts.min()),
            "max": int(train_intent_counts.max()),
            "mean": round(float(train_intent_counts.mean()), 2),
            "median": round(float(train_intent_counts.median()), 1),
            "std": round(float(train_intent_counts.std()), 2),
            "imbalance_ratio": round(imbalance_ratio_train, 2),
            "most_common": f"{train_intent_counts.index[0]} ({int(train_intent_counts.iloc[0])})",
            "least_common": f"{train_intent_counts.index[-1]} ({int(train_intent_counts.iloc[-1])})",
        },
        "intent_stats_test": {
            "min": int(test_intent_counts.min()),
            "max": int(test_intent_counts.max()),
            "is_perfectly_balanced": bool(test_intent_counts.min() == test_intent_counts.max()),
        },
        "word_len_stats": {
            "mean": round(float(df_clean["word_len"].mean()), 2),
            "median": round(float(df_clean["word_len"].median()), 1),
            "std": round(float(df_clean["word_len"].std()), 2),
            "min": int(df_clean["word_len"].min()),
            "max": int(df_clean["word_len"].max()),
            "p95": round(float(np.percentile(df_clean["word_len"], 95)), 1),
        },
        "char_len_stats": {
            "mean": round(float(df_clean["char_len"].mean()), 2),
            "median": round(float(df_clean["char_len"].median()), 1),
            "min": int(df_clean["char_len"].min()),
            "max": int(df_clean["char_len"].max()),
            "p95": round(float(np.percentile(df_clean["char_len"], 95)), 1),
        },
        "approx_input_tokens_mean": round(float(df_clean["approx_tokens_heuristic"].mean()), 1),
        "approx_input_tokens_p95": round(float(np.percentile(df_clean["approx_tokens_heuristic"], 95)), 1),
        "shortest_intent": f"{intent_word_med.index[0]} ({intent_word_med.iloc[0]:.1f} words)",
        "longest_intent": f"{intent_word_med.index[-1]} ({intent_word_med.iloc[-1]:.1f} words)",
        "charts": charts,
        "observations": {
            "b77_01_intent_distribution.png": (
                f"The training split covers all {df_clean['intent_name'].nunique()} customer enquiry intents with moderate imbalance: "
                f"counts range from {int(train_intent_counts.min())} ({train_intent_counts.index[-1]}) to "
                f"{int(train_intent_counts.max())} ({train_intent_counts.index[0]}), an imbalance ratio of {imbalance_ratio_train:.2f}× "
                f"(mean={train_intent_counts.mean():.1f}, median={train_intent_counts.median():.1f}). "
                f"The test split is {'perfectly balanced' if test_intent_counts.min() == test_intent_counts.max() else 'near-balanced'} "
                f"at {int(test_intent_counts.min())}–{int(test_intent_counts.max())} examples per intent."
            ),
            "b77_02_query_length_distribution.png": (
                f"Customer enquiries are short, averaging {df_clean['word_len'].mean():.1f} words "
                f"(median {df_clean['word_len'].median():.0f}, P95 {np.percentile(df_clean['word_len'], 95):.0f}, max {int(df_clean['word_len'].max())}) "
                f"and {df_clean['char_len'].mean():.1f} characters. Train and test distributions overlap closely, indicating consistent splits. "
                f"At roughly {df_clean['approx_tokens_heuristic'].mean():.1f} estimated input tokens per raw query (heuristic chars/4), "
                f"classification is strongly input-light and requires minimal output tokens (just an intent label)."
            ),
            "b77_03_length_by_intent.png": (
                f"Median query length varies noticeably by intent, from {intent_word_med.iloc[0]:.1f} words "
                f"({intent_word_med.index[0]}) up to {intent_word_med.iloc[-1]:.1f} words ({intent_word_med.index[-1]}). "
                f"Complex dispute or transfer-failure enquiries naturally elicit longer descriptions than simple card or PIN questions."
            ),
        },
    }

    print(f"Saved cleaned BANKING77 dataset to: {CLEAN_DIR / 'banking77_cleaned.csv'}")
    print(f"Saved {len(charts)} BANKING77 charts to: {VIZ_DIR}")
    return metrics


if __name__ == "__main__":
    res = run_banking77_eda()
    print("BANKING77 intents:", res["num_intents"])
