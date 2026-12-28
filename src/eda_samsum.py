"""
eda_samsum.py
-------------
Preprocesses and performs Exploratory Data Analysis (EDA) on SAMSum
(conversation summarization with human-written summaries).

Source note:
The original Hugging Face repository `Samsung/samsum` is currently unavailable
(401 / Repository Not Found). We use the widely adopted public mirror
`knkarthick/samsum`, containing the original SAMSum splits (train, validation, test).

Outputs:
- Cleaned CSV: `datasets/cleaned/samsum_cleaned.csv`
- Charts in `visualizations/`:
  * sam_01_dialogue_summary_lengths.png
  * sam_02_dialogue_vs_summary_scatter.png
  * sam_03_turns_and_compression.png
- Returns a dictionary of real computed metrics for the Word report.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ORIG_DIR = PROJECT_ROOT / "datasets" / "original" / "samsum"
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


def run_samsum_eda() -> dict:
    """Execute inspection, cleaning, statistics, and charts for SAMSum."""
    _configure_style()
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    VIZ_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("STEP 2C: PREPROCESSING & EDA — SAMSum (knkarthick/samsum mirror)")
    print("=" * 70)

    train_raw = pd.read_csv(ORIG_DIR / "train.csv")
    val_raw = pd.read_csv(ORIG_DIR / "validation.csv")
    test_raw = pd.read_csv(ORIG_DIR / "test.csv")

    train_raw["split"] = "train"
    val_raw["split"] = "validation"
    test_raw["split"] = "test"
    df_raw = pd.concat([train_raw, val_raw, test_raw], ignore_index=True)

    raw_shape = list(df_raw.shape)
    raw_dtypes = {k: str(v) for k, v in df_raw.dtypes.items()}
    raw_missing = {k: int(v) for k, v in df_raw.isna().sum().items()}
    raw_split_counts = {k: int(v) for k, v in df_raw["split"].value_counts().items()}

    raw_dups_id = int(df_raw.duplicated(subset=["id"]).sum())
    raw_dups_pair = int(df_raw.duplicated(subset=["dialogue", "summary"]).sum())
    raw_dups_pair_within = int(df_raw.duplicated(subset=["split", "dialogue", "summary"]).sum())

    print(f"Raw shape: {df_raw.shape} | Splits: {raw_split_counts}")
    print(f"Missing values: {raw_missing}")
    print(f"Duplicate IDs: {raw_dups_id} | Duplicate (dialogue, summary) pairs: {raw_dups_pair} (within split: {raw_dups_pair_within})")

    # Clean dataset
    df_clean = df_raw.copy()
    missing_rows_dropped = int(df_clean[["dialogue", "summary"]].isna().any(axis=1).sum())
    df_clean = df_clean.dropna(subset=["dialogue", "summary"]).copy()

    # Normalize line endings and strip whitespace
    df_clean["dialogue"] = (
        df_clean["dialogue"].astype(str)
        .str.replace("\r\n", "\n", regex=False)
        .str.replace("\r", "\n", regex=False)
        .str.strip()
    )
    df_clean["summary"] = (
        df_clean["summary"].astype(str)
        .str.replace("\r\n", "\n", regex=False)
        .str.replace("\r", "\n", regex=False)
        .str.strip()
    )
    df_clean["id"] = df_clean["id"].astype(str).str.strip()

    # Drop empty rows after stripping
    empty_mask = (df_clean["dialogue"] == "") | (df_clean["summary"] == "")
    empty_rows_dropped = int(empty_mask.sum())
    df_clean = df_clean[~empty_mask].copy()

    # Remove duplicate (dialogue, summary) pairs within each split
    before_dedup = len(df_clean)
    df_clean = df_clean.drop_duplicates(subset=["split", "dialogue", "summary"]).reset_index(drop=True)
    dups_removed = int(before_dedup - len(df_clean))

    # Engineer length & structure features
    df_clean["dialogue_chars"] = df_clean["dialogue"].str.len()
    df_clean["summary_chars"] = df_clean["summary"].str.len()
    df_clean["dialogue_words"] = df_clean["dialogue"].str.split().str.len()
    df_clean["summary_words"] = df_clean["summary"].str.split().str.len()
    df_clean["dialogue_turns"] = df_clean["dialogue"].apply(
        lambda t: sum(1 for line in t.split("\n") if line.strip() != "")
    )
    df_clean["compression_ratio"] = np.where(
        df_clean["dialogue_words"] > 0,
        df_clean["summary_words"] / df_clean["dialogue_words"],
        np.nan,
    )
    df_clean["approx_input_tokens_heuristic"] = (df_clean["dialogue_chars"] / 4.0).round(1)
    df_clean["approx_output_tokens_heuristic"] = (df_clean["summary_chars"] / 4.0).round(1)

    # Save cleaned dataset
    clean_cols = [
        "id", "split", "dialogue", "summary",
        "dialogue_chars", "summary_chars", "dialogue_words", "summary_words",
        "dialogue_turns", "compression_ratio",
        "approx_input_tokens_heuristic", "approx_output_tokens_heuristic",
    ]
    df_clean = df_clean[clean_cols]
    df_clean.to_csv(CLEAN_DIR / "samsum_cleaned.csv", index=False, encoding="utf-8")

    # Correlation between dialogue and summary lengths
    pearson_words = float(df_clean["dialogue_words"].corr(df_clean["summary_words"]))
    spearman_words = float(df_clean["dialogue_words"].corr(df_clean["summary_words"], method="spearman"))

    # Charts
    print("Generating SAMSum charts...")
    charts = []

    # --- Chart 1: Dialogue & Summary Word Length Distributions ---
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2))
    sns.histplot(df_clean["dialogue_words"], bins=45, kde=True, color="#2563EB", alpha=0.55, ax=axes[0])
    d_med = float(df_clean["dialogue_words"].median())
    d_p95 = float(np.percentile(df_clean["dialogue_words"], 95))
    axes[0].axvline(d_med, color="#0F172A", linestyle="--", linewidth=1.3, label=f"Median ({d_med:.0f} words)")
    axes[0].axvline(d_p95, color="#EF4444", linestyle=":", linewidth=1.5, label=f"P95 ({d_p95:.0f} words)")
    axes[0].set_title("Dialogue Length Distribution (Words)")
    axes[0].set_xlabel("Words per Dialogue")
    axes[0].set_ylabel("Count")
    axes[0].set_xlim(0, np.percentile(df_clean["dialogue_words"], 99.5) * 1.05)
    axes[0].legend(fontsize=8)

    sns.histplot(df_clean["summary_words"], bins=40, kde=True, color="#10B981", alpha=0.55, ax=axes[1])
    s_med = float(df_clean["summary_words"].median())
    s_p95 = float(np.percentile(df_clean["summary_words"], 95))
    axes[1].axvline(s_med, color="#0F172A", linestyle="--", linewidth=1.3, label=f"Median ({s_med:.0f} words)")
    axes[1].axvline(s_p95, color="#EF4444", linestyle=":", linewidth=1.5, label=f"P95 ({s_p95:.0f} words)")
    axes[1].set_title("Human Summary Length Distribution (Words)")
    axes[1].set_xlabel("Words per Summary")
    axes[1].set_ylabel("Count")
    axes[1].legend(fontsize=8)

    fig.suptitle(f"SAMSum: Dialogue vs. Summary Length Distributions (n={len(df_clean):,})", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    c1_path = VIZ_DIR / "sam_01_dialogue_summary_lengths.png"
    plt.savefig(c1_path)
    plt.close(fig)
    charts.append(str(c1_path.name))

    # --- Chart 2: Dialogue vs Summary Length Scatter + Trend ---
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    # Plot hexbin for density plus linear regression trendline (clipped visually to 99.5% for clarity)
    x_clip = float(np.percentile(df_clean["dialogue_words"], 99.5))
    y_clip = float(np.percentile(df_clean["summary_words"], 99.5))
    sub = df_clean[(df_clean["dialogue_words"] <= x_clip) & (df_clean["summary_words"] <= y_clip)]
    hb = ax.hexbin(sub["dialogue_words"], sub["summary_words"], gridsize=40, cmap="Blues", mincnt=1)
    cb = fig.colorbar(hb, ax=ax)
    cb.set_label("Number of Conversations")

    # Fit linear trend on full cleaned data
    m, b = np.polyfit(df_clean["dialogue_words"], df_clean["summary_words"], 1)
    xs = np.linspace(0, x_clip, 200)
    ax.plot(xs, m * xs + b, color="#EF4444", linewidth=2.0, linestyle="--", label=f"Trend: y = {m:.3f}x + {b:.2f}")
    ax.set_xlabel("Dialogue Length (words)")
    ax.set_ylabel("Summary Length (words)")
    ax.set_title(f"SAMSum: Dialogue Length vs. Summary Length (Pearson r = {pearson_words:.3f})")
    ax.legend(loc="upper left", frameon=True)
    plt.tight_layout()
    c2_path = VIZ_DIR / "sam_02_dialogue_vs_summary_scatter.png"
    plt.savefig(c2_path)
    plt.close(fig)
    charts.append(str(c2_path.name))

    # --- Chart 3: Dialogue Turns & Compression Ratio ---
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2))
    turn_clip = int(np.percentile(df_clean["dialogue_turns"], 99.5))
    sns.histplot(df_clean[df_clean["dialogue_turns"] <= turn_clip]["dialogue_turns"], discrete=True, color="#8B5CF6", alpha=0.72, ax=axes[0])
    t_med = float(df_clean["dialogue_turns"].median())
    axes[0].axvline(t_med, color="#0F172A", linestyle="--", linewidth=1.3, label=f"Median ({t_med:.0f} turns)")
    axes[0].set_title("Dialogue Turns per Conversation")
    axes[0].set_xlabel("Number of Utterance Turns")
    axes[0].set_ylabel("Count")
    axes[0].legend(fontsize=8)

    cr_clip = float(np.percentile(df_clean["compression_ratio"].dropna(), 99))
    sns.histplot(df_clean[df_clean["compression_ratio"] <= cr_clip]["compression_ratio"], bins=40, kde=True, color="#F97316", alpha=0.6, ax=axes[1])
    cr_med = float(df_clean["compression_ratio"].median())
    axes[1].axvline(cr_med, color="#0F172A", linestyle="--", linewidth=1.3, label=f"Median ({cr_med:.2f})")
    axes[1].set_title("Summary-to-Dialogue Compression Ratio")
    axes[1].set_xlabel("Summary Words / Dialogue Words")
    axes[1].set_ylabel("Count")
    axes[1].legend(fontsize=8)

    fig.suptitle("SAMSum: Conversational Structure & Output-to-Input Ratio", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    c3_path = VIZ_DIR / "sam_03_turns_and_compression.png"
    plt.savefig(c3_path)
    plt.close(fig)
    charts.append(str(c3_path.name))

    metrics = {
        "requested_repo_id": "Samsung/samsum",
        "actual_repo_id": "knkarthick/samsum",
        "source_note": (
            "The official 'Samsung/samsum' repository currently returns 401/Not Found on Hugging Face. "
            "Data was downloaded from the widely used public mirror 'knkarthick/samsum' containing the original SAMSum splits."
        ),
        "raw_shape": raw_shape,
        "raw_split_counts": raw_split_counts,
        "cleaned_shape": list(df_clean.shape),
        "raw_dtypes": raw_dtypes,
        "raw_missing": raw_missing,
        "missing_rows_dropped": missing_rows_dropped,
        "empty_rows_dropped": empty_rows_dropped,
        "raw_dups_id": raw_dups_id,
        "raw_dups_pair": raw_dups_pair,
        "dups_removed_within_split": dups_removed,
        "dialogue_words": {
            "mean": round(float(df_clean["dialogue_words"].mean()), 2),
            "median": round(float(df_clean["dialogue_words"].median()), 1),
            "std": round(float(df_clean["dialogue_words"].std()), 2),
            "min": int(df_clean["dialogue_words"].min()),
            "max": int(df_clean["dialogue_words"].max()),
            "p95": round(float(np.percentile(df_clean["dialogue_words"], 95)), 1),
        },
        "summary_words": {
            "mean": round(float(df_clean["summary_words"].mean()), 2),
            "median": round(float(df_clean["summary_words"].median()), 1),
            "std": round(float(df_clean["summary_words"].std()), 2),
            "min": int(df_clean["summary_words"].min()),
            "max": int(df_clean["summary_words"].max()),
            "p95": round(float(np.percentile(df_clean["summary_words"], 95)), 1),
        },
        "dialogue_turns": {
            "mean": round(float(df_clean["dialogue_turns"].mean()), 2),
            "median": round(float(df_clean["dialogue_turns"].median()), 1),
            "p95": round(float(np.percentile(df_clean["dialogue_turns"], 95)), 1),
            "max": int(df_clean["dialogue_turns"].max()),
        },
        "compression_ratio": {
            "mean": round(float(df_clean["compression_ratio"].mean()), 3),
            "median": round(float(df_clean["compression_ratio"].median()), 3),
            "p95": round(float(np.percentile(df_clean["compression_ratio"].dropna(), 95)), 3),
        },
        "approx_input_tokens_mean": round(float(df_clean["approx_input_tokens_heuristic"].mean()), 1),
        "approx_output_tokens_mean": round(float(df_clean["approx_output_tokens_heuristic"].mean()), 1),
        "correlation_pearson": round(pearson_words, 3),
        "correlation_spearman": round(spearman_words, 3),
        "regression_slope": round(float(m), 4),
        "regression_intercept": round(float(b), 2),
        "charts": charts,
        "observations": {
            "sam_01_dialogue_summary_lengths.png": (
                f"Dialogues average {df_clean['dialogue_words'].mean():.1f} words (median {df_clean['dialogue_words'].median():.0f}, "
                f"P95 {np.percentile(df_clean['dialogue_words'], 95):.0f}, max {int(df_clean['dialogue_words'].max())}), "
                f"while human-written summaries are much more concise at {df_clean['summary_words'].mean():.1f} words on average "
                f"(median {df_clean['summary_words'].median():.0f}, P95 {np.percentile(df_clean['summary_words'], 95):.0f}). "
                f"Both distributions are right-skewed, meaning cost estimates should account for P95 tails rather than only averages."
            ),
            "sam_02_dialogue_vs_summary_scatter.png": (
                f"Dialogue length and summary length show a moderate positive relationship (Pearson r = {pearson_words:.3f}, "
                f"Spearman ρ = {spearman_words:.3f}; linear slope ≈ {m:.3f}). Longer conversations generally produce longer summaries, "
                f"but at a sub-linear rate — summaries remain relatively compact even as dialogues grow."
            ),
            "sam_03_turns_and_compression.png": (
                f"Conversations contain a median of {df_clean['dialogue_turns'].median():.0f} turns "
                f"(mean {df_clean['dialogue_turns'].mean():.1f}, P95 {np.percentile(df_clean['dialogue_turns'], 95):.0f}). "
                f"The median compression ratio is {df_clean['compression_ratio'].median():.2f} "
                f"(mean {df_clean['compression_ratio'].mean():.2f}), confirming roughly a 4:1 input-to-output word ratio. "
                f"For cost optimization, summarization consumes substantially more input AND output tokens than short intent classification."
            ),
        },
    }

    print(f"Saved cleaned SAMSum dataset to: {CLEAN_DIR / 'samsum_cleaned.csv'}")
    print(f"Saved {len(charts)} SAMSum charts to: {VIZ_DIR}")
    return metrics


if __name__ == "__main__":
    res = run_samsum_eda()
    print("SAMSum Pearson r:", res["correlation_pearson"])
