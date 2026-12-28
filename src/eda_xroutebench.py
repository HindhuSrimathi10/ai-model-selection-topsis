"""
eda_xroutebench.py
------------------
Preprocesses and performs Exploratory Data Analysis (EDA) on xRouteBench
(ulab-ai/xRouteBench: `llm_candidates` + `llmrouter_generic`).

Important methodological note:
- Performance scores in `llmrouter_generic` reflect generic NLP, math,
  reasoning, and coding benchmarks (13 tasks, 5 metric types).
- They must NOT be treated as BANKING77 classification accuracy or
  SAMSum summarization quality.

Outputs:
- Cleaned CSVs in `datasets/cleaned/`:
  * xroutebench_candidates_cleaned.csv
  * xroutebench_generic_cleaned.csv
  * xroutebench_model_summary.csv
- Charts in `visualizations/`:
  * xb_01_model_performance.png
  * xb_02_model_pricing.png
  * xb_03_model_latency.png
  * xb_04_perf_cost_latency_tradeoff.png
  * xb_05_task_performance_heatmap.png
- Returns a dictionary of real computed metrics for the Word report.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ORIG_DIR = PROJECT_ROOT / "datasets" / "original" / "xroutebench"
CLEAN_DIR = PROJECT_ROOT / "datasets" / "cleaned"
VIZ_DIR = PROJECT_ROOT / "visualizations"

PROVIDER_COLORS = {
    "NVIDIA": "#76B900",
    "Together": "#2563EB",
}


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


def _parse_size_to_billions(size_str: str) -> float:
    """Convert size strings like '7B', '46.7B', '140.6B' into numeric billions."""
    if pd.isna(size_str):
        return np.nan
    s = str(size_str).strip().upper().replace("B", "")
    try:
        return float(s)
    except ValueError:
        return np.nan


def run_xroutebench_eda() -> dict:
    """Execute inspection, cleaning, statistical summaries, and charts for xRouteBench."""
    _configure_style()
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    VIZ_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("STEP 2A: PREPROCESSING & EDA — xRouteBench (ulab-ai/xRouteBench)")
    print("=" * 70)

    # 1. Load original parquet files
    cand_raw = pd.read_parquet(ORIG_DIR / "llm_candidates_train.parquet")
    gen_train_raw = pd.read_parquet(ORIG_DIR / "llmrouter_generic_train.parquet")
    gen_test_raw = pd.read_parquet(ORIG_DIR / "llmrouter_generic_test.parquet")

    gen_train_raw["split"] = "train"
    gen_test_raw["split"] = "test"
    gen_raw = pd.concat([gen_train_raw, gen_test_raw], ignore_index=True)

    # 2. Record raw dataset diagnostics
    raw_cand_shape = list(cand_raw.shape)
    raw_cand_missing = {k: int(v) for k, v in cand_raw.isna().sum().items()}
    raw_cand_dups = int(cand_raw.duplicated(subset=["model_name"]).sum())

    raw_gen_shape = list(gen_raw.shape)
    raw_gen_train_rows = int(len(gen_train_raw))
    raw_gen_test_rows = int(len(gen_test_raw))
    raw_gen_dtypes = {k: str(v) for k, v in gen_raw.dtypes.items()}
    raw_gen_missing = {k: int(v) for k, v in gen_raw.isna().sum().items()}
    # Check duplicates on key columns (model + task + split + query + embedding_id)
    dup_subset = ["split", "task_name", "model_name", "query", "embedding_id"]
    raw_gen_exact_dups = int(gen_raw.duplicated(subset=dup_subset).sum())

    print(f"Candidates raw shape: {cand_raw.shape} | Duplicate models: {raw_cand_dups}")
    print(f"Generic raw shape: {gen_raw.shape} (train={raw_gen_train_rows:,}, test={raw_gen_test_rows:,})")
    print("Generic missing values:", {k: v for k, v in raw_gen_missing.items() if v > 0})
    print(f"Generic duplicates on {dup_subset}: {raw_gen_exact_dups}")

    # 3. Clean candidate pool metadata
    cand_clean = cand_raw.copy()
    for col in ["model_name", "size", "service", "api_model_id", "description"]:
        if col in cand_clean.columns:
            cand_clean[col] = cand_clean[col].astype(str).str.strip()
    cand_clean["size_billions"] = cand_clean["size"].apply(_parse_size_to_billions)
    cand_clean["input_price_per_1m"] = pd.to_numeric(cand_clean["input_price_per_1m"], errors="coerce")
    cand_clean["output_price_per_1m"] = pd.to_numeric(cand_clean["output_price_per_1m"], errors="coerce")
    cand_clean["avg_price_per_1m"] = (cand_clean["input_price_per_1m"] + cand_clean["output_price_per_1m"]) / 2.0
    cand_clean["output_to_input_price_ratio"] = np.where(
        cand_clean["input_price_per_1m"] > 0,
        cand_clean["output_price_per_1m"] / cand_clean["input_price_per_1m"],
        np.nan,
    )
    cand_clean = cand_clean.drop_duplicates(subset=["model_name"]).reset_index(drop=True)

    # 4. Clean generic benchmark evaluations
    # Note: Do NOT drop rows because `choices` or `task_id` is null — those are
    # legitimately absent for non-multiple-choice or un-indexed tasks.
    gen_clean = gen_raw.copy()
    gen_clean["model_name"] = gen_clean["model_name"].astype(str).str.strip()
    gen_clean["task_name"] = gen_clean["task_name"].astype(str).str.strip()
    gen_clean["metric"] = gen_clean["metric"].astype(str).str.strip()

    # Check data quality anomalies before filtering
    non_positive_latency = int((gen_clean["response_time"] <= 0).sum())
    negative_tokens = int(((gen_clean["input_tokens"] < 0) | (gen_clean["output_tokens"] < 0)).sum())
    empty_responses = int((gen_clean["response"].fillna("").astype(str).str.strip() == "").sum())
    token_sum_mismatch = int((gen_clean["token_num"] != (gen_clean["input_tokens"] + gen_clean["output_tokens"])).sum())
    perf_out_of_bounds = int(((gen_clean["performance"] < 0) | (gen_clean["performance"] > 1)).sum())

    print(
        f"Data quality checks -> non_positive_latency={non_positive_latency}, "
        f"negative_tokens={negative_tokens}, empty_responses={empty_responses}, "
        f"token_sum_mismatch={token_sum_mismatch}, perf_out_of_bounds={perf_out_of_bounds}"
    )

    # Record compact text lengths before omitting bulky raw prompt/response strings in the cleaned CSV
    gen_clean["query_char_len"] = gen_clean["query"].fillna("").astype(str).str.len()
    gen_clean["response_char_len"] = gen_clean["response"].fillna("").astype(str).str.len()
    gen_clean["is_empty_response"] = gen_clean["response"].fillna("").astype(str).str.strip() == ""
    gen_clean["has_choices"] = gen_clean["choices"].notna()

    # Deduplicate if any exact duplicates exist
    if raw_gen_exact_dups > 0:
        gen_clean = gen_clean.drop_duplicates(subset=dup_subset).reset_index(drop=True)

    # Filter invalid numeric rows (only if present)
    gen_clean = gen_clean[
        (gen_clean["input_tokens"] >= 0)
        & (gen_clean["output_tokens"] >= 0)
        & (gen_clean["response_time"] >= 0)
    ].copy()

    # Merge candidate pricing and provider metadata
    gen_clean = gen_clean.merge(
        cand_clean[["model_name", "size", "size_billions", "service", "input_price_per_1m", "output_price_per_1m"]],
        on="model_name",
        how="left",
    )

    # Compute exact estimated query cost using xRouteBench pricing formula
    gen_clean["estimated_cost_usd"] = (
        gen_clean["input_tokens"] * gen_clean["input_price_per_1m"]
        + gen_clean["output_tokens"] * gen_clean["output_price_per_1m"]
    ) / 1_000_000.0

    # Keep a clean, readable tabular dataset (raw text preserved unchanged in datasets/original/)
    cleaned_cols = [
        "split", "task_name", "metric", "task_id", "embedding_id", "has_choices",
        "model_name", "service", "size", "size_billions",
        "input_tokens", "output_tokens", "token_num",
        "query_char_len", "response_char_len", "is_empty_response",
        "response_time", "performance",
        "input_price_per_1m", "output_price_per_1m", "estimated_cost_usd",
    ]
    gen_export = gen_clean[cleaned_cols].copy()

    # Save cleaned datasets
    cand_clean.to_csv(CLEAN_DIR / "xroutebench_candidates_cleaned.csv", index=False, encoding="utf-8")
    gen_export.to_csv(CLEAN_DIR / "xroutebench_generic_cleaned.csv", index=False, encoding="utf-8")

    # 5. Aggregate per-model summary statistics
    model_summary = (
        gen_clean.groupby(["model_name", "service", "size", "size_billions", "input_price_per_1m", "output_price_per_1m"], as_index=False)
        .agg(
            eval_count=("performance", "size"),
            mean_performance=("performance", "mean"),
            std_performance=("performance", "std"),
            median_latency_s=("response_time", "median"),
            mean_latency_s=("response_time", "mean"),
            p95_latency_s=("response_time", lambda s: float(np.percentile(s, 95))),
            mean_input_tokens=("input_tokens", "mean"),
            mean_output_tokens=("output_tokens", "mean"),
            mean_total_tokens=("token_num", "mean"),
            mean_cost_per_query_usd=("estimated_cost_usd", "mean"),
            total_eval_cost_usd=("estimated_cost_usd", "sum"),
            empty_response_rate=("is_empty_response", "mean"),
        )
    )
    model_summary["cost_per_1k_queries_usd"] = model_summary["mean_cost_per_query_usd"] * 1000.0
    model_summary = model_summary.sort_values("mean_performance", ascending=False).reset_index(drop=True)
    model_summary.to_csv(CLEAN_DIR / "xroutebench_model_summary.csv", index=False, encoding="utf-8")

    # Task & metric breakdown
    task_counts = gen_clean["task_name"].value_counts().to_dict()
    task_counts = {k: int(v) for k, v in task_counts.items()}
    metric_counts = gen_clean["metric"].value_counts().to_dict()
    metric_counts = {k: int(v) for k, v in metric_counts.items()}
    service_counts = cand_clean["service"].value_counts().to_dict()
    service_counts = {k: int(v) for k, v in service_counts.items()}

    # Task x Model pivot for heatmap
    task_pivot = gen_clean.pivot_table(
        index="model_name", columns="task_name", values="performance", aggfunc="mean"
    )
    task_pivot = task_pivot.loc[model_summary["model_name"]]

    # 6. Generate Charts
    print("Generating xRouteBench charts...")
    charts = []

    # --- Chart 1: Model Generic Benchmark Performance ---
    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    df_p = model_summary.sort_values("mean_performance", ascending=True)
    colors = [PROVIDER_COLORS.get(s, "#64748B") for s in df_p["service"]]
    bars = ax.barh(df_p["model_name"], df_p["mean_performance"], color=colors, edgecolor="white", height=0.72)
    for bar, (_, row) in zip(bars, df_p.iterrows()):
        ax.text(
            bar.get_width() + 0.008,
            bar.get_y() + bar.get_height() / 2,
            f"{row['mean_performance']:.3f}  ({row['size']})",
            va="center", fontsize=8.2, color="#1E293B",
        )
    ax.set_xlim(0, min(1.05, df_p["mean_performance"].max() + 0.14))
    ax.set_xlabel("Mean Generic Benchmark Score (0.0 – 1.0 across 13 tasks)")
    ax.set_title("xRouteBench: Candidate Model Generic Benchmark Performance")
    from matplotlib.patches import Patch
    legend_handles = [Patch(facecolor=c, label=p) for p, c in PROVIDER_COLORS.items()]
    ax.legend(handles=legend_handles, title="Provider", loc="lower right", frameon=True)
    fig.text(
        0.5, 0.005,
        f"Note: Mean over n={int(df_p['eval_count'].iloc[0]):,} generic benchmark queries per model (NOT BANKING77 or SAMSum task scores).",
        ha="center", fontsize=8, color="#475569", style="italic",
    )
    plt.tight_layout(rect=[0, 0.025, 1, 1])
    c1_path = VIZ_DIR / "xb_01_model_performance.png"
    plt.savefig(c1_path)
    plt.close(fig)
    charts.append(str(c1_path.name))

    # --- Chart 2: Input vs Output Pricing per 1M Tokens ---
    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    df_c = model_summary.sort_values("output_price_per_1m", ascending=True)
    y = np.arange(len(df_c))
    h = 0.36
    ax.barh(y - h / 2, df_c["input_price_per_1m"], height=h, color="#3B82F6", label="Input ($/1M tokens)")
    ax.barh(y + h / 2, df_c["output_price_per_1m"], height=h, color="#F97316", label="Output ($/1M tokens)")
    for yi, (_, row) in zip(y, df_c.iterrows()):
        max_p = max(row["input_price_per_1m"], row["output_price_per_1m"])
        label = f"${row['input_price_per_1m']:.2f} / ${row['output_price_per_1m']:.2f}"
        ax.text(max_p + 0.025, yi, label, va="center", fontsize=7.8, color="#1E293B", parse_math=False)
    ax.set_yticks(y)
    ax.set_yticklabels(df_c["model_name"])
    ax.set_xlim(0, df_c[["input_price_per_1m", "output_price_per_1m"]].to_numpy().max() * 1.24)
    ax.set_xlabel("Price (USD per 1 Million Tokens)")
    ax.set_title("xRouteBench: Input vs. Output Token Pricing by Candidate Model")
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    c2_path = VIZ_DIR / "xb_02_model_pricing.png"
    plt.savefig(c2_path)
    plt.close(fig)
    charts.append(str(c2_path.name))

    # --- Chart 3: Latency (Median vs P95) ---
    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    df_l = model_summary.sort_values("median_latency_s", ascending=True)
    y = np.arange(len(df_l))
    ax.hlines(y=y, xmin=df_l["median_latency_s"], xmax=df_l["p95_latency_s"], color="#94A3B8", linewidth=2.2, alpha=0.8)
    ax.scatter(df_l["median_latency_s"], y, color="#0EA5E9", s=65, zorder=3, label="Median Latency (s)")
    ax.scatter(df_l["p95_latency_s"], y, color="#EF4444", s=65, marker="D", zorder=3, label="P95 Latency (s)")
    for yi, (_, row) in zip(y, df_l.iterrows()):
        ax.text(row["p95_latency_s"] + 0.4, yi, f"med={row['median_latency_s']:.2f}s | p95={row['p95_latency_s']:.2f}s", va="center", fontsize=7.6, color="#1E293B")
    ax.set_yticks(y)
    ax.set_yticklabels(df_l["model_name"])
    ax.set_xlim(0, df_l["p95_latency_s"].max() * 1.32)
    ax.set_xlabel("Measured Response Time (seconds)")
    ax.set_title("xRouteBench: Response Latency Spread (Median vs. 95th Percentile)")
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    c3_path = VIZ_DIR / "xb_03_model_latency.png"
    plt.savefig(c3_path)
    plt.close(fig)
    charts.append(str(c3_path.name))

    # --- Chart 4: Performance vs Cost vs Latency Trade-off ---
    fig, ax = plt.subplots(figsize=(11.0, 6.8))
    sizes = 70 + 18 * model_summary["median_latency_s"]
    for svc, grp in model_summary.groupby("service"):
        ax.scatter(
            grp["cost_per_1k_queries_usd"],
            grp["mean_performance"],
            s=70 + 18 * grp["median_latency_s"],
            c=PROVIDER_COLORS.get(svc, "#64748B"),
            alpha=0.82,
            edgecolors="#0F172A",
            linewidth=0.8,
            label=svc,
        )
    # Explicit label offsets to prevent collisions & keep labels inside plot bounds
    custom_offsets = {
        "cogito-v2-1-671b": (-8, 8, "right"),
        "gpt-oss-120b": (8, -2, "left"),
        "llama-3.3-70b-instruct-turbo": (-8, 8, "right"),
        "qwen3-next-80b-a3b-instruct": (-8, -11, "right"),
        "deepseek-v3.1": (-9, 8, "right"),
        "mistral-small-3-24b-instruct": (-8, 6, "right"),
        "gpt-oss-20b": (8, 6, "left"),
        "qwen3-coder-next": (9, -11, "left"),
        "llama-4-maverick": (9, 5, "left"),
        "llama3-70b-instruct": (-9, 5, "right"),
        "gemma-2-9b-it": (-8, 7, "right"),
        "mixtral-8x22b-instruct-v0.1": (-9, -10, "right"),
        "qwen2.5-7b-instruct": (8, 6, "left"),
        "qwen2.5-7b-instruct-turbo": (8, -10, "left"),
        "llama-3-8b-instruct-lite": (8, -9, "left"),
        "rnj-1-instruct": (-8, -9, "right"),
        "mixtral-8x7b-instruct-v0.1": (8, -3, "left"),
        "mistral-7b-instruct-v0.3": (8, -3, "left"),
    }
    for _, row in model_summary.iterrows():
        name = row["model_name"]
        dx, dy, ha = custom_offsets.get(name, (6, 5, "left"))
        ax.annotate(
            name,
            (row["cost_per_1k_queries_usd"], row["mean_performance"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.2,
            ha=ha,
            color="#1E293B",
        )
    from matplotlib.ticker import FixedLocator, FixedFormatter
    ax.set_xscale("log")
    ax.set_xlim(model_summary["cost_per_1k_queries_usd"].min() * 0.80, model_summary["cost_per_1k_queries_usd"].max() * 1.18)
    ticks = [0.02, 0.05, 0.10, 0.20, 0.50]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([f"${t:.2f}" for t in ticks]))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.set_xlabel("Mean Estimated Cost per 1,000 Queries (USD, log scale)")
    ax.set_ylabel("Mean Generic Benchmark Score (0.0 – 1.0)")
    ax.set_title("xRouteBench: Performance vs. Cost Trade-off (Bubble Size = Median Latency)")
    ax.legend(title="Provider", loc="lower right", frameon=True)
    plt.tight_layout()
    c4_path = VIZ_DIR / "xb_04_perf_cost_latency_tradeoff.png"
    plt.savefig(c4_path)
    plt.close(fig)
    charts.append(str(c4_path.name))

    # --- Chart 5: Model × Task Heatmap ---
    fig, ax = plt.subplots(figsize=(12.2, 7.6))
    sns.heatmap(
        task_pivot,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        linewidths=0.4,
        cbar_kws={"label": "Mean Task Score"},
        annot_kws={"size": 7.0},
        ax=ax,
    )
    ax.set_title("xRouteBench: Mean Generic Benchmark Performance by Model and Task")
    ax.set_xlabel("Benchmark Task")
    ax.set_ylabel("Candidate Model (ordered by overall mean score)")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    c5_path = VIZ_DIR / "xb_05_task_performance_heatmap.png"
    plt.savefig(c5_path)
    plt.close(fig)
    charts.append(str(c5_path.name))

    # 7. Extract key findings for reporting (100% real data)
    top_model = model_summary.iloc[0]
    bottom_model = model_summary.iloc[-1]
    cheapest_in = cand_clean.sort_values("input_price_per_1m").iloc[0]
    priciest_in = cand_clean.sort_values("input_price_per_1m", ascending=False).iloc[0]
    priciest_out = cand_clean.sort_values("output_price_per_1m", ascending=False).iloc[0]
    fastest_med = model_summary.sort_values("median_latency_s").iloc[0]
    slowest_med = model_summary.sort_values("median_latency_s", ascending=False).iloc[0]
    highest_p95 = model_summary.sort_values("p95_latency_s", ascending=False).iloc[0]
    asymmetric = cand_clean[cand_clean["input_price_per_1m"] != cand_clean["output_price_per_1m"]]
    lowest_cost_1k = model_summary.sort_values("cost_per_1k_queries_usd").iloc[0]
    highest_cost_1k = model_summary.sort_values("cost_per_1k_queries_usd", ascending=False).iloc[0]

    perf_cost_corr = float(model_summary["mean_performance"].corr(np.log10(model_summary["cost_per_1k_queries_usd"])))
    task_means = gen_clean.groupby("task_name")["performance"].mean().sort_values()

    metrics = {
        "repo_id": "ulab-ai/xRouteBench",
        "configs_used": ["llm_candidates", "llmrouter_generic (train + test)"],
        "raw_candidates_shape": raw_cand_shape,
        "cleaned_candidates_shape": list(cand_clean.shape),
        "raw_candidates_missing": raw_cand_missing,
        "raw_candidates_duplicates": raw_cand_dups,
        "raw_generic_shape": raw_gen_shape,
        "raw_generic_train_rows": raw_gen_train_rows,
        "raw_generic_test_rows": raw_gen_test_rows,
        "cleaned_generic_shape": list(gen_export.shape),
        "raw_generic_dtypes": raw_gen_dtypes,
        "raw_generic_missing": raw_gen_missing,
        "raw_generic_duplicates": raw_gen_exact_dups,
        "quality_checks": {
            "non_positive_latency": non_positive_latency,
            "negative_tokens": negative_tokens,
            "empty_responses": empty_responses,
            "token_sum_mismatch": token_sum_mismatch,
            "perf_out_of_bounds": perf_out_of_bounds,
        },
        "num_models": int(len(cand_clean)),
        "evals_per_model": int(model_summary["eval_count"].iloc[0]),
        "num_tasks": int(len(task_counts)),
        "task_counts": task_counts,
        "metric_counts": metric_counts,
        "service_counts": service_counts,
        "token_stats": {
            "mean_input_tokens": round(float(gen_clean["input_tokens"].mean()), 2),
            "median_input_tokens": round(float(gen_clean["input_tokens"].median()), 2),
            "p95_input_tokens": round(float(np.percentile(gen_clean["input_tokens"], 95)), 2),
            "mean_output_tokens": round(float(gen_clean["output_tokens"].mean()), 2),
            "median_output_tokens": round(float(gen_clean["output_tokens"].median()), 2),
            "p95_output_tokens": round(float(np.percentile(gen_clean["output_tokens"], 95)), 2),
        },
        "latency_stats": {
            "overall_median_s": round(float(gen_clean["response_time"].median()), 3),
            "overall_mean_s": round(float(gen_clean["response_time"].mean()), 3),
            "overall_p95_s": round(float(np.percentile(gen_clean["response_time"], 95)), 3),
            "overall_max_s": round(float(gen_clean["response_time"].max()), 3),
        },
        "key_findings": {
            "top_model": f"{top_model['model_name']} ({top_model['mean_performance']:.3f})",
            "top_model_name": str(top_model["model_name"]),
            "top_model_score": round(float(top_model["mean_performance"]), 4),
            "bottom_model_name": str(bottom_model["model_name"]),
            "bottom_model_score": round(float(bottom_model["mean_performance"]), 4),
            "cheapest_input_model": str(cheapest_in["model_name"]),
            "cheapest_input_price": round(float(cheapest_in["input_price_per_1m"]), 3),
            "priciest_input_model": str(priciest_in["model_name"]),
            "priciest_input_price": round(float(priciest_in["input_price_per_1m"]), 3),
            "priciest_output_model": str(priciest_out["model_name"]),
            "priciest_output_price": round(float(priciest_out["output_price_per_1m"]), 3),
            "input_price_spread_x": round(float(priciest_in["input_price_per_1m"] / cheapest_in["input_price_per_1m"]), 1),
            "output_price_spread_x": round(float(priciest_out["output_price_per_1m"] / cand_clean["output_price_per_1m"].min()), 1),
            "asymmetric_pricing_models": [
                {
                    "model_name": str(r["model_name"]),
                    "input_price": float(r["input_price_per_1m"]),
                    "output_price": float(r["output_price_per_1m"]),
                }
                for _, r in asymmetric.iterrows()
            ],
            "fastest_median_model": str(fastest_med["model_name"]),
            "fastest_median_s": round(float(fastest_med["median_latency_s"]), 3),
            "slowest_median_model": str(slowest_med["model_name"]),
            "slowest_median_s": round(float(slowest_med["median_latency_s"]), 3),
            "highest_p95_model": str(highest_p95["model_name"]),
            "highest_p95_s": round(float(highest_p95["p95_latency_s"]), 3),
            "lowest_cost_1k_model": str(lowest_cost_1k["model_name"]),
            "lowest_cost_1k_usd": round(float(lowest_cost_1k["cost_per_1k_queries_usd"]), 4),
            "highest_cost_1k_model": str(highest_cost_1k["model_name"]),
            "highest_cost_1k_usd": round(float(highest_cost_1k["cost_per_1k_queries_usd"]), 4),
            "perf_logcost_corr": round(perf_cost_corr, 3),
            "hardest_task": str(task_means.index[0]),
            "hardest_task_score": round(float(task_means.iloc[0]), 3),
            "easiest_task": str(task_means.index[-1]),
            "easiest_task_score": round(float(task_means.iloc[-1]), 3),
        },
        "model_summary_records": model_summary.round(4).to_dict(orient="records"),
        "charts": charts,
        "observations": {
            "xb_01_model_performance.png": (
                f"Across all {len(gen_clean):,} generic evaluations ({int(model_summary['eval_count'].iloc[0]):,} per model), "
                f"{top_model['model_name']} achieves the highest mean generic score ({top_model['mean_performance']:.3f}), "
                f"while {bottom_model['model_name']} scores lowest ({bottom_model['mean_performance']:.3f}) — a spread of "
                f"{top_model['mean_performance'] - bottom_model['mean_performance']:.3f}. "
                f"Both NVIDIA- and Together-hosted pools span small (~7B–9B) and large (70B–671B) models, confirming meaningful "
                f"quality diversity for multi-criteria selection."
            ),
            "xb_02_model_pricing.png": (
                f"Input pricing ranges from ${cheapest_in['input_price_per_1m']:.2f} ({cheapest_in['model_name']}) to "
                f"${priciest_in['input_price_per_1m']:.2f} ({priciest_in['model_name']}) per 1M tokens "
                f"({priciest_in['input_price_per_1m'] / cheapest_in['input_price_per_1m']:.1f}× spread), while output pricing "
                f"reaches ${priciest_out['output_price_per_1m']:.2f}/1M ({priciest_out['model_name']}). "
                f"{len(asymmetric)} model(s) have asymmetric input/output pricing — critical when workloads are output-heavy "
                f"(such as summarization) versus input-heavy (such as classification)."
            ),
            "xb_03_model_latency.png": (
                f"Latency is heavily right-skewed: median latency ranges from {fastest_med['median_latency_s']:.2f}s "
                f"({fastest_med['model_name']}) to {slowest_med['median_latency_s']:.2f}s ({slowest_med['model_name']}), "
                f"whereas 95th-percentile tail latency peaks at {highest_p95['p95_latency_s']:.2f}s ({highest_p95['model_name']}). "
                f"This gap confirms that SLA-constrained business workloads should evaluate tail latency (P95) alongside median speed."
            ),
            "xb_04_perf_cost_latency_tradeoff.png": (
                f"Mean estimated cost per 1,000 queries spans from ${lowest_cost_1k['cost_per_1k_queries_usd']:.3f} "
                f"({lowest_cost_1k['model_name']}) to ${highest_cost_1k['cost_per_1k_queries_usd']:.3f} "
                f"({highest_cost_1k['model_name']}). Correlation between mean performance and log10(cost per 1k queries) is "
                f"r = {perf_cost_corr:.3f}, showing that higher cost does not guarantee proportionally better performance or lower latency — "
                f"motivating structured multi-criteria optimization (TOPSIS) instead of picking the cheapest or largest model blindly."
            ),
            "xb_05_task_performance_heatmap.png": (
                f"Model performance varies sharply across the {len(task_counts)} generic benchmark tasks: "
                f"{task_means.index[-1]} has the highest average score ({task_means.iloc[-1]:.3f}), whereas "
                f"{task_means.index[0]} is hardest ({task_means.iloc[0]:.3f}). Strong performance on one benchmark does not transfer "
                f"uniformly to another, reinforcing why generic benchmark scores must not be conflated with domain-specific "
                f"BANKING77 classification accuracy or SAMSum summarization quality."
            ),
        },
    }

    print(f"Saved cleaned xRouteBench datasets to: {CLEAN_DIR}")
    print(f"Saved {len(charts)} xRouteBench charts to: {VIZ_DIR}")
    return metrics


if __name__ == "__main__":
    res = run_xroutebench_eda()
    print("Top model:", res["key_findings"]["top_model"])
