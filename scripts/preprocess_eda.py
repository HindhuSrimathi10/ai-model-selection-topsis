"""
preprocess_eda.py
Cleans the raw files, builds the two workload matrices and produces EDA charts.
Run after download_datasets.py.

Outputs to data/processed/ and output/figures/
"""
import pandas as pd, numpy as np, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("data/processed", exist_ok=True)
os.makedirs("output/figures", exist_ok=True)
RNG = np.random.default_rng(42)

# ---------- 1. MODEL TABLE ----------
m = pd.read_csv("data/raw/xroutebench_candidates.csv")

# keep only the fields we need, standardise names
keep = {
    "model":"model_id", "model_name":"model_id",
    "input_price_per_1m":"price_in", "output_price_per_1m":"price_out",
    "response_time":"latency_sec", "performance":"quality"
}
m = m.rename(columns={k:v for k,v in keep.items() if k in m.columns})

need = ["model_id","price_in","price_out","latency_sec","quality"]
missing = [c for c in need if c not in m.columns]
assert not missing, f"Columns missing: {missing} -- inspect the CSV header and update the map."

# coerce numerics, drop rows that cannot be scored
for c in ["price_in","price_out","latency_sec","quality"]:
    m[c] = pd.to_numeric(m[c], errors="coerce")
m = m.dropna(subset=["price_in","price_out","latency_sec","quality"])
m = m[(m.price_in >= 0) & (m.price_out >= 0)]

# blended price for 500 in / 200 out tokens
m["blended_price"] = (500*m.price_in + 200*m.price_out) / 1_000_000

# cost per 100k requests, per workload
VOL = 100_000
m["cost_enquiry"] = VOL * (150*m.price_in + 60*m.price_out) / 1_000_000
m["cost_summary"] = VOL * (900*m.price_in + 250*m.price_out) / 1_000_000

# reliability = consistency of quality across runs (1 - coefficient of variation, clipped)
m["reliability"] = (1 - m.groupby("model_id")["quality"].transform(lambda s: s.std()/max(s.mean(),1e-9))).clip(0,1)
m["reliability"] = m["reliability"].fillna(m["reliability"].median())

m.to_csv("data/processed/models_clean.csv", index=False)

# ---------- 2. TASK SETS ----------
enq = pd.read_csv("data/raw/banking77_test.csv")
enq = enq.drop_duplicates(subset=["text"]).dropna(subset=["text","label"])
enq_s = enq.sample(min(100, len(enq)), random_state=42)
enq_s.to_csv("data/processed/workload_enquiry_sample.csv", index=False)

summ = pd.read_csv("data/raw/samsum_val.csv")
summ = summ.dropna(subset=["dialogue","summary"])
summ = summ[summ.dialogue.str.len() > 50]
summ_s = summ.sample(min(100, len(summ)), random_state=42)
summ_s.to_csv("data/processed/workload_summary_sample.csv", index=False)

# ---------- 3. EDA ----------
plt.rcParams.update({"figure.dpi":130,"font.size":9})

fig, ax = plt.subplots(1,2, figsize=(9,3.6))
ax[0].scatter(m.blended_price, m.quality, s=40)
ax[0].set_xlabel("Blended price per request (USD)"); ax[0].set_ylabel("Quality score")
ax[0].set_title("Price vs quality")
ax[1].scatter(m.latency_sec, m.blended_price, s=40, color="darkorange")
ax[1].set_xlabel("Latency (s)"); ax[1].set_ylabel("Blended price (USD)")
ax[1].set_title("Latency vs price")
plt.tight_layout(); plt.savefig("output/figures/eda_price_quality_latency.png"); plt.close()

fig, ax = plt.subplots(figsize=(7,3.4))
order = m.sort_values("cost_enquiry").model_id
ax.barh(order, m.set_index("model_id").loc[order,"cost_enquiry"], color="steelblue")
ax.set_xlabel("Monthly cost, 100k enquiries (USD)"); ax.set_title("Cost by model - Customer Enquiry")
plt.tight_layout(); plt.savefig("output/figures/eda_cost_enquiry.png"); plt.close()

report = {
  "models_after_cleaning": int(len(m)),
  "quality_min": round(float(m.quality.min()),3), "quality_max": round(float(m.quality.max()),3),
  "price_ratio_max_min": round(float(m.blended_price.max()/max(m.blended_price.min(),1e-9)),1),
  "latency_range_sec": [round(float(m.latency_sec.min()),2), round(float(m.latency_sec.max()),2)],
  "enquiry_rows": int(len(enq_s)), "enquiry_classes": int(enq_s.label.nunique()),
  "summary_rows": int(len(summ_s)),
  "avg_dialogue_chars": int(summ_s.dialogue.str.len().mean()),
}
json.dump(report, open("output/figures/eda_summary.json","w"), indent=2)
print(json.dumps(report, indent=2))
