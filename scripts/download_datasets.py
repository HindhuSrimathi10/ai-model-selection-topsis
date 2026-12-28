"""
download_datasets.py
Run this on your own machine (needs internet + a Hugging Face account).

pip install datasets pandas
"""
from datasets import load_dataset
import pandas as pd, os

os.makedirs("data/raw", exist_ok=True)

# 1. Model data: xRouteBench (18 open-weight models, prices, latency, quality)
xb = load_dataset("ulab-ai/xRouteBench", "llm_candidates")
cand = xb["train"].to_pandas() if "train" in xb else xb[list(xb.keys())[0]].to_pandas()
cand.to_csv("data/raw/xroutebench_candidates.csv", index=False)
print("models:", cand.shape)

# 2. Customer enquiry (intent classification)
b77 = load_dataset("PolyAI/banking77")
b77["train"].to_pandas().to_csv("data/raw/banking77_train.csv", index=False)
b77["test"].to_pandas().to_csv("data/raw/banking77_test.csv", index=False)
print("banking77:", b77["train"].num_rows, "train /", b77["test"].num_rows, "test")

# 3. Conversation summarisation
sam = load_dataset("Samsung/samsum")
sam["train"].to_pandas().to_csv("data/raw/samsum_train.csv", index=False)
sam["validation"].to_pandas().to_csv("data/raw/samsum_val.csv", index=False)
print("samsum:", sam["train"].num_rows, "train /", sam["validation"].num_rows, "val")

print("\nSaved to data/raw/. Record today's date as the access date in your report.")
