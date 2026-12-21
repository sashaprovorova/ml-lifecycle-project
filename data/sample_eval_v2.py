from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

data_path=ROOT/"data/raw/renttherunway_final_data.json"
old_pool_path=ROOT/"data/raw/review_pool.csv"
output_path=ROOT/"data/raw/review_pool_v2.csv"

df=pd.read_json(data_path, lines=True)

df=df[["review_text", "fit"]].copy()
df["source_id"] = df.index
df["review_text"] = df["review_text"].str.strip()

df = df.dropna()
df = df[df["review_text"] != ""]

old_pool = pd.read_csv(old_pool_path)
old_ids = set(old_pool["source_id"])
old_texts = set(old_pool["review_text"].str.strip())

for path in [ROOT/"eval/dev.csv", ROOT/"eval/eval_v1.csv"]:
    previous = pd.read_csv(path)
    old_ids.update(previous["source_id"].dropna().astype(int))

examples = pd.read_json(ROOT/"prompts/examples.jsonl", lines=True)

old_ids.update(examples["source_id"].dropna().astype(int))

df=df[~df["source_id"].isin(old_ids)]
df=df[~df["review_text"].isin(old_texts)]
df=df.drop_duplicates(subset="review_text")
df=df[df["review_text"].str.len().between(30, 500)]

sample=df.groupby("fit").sample(n=12, random_state=43)
sample=sample.sample(frac=1, random_state=43)
sample=sample[["source_id", "review_text", "fit"]]
sample.to_csv(output_path, index=False)

print("Sample size:", len(sample))
print(sample["fit"].value_counts())
print("Overlapping source IDs:", len(set(sample["source_id"]) & old_ids))
print("Saved to:", output_path)