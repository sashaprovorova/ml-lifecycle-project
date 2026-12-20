from pathlib import Path
import pandas as pd

data_path = Path("data/raw/renttherunway_final_data.json")
output_path = Path("data/raw/review_pool.csv")

df=pd.read_json(data_path, lines=True)
df=df[["review_text", "fit"]].copy()
df["source_id"]=df.index
df["review_text"]=df["review_text"].str.strip()

df=df.dropna()
df=df[df["review_text"]!=""]
df=df.drop_duplicates(subset="review_text")

sample=df.groupby("fit").sample(n=15, random_state=42)

sample=sample[["source_id", "review_text", "fit"]]
sample.to_csv(output_path, index=False)

print("sample size:", len(sample))
print(sample["fit"].value_counts())
print("saved to:", output_path)
