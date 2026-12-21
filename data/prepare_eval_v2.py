from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

pool_path=ROOT/"data/raw/review_pool_v2.csv"
output_path=ROOT/"eval/eval_v2.csv"

pool=pd.read_csv(pool_path).set_index("source_id")

annotations = [
    (36420, "fit", "borderline"),
    (90425, "fit", "borderline"),
    (148240, "fit", "borderline"),
    (187048, "fit", "borderline"),
    (144628, "fit", "ordinary"),

    (40517, "small", "ordinary"),
    (127475, "small", "ordinary"),
    (83737, "small", "ordinary"),
    (79703, "small", "ordinary"),
    (164626, "small", "borderline"),

    (99377, "large", "ordinary"),
    (99843, "large", "borderline"),
    (92716, "large", "ordinary"),
    (142772, "large", "ordinary"),
    (160470, "large", "ordinary"),

    (91204, "insufficient_information", "ordinary"),
    (83026, "insufficient_information", "borderline"),
    (128575, "insufficient_information", "ordinary")
]

rows = []

for index, (source_id, label, case_type) in enumerate(annotations, start=1):
    review = pool.loc[source_id]

    rows.append({
        "id": f"eval2_{index:02d}",
        "source_id": source_id,
        "review_text": review["review_text"],
        "expected_label": label,
        "source_label": review["fit"],
        "case_type": case_type,
        "source_kind": "dataset_review"
    })

for index, review_text in enumerate(["", "a" * 2001], start=19):
    rows.append({
        "id": f"eval2_{index:02d}",
        "source_id": None,
        "review_text": review_text,
        "expected_label": "invalid_input",
        "source_label": None,
        "case_type": "invalid",
        "source_kind": "synthetic"
    })

df=pd.DataFrame(rows)

if output_path.exists():
    raise FileExistsError("eval_v2 already exists")

df.to_csv(output_path, index=False)

print("Evaluation dataset size:", len(df))
print("\nLabel distribution:")
print(df["expected_label"].value_counts())
print("\nCase distribution:")
print(df["case_type"].value_counts())
print("\nSaved to:", output_path)