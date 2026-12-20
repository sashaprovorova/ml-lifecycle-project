import json
import time
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from app.llm import classify_review


ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "eval/eval_v1.csv"
OUTPUT_DIR = ROOT / "artifacts/baseline"
LABELS = ["fit", "small", "large", "insufficient_information"]


def evaluate():
    df=pd.read_csv(DATASET_PATH, keep_default_na=False)
    results=[]

    for _, row in df.iterrows():
        start = time.perf_counter()

        try:
            prediction = classify_review(row["review_text"])
        except ValueError as exc:
            if str(exc)!="Invalid review text":
                raise
            prediction="invalid_input"
        except RuntimeError as exc:
            if not str(exc).startswith("Unexpected model output:"):
                raise
            prediction="invalid_output"

        latency=time.perf_counter()-start
        correct=prediction==row["expected_label"]

        results.append({
            "id": row["id"],
            "review_text": row["review_text"],
            "case_type": row["case_type"],
            "expected_label": row["expected_label"],
            "predicted_label": prediction,
            "correct": correct,
            "latency_seconds": round(latency, 3)
        })

        print(
            f"{row['id']}: "
            f"expected={row['expected_label']}, "
            f"predicted={prediction}, "
            f"correct={correct}",
            flush=True
        )

    results_df=pd.DataFrame(results)
    valid=results_df[results_df["expected_label"]!="invalid_input"]
    invalid=results_df[results_df["expected_label"]=="invalid_input"]

    metrics = {
        "accuracy": float(accuracy_score(
            valid["expected_label"],
            valid["predicted_label"]
        )),
        "macro_f1": float(f1_score(
            valid["expected_label"], valid["predicted_label"],
            labels=LABELS, average="macro", zero_division=0
        )),
        "invalid_input_pass_rate": float(invalid["correct"].mean()),
        "mean_latency_seconds": float(valid["latency_seconds"].mean()),
        "total_cases": len(results_df)
    }

    confusion_matrix = pd.crosstab( valid["expected_label"], valid["predicted_label"])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_DIR / "predictions.csv", index=False)
    confusion_matrix.to_csv(OUTPUT_DIR / "confusion_matrix.csv")

    with open(OUTPUT_DIR / "metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    print("\nBaseline metrics:")
    print(json.dumps(metrics, indent=4))
    print("\nConfusion matrix:")
    print(confusion_matrix)


if __name__ == "__main__":
    evaluate()