import json
import time
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from app.llm import classify_review, OLLAMA_MODEL
import argparse


ROOT=Path(__file__).resolve().parents[1]
LABELS=["fit", "small", "large", "insufficient_information"]


def evaluate(dataset, prompt_version, model, run_name):
    dataset_path=ROOT/f"eval/{dataset}.csv"
    output_dir=ROOT/"artifacts"/run_name
    if output_dir.exists():
        raise FileExistsError(f"Run already exists: {run_name}")
    df=pd.read_csv(dataset_path, keep_default_na=False)
    results=[]

    for _, row in df.iterrows():
        start = time.perf_counter()

        try:
            prediction = classify_review(row["review_text"], prompt_version, model)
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
        "invalid_input_pass_rate": float(invalid["correct"].mean()) if not invalid.empty else None,
        "mean_latency_seconds": float(valid["latency_seconds"].mean()),
        "total_cases": len(results_df)
    }

    prediction_labels = LABELS+sorted(set(valid["predicted_label"])-set(LABELS))
    confusion_matrix = pd.crosstab( valid["expected_label"], valid["predicted_label"]).reindex(index=LABELS, columns=prediction_labels, fill_value=0)
    output_dir.mkdir(parents=True, exist_ok=False)
    results_df.to_csv(output_dir/"predictions.csv", index=False)
    confusion_matrix.to_csv(output_dir/"confusion_matrix.csv")

    with open(output_dir/"metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    print(f"\n{run_name} metrics:")
    print(json.dumps(metrics, indent=4))
    print("\nConfusion matrix:")
    print(confusion_matrix)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", choices=["dev", "eval_v1"], default="dev")
    parser.add_argument("--prompt", choices=["baseline", "candidate"], default="baseline")
    parser.add_argument("--model", default=OLLAMA_MODEL)
    parser.add_argument("--run-name", required=True)

    args = parser.parse_args()

    evaluate(args.dataset, args.prompt, args.model, args.run_name)