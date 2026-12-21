import json
import time
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from app.llm import (classify_review, OLLAMA_MODEL, OLLAMA_BASE_URL, OLLAMA_TIMEOUT, TEMPERATURE, SEED, NUM_PREDICT)
import argparse
import os
import hashlib
import subprocess
import platform
import httpx
import mlflow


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
    return metrics

def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def get_git_commit():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()

def get_model_digest(model):
    response=httpx.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=OLLAMA_TIMEOUT)
    response.raise_for_status()

    for item in response.json()["models"]:
        if item["name"] == model:
            return item["digest"]

    raise ValueError(f"Model not found: {model}")

def evaluate_with_tracking(dataset, prompt_version, model, run_name):
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "ml-lifecycle-project")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    dataset_path = ROOT/f"eval/{dataset}.csv"
    prompt_path = ROOT/f"prompts/{prompt_version}.txt"
    examples_path = ROOT/"prompts/examples.jsonl"
    output_dir = ROOT/"artifacts"/run_name

    if output_dir.exists():
        raise FileExistsError(f"Run already exists: {run_name}")

    git_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    git_source_dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--", ".", ":(exclude)artifacts/**"], cwd=ROOT, text=True).strip())

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({
            "model": model,
            "model_digest": get_model_digest(model),
            "prompt_version": prompt_version,
            "dataset": dataset,
            "temperature": TEMPERATURE,
            "seed": SEED,
            "num_predict": NUM_PREDICT,
            "timeout": OLLAMA_TIMEOUT
        })

        mlflow.set_tags({
            "git_commit": get_git_commit(),
            "git_dirty": str(git_dirty),
            "git_source_dirty": str(git_source_dirty),
            "dataset_hash": file_hash(dataset_path),
            "prompt_hash": file_hash(prompt_path),
            "python_version": platform.python_version()
        })

        mlflow.log_artifact(str(dataset_path), "data")
        mlflow.log_artifact(str(prompt_path), "prompts")
        mlflow.log_artifact(str(ROOT / "requirements.txt"), "environment")

        if prompt_version != "baseline":
            mlflow.set_tag("examples_hash", file_hash(examples_path))
            mlflow.log_artifact(str(examples_path), "prompts")

        metrics = evaluate(dataset, prompt_version, model, run_name)
        mlflow.log_metrics({ key: value for key, value in metrics.items() if value is not None})
        recorded_run = mlflow.get_run(run.info.run_id)

        run_info = {
            "run_id": run.info.run_id,
            "experiment_id": run.info.experiment_id,
            "run_name": run_name,
            "parameters": recorded_run.data.params,
            "tags": recorded_run.data.tags,
            "metrics": recorded_run.data.metrics
        }

        with open(output_dir / "mlflow_run.json", "w") as file:
            json.dump(run_info, file, indent=4)

        mlflow.log_artifacts(str(output_dir), "evaluation")
        print(f"\nMLflow run ID: {run.info.run_id}")

    return metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", choices=["dev", "eval_v1", "eval_v2"], default="dev")
    parser.add_argument("--prompt", choices=["baseline", "candidate", "candidate_v2", "candidate_v3"], default="baseline")
    parser.add_argument("--model", default=OLLAMA_MODEL)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--track", action="store_true")

    args = parser.parse_args()

    if args.track:
        evaluate_with_tracking(args.dataset, args.prompt, args.model, args.run_name)
    else:
        evaluate(args.dataset, args.prompt, args.model, args.run_name)