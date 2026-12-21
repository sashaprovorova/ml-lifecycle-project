import argparse
import json
from pathlib import Path
from app.llm import OLLAMA_MODEL
from eval.evaluate import evaluate_with_tracking
from pipeline.prepare import prepare
from pipeline.validate import validate
from pipeline.publish import publish

ROOT = Path(__file__).resolve().parents[1]

def evaluate_stage(dataset, prompt_version, model, run_name):
    output_dir=ROOT/"artifacts"/run_name
    manifest_path=ROOT/"artifacts/prepared"/f"{run_name}.json"
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))

    if output_dir.exists():
        required_files=["metrics.json", "predictions.csv", "confusion_matrix.csv", "mlflow_run.json"]

        if not all((output_dir / name).is_file() for name in required_files):
            raise RuntimeError("Existing evaluation is incomplete")

        run_info = json.loads(
            (output_dir / "mlflow_run.json").read_text(encoding="utf-8")
        )

        for key in ["dataset", "prompt_version", "model"]:
            if manifest[key] != run_info["parameters"].get(key):
                raise RuntimeError(f"Parameter mismatch: {key}")

        for key in ["dataset_hash", "prompt_hash", "examples_hash"]:
            if manifest.get(key) != run_info["tags"].get(key):
                raise RuntimeError(f"Hash mismatch: {key}")

        metrics = json.loads(
            (output_dir / "metrics.json").read_text(encoding="utf-8")
        )

        for key, value in metrics.items():
            if value is not None and value != run_info["metrics"].get(key):
                raise RuntimeError(f"Metric mismatch: {key}")

        print("Reusing existing evaluation")

        return metrics

    return evaluate_with_tracking(
        dataset, prompt_version, model, run_name
    )


def run_pipeline(dataset, prompt_version, model, run_name):
    print("\n--- PREPARE ---")
    prepare(dataset, prompt_version, model, run_name)

    print("\n--- EVALUATE ---")
    evaluate_stage(dataset, prompt_version, model, run_name)

    print("\n--- VALIDATE ---")
    passed = validate(run_name)

    if not passed:
        print("\nPipeline completed: release blocked")
        return False

    print("\n--- PUBLISH ---")
    publish(run_name)

    print("\nPipeline completed: release published")

    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", choices=["eval_v1", "eval_v2"], default="eval_v2")
    parser.add_argument("--prompt", choices=["baseline", "candidate", "candidate_v2", "candidate_v3"], default="candidate_v3")
    parser.add_argument("--model", default=OLLAMA_MODEL)
    parser.add_argument("--run-name", required=True)

    args = parser.parse_args()

    if not run_pipeline(args.dataset, args.prompt, args.model, args.run_name):
        raise SystemExit(1)