import argparse
import json
from pathlib import Path
import pandas as pd
from app.llm import build_prompt, OLLAMA_MODEL, LABELS
from eval.evaluate import file_hash


ROOT = Path(__file__).resolve().parents[1]


def prepare(dataset, prompt_version, model, run_name):
    dataset_path=ROOT/f"eval/{dataset}.csv"
    prompt_path=ROOT/f"prompts/{prompt_version}.txt"
    examples_path=ROOT/"prompts/examples.jsonl"
    config_path=ROOT/"config/quality_gate.json"
    df=pd.read_csv(dataset_path, keep_default_na=False, dtype=str)
    required_columns={"id", "review_text", "expected_label", "case_type"}

    if not required_columns.issubset(df.columns):
        raise ValueError("Missing required dataset columns")

    if df.empty:
        raise ValueError("Dataset is empty")

    if df["id"].duplicated().any() or df["id"].str.strip().eq("").any():
        raise ValueError("Invalid or duplicated case IDs")

    allowed_labels = LABELS|{"invalid_input"}

    if not df["expected_label"].isin(allowed_labels).all():
        raise ValueError("Unknown dataset labels")

    invalid=df["expected_label"]=="invalid_input"
    actual_invalid=df["review_text"].apply(lambda text: not text.strip() or len(text)>2000)

    if not invalid.equals(actual_invalid):
        raise ValueError("Invalid input labels do not match validation rules")

    if dataset in {"eval_v1", "eval_v2"}:
        if len(df) != 20 or invalid.sum() != 2:
            raise ValueError("Unexpected eval_v1 dataset size")

    build_prompt("Test review", prompt_version)

    manifest = {
        "dataset": dataset,
        "dataset_hash": file_hash(dataset_path),
        "prompt_version": prompt_version,
        "prompt_hash": file_hash(prompt_path),
        "model": model,
        "quality_gate_hash": file_hash(config_path),
        "total_cases": len(df),
        "valid_cases": int((~invalid).sum()),
        "invalid_cases": int(invalid.sum()),
        "label_distribution": df["expected_label"].value_counts().to_dict()
    }

    if prompt_version != "baseline":
        manifest["examples_hash"]=file_hash(examples_path)

    output_dir=ROOT/"artifacts/prepared"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path=output_dir/f"{run_name}.json"

    if output_path.exists():
        existing = json.loads(output_path.read_text(encoding="utf-8"))

        if existing != manifest:
            raise ValueError("Preparation metadata has changed")

    else:
        with open(output_path, "w") as file:
            json.dump(manifest, file, indent=4)

    print(json.dumps(manifest, indent=4))
    print(f"\nPreparation completed: {output_path}")

    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", choices=["dev", "eval_v1", "eval_v2"], default="eval_v2")
    parser.add_argument("--prompt", choices=["baseline", "candidate", "candidate_v2", "candidate_v3"], default="candidate_v3")
    parser.add_argument("--model", default=OLLAMA_MODEL)
    parser.add_argument("--run-name", required=True)

    args = parser.parse_args()

    prepare(args.dataset, args.prompt, args.model, args.run_name)