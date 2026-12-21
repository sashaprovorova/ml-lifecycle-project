import os
import json
from pathlib import Path
import mlflow
from app.llm import build_prompt


ROOT=Path(__file__).resolve().parents[1]
PROMPT_NAME="clothing-fit-classifier"
RUNS={"baseline": "qwen_baseline_official", "candidate": "qwen_candidate_official"}


def register_prompts():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))

    registered = []

    for prompt_version, run_name in RUNS.items():
        metadata_path = ROOT/"artifacts"/run_name/"mlflow_run.json"
        run_info = json.loads(metadata_path.read_text(encoding="utf-8"))
        template = build_prompt("{{review_text}}", prompt_version)

        prompt = mlflow.genai.register_prompt(
            name=PROMPT_NAME,
            template=template,
            commit_message=f"Register {prompt_version} prompt",
            tags={
                "prompt_version": prompt_version,
                "source_run_id": run_info["run_id"],
                "git_commit": run_info["tags"]["git_commit"],
                "model": run_info["parameters"]["model"],
                "model_digest": run_info["parameters"]["model_digest"],
                "macro_f1": str(run_info["metrics"]["macro_f1"]),
                "release_status": "blocked"
            }
        )

        uri = f"prompts:/{PROMPT_NAME}/{prompt.version}"

        registered.append({
            "prompt_version": prompt_version,
            "registry_version": prompt.version,
            "uri": uri,
            "source_run_id": run_info["run_id"]
        })

        print(f"Registered {prompt_version}: {uri}")

    output_path = ROOT/"artifacts/prompt_registry.json"

    with open(output_path, "w") as file:
        json.dump(registered, file, indent=4)


if __name__ == "__main__":
    register_prompts()