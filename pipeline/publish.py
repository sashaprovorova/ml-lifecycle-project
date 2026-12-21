import argparse
import json
from pathlib import Path
from pipeline.prepare import prepare
from pipeline.validate import validate

ROOT = Path(__file__).resolve().parents[1]

def publish(run_name):
    run_dir=ROOT/"artifacts"/run_name
    validation=json.loads((run_dir/"validation.json").read_text(encoding="utf-8"))

    if not validation["passed"]:
        raise RuntimeError("Publication blocked by quality gate")

    manifest=json.loads((ROOT/"artifacts/prepared"/f"{run_name}.json").read_text(encoding="utf-8"))
    run_info=json.loads((run_dir / "mlflow_run.json").read_text(encoding="utf-8"))

    if manifest["dataset"] not in {"eval_v1", "eval_v2"}:
        raise RuntimeError("Publication requires an evaluation dataset")

    prepare(manifest["dataset"], manifest["prompt_version"], manifest["model"], run_name)

    for key in ["dataset", "prompt_version", "model"]:
        if manifest[key]!=run_info["parameters"].get(key):
            raise RuntimeError(f"Parameter mismatch: {key}")

    for key in ["dataset_hash", "prompt_hash", "examples_hash"]:
        if manifest.get(key)!=run_info["tags"].get(key):
            raise RuntimeError(f"Hash mismatch: {key}")

    metrics=json.loads((run_dir/"metrics.json").read_text(encoding="utf-8"))

    for key, value in metrics.items():
        if value is not None and value != run_info["metrics"].get(key):
            raise RuntimeError(f"Metric mismatch: {key}")

    if not validate(run_name):
        raise RuntimeError("Publication blocked by quality gate")

    release = {
        "release_version": run_name,
        "mlflow_run_id": run_info["run_id"],
        "git_commit": run_info["tags"]["git_commit"],
        "configuration": manifest,
        "parameters": run_info["parameters"],
        "metrics": metrics
    }

    releases_dir=ROOT/"artifacts/releases"
    releases_dir.mkdir(parents=True, exist_ok=True)

    release_path=releases_dir/f"{run_name}.json"
    active_path=ROOT/"config/active_release.json"

    if release_path.exists():
        existing=json.loads(release_path.read_text(encoding="utf-8"))

        if existing!=release:
            raise RuntimeError("Release version already exists")

    else:
        release_path.write_text(json.dumps(release, indent=4), encoding="utf-8")

    temporary_path=active_path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(release, indent=4), encoding="utf-8")
    temporary_path.replace(active_path)
    print(f"Published release: {run_name}")

    return release


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)

    args = parser.parse_args()
    publish(args.run_name)