import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def validate(run_name):
    config_path=ROOT/"config/quality_gate.json"
    output_dir=ROOT/"artifacts"/run_name
    metrics_path= output_dir/"metrics.json"
    config=json.loads(config_path.read_text(encoding="utf-8"))
    metrics=json.loads(metrics_path.read_text(encoding="utf-8"))

    checks = []

    for metric, threshold in [ ("macro_f1", config["macro_f1_min"]), ("invalid_input_pass_rate", config["invalid_input_pass_rate_min"])]:
        value = metrics.get(metric)
        passed = (type(value) in (int, float) and math.isfinite(value) and threshold <= value <= 1.0)
        checks.append({
            "metric": metric,
            "value": value,
            "threshold": threshold,
            "passed": passed
        })

    passed=all(check["passed"] for check in checks)

    result={
        "run_name": run_name,
        "passed": passed,
        "release_status": "approved" if passed else "blocked",
        "checks": checks
    }

    with open(output_dir / "validation.json", "w") as file:
        json.dump(result, file, indent=4)

    print(json.dumps(result, indent=4))

    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)

    args = parser.parse_args()

    if not validate(args.run_name):
        raise SystemExit(1)