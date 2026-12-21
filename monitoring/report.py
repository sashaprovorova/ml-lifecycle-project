import argparse
import json
from pathlib import Path
from collections import Counter
import numpy as np
import csv
from monitoring.checks import check_monitoring

ROOT = Path(__file__).resolve().parents[1]


def load_logs(path):
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        start=line.find("{")

        if start==-1:
            continue

        record=json.loads(line[start:])

        if record.get("endpoint") == "/predict":
            records.append(record)

    return records

def load_reference(path):
    with open(path, encoding="utf-8") as file:
        records = csv.DictReader(file)

        return dict(Counter(
            row["predicted_label"]
            for row in records
            if row["expected_label"]!="invalid_input"
            and row["predicted_label"] in {"fit", "small", "large", "insufficient_information"}
        ))


def build_report(records):
    successful=[r for r in records if r["status_code"]==200]
    client_errors=[r for r in records if 400<=r["status_code"]<500]
    server_errors=[r for r in records if r["status_code"]>=500]
    latencies=[r["latency_seconds"] for r in successful]
    prompt_tokens=sum(r.get("prompt_tokens") or 0 for r in records)
    completion_tokens=sum(r.get("completion_tokens") or 0 for r in records)
    predictions = Counter(r["prediction"] for r in successful)
    total = len(records)

    return {
        "total_requests": total,
        "successful_requests": len(successful),
        "client_errors": len(client_errors),
        "server_errors": len(server_errors),
        "success_rate": round(len(successful) / total, 4) if total else None,
        "server_error_rate": round(len(server_errors) / total, 4) if total else None,
        "mean_latency_seconds": round(float(np.mean(latencies)), 3) if latencies else None,
        "p95_latency_seconds": round(float(np.percentile(latencies, 95)), 3) if latencies else None,
        "total_prompt_tokens": prompt_tokens,
        "total_completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prediction_distribution": dict(predictions)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default="logs/api.log")
    parser.add_argument("--reference", default=str(ROOT/"artifacts/qwen_candidate_v3_eval_v2/predictions.csv"))
    args = parser.parse_args()
    records = load_logs(Path(args.log))
    reference = load_reference(Path(args.reference))
    report = build_report(records)
    report["monitoring"] = check_monitoring(report, reference)
    print(json.dumps(report, indent=4))