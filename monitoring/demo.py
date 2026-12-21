import json
from monitoring.report import ROOT, load_reference, build_report
from monitoring.checks import check_monitoring

def make_record(prediction, latency=0.4, status_code=200):
    return {"status_code": status_code, "prediction": prediction, "latency_seconds": latency}

reference = load_reference(ROOT/"artifacts/qwen_candidate_v3_eval_v2/predictions.csv")
normal = [ make_record(label) for label, count in reference.items() for _ in range(count * 2)]
drift = [make_record("fit") for _ in range(36)]
slow = [make_record(record["prediction"], latency=6.0) for record in normal]
errors = normal+[make_record(None, status_code=503) for _ in range(5)]
scenarios = { "normal": normal, "distribution_drift": drift, "high_latency": slow, "server_errors": errors}

for name, records in scenarios.items():
    report = build_report(records)
    print(f"\nSimulated scenario: {name}")
    print(json.dumps(check_monitoring(report, reference), indent=4))