from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]

def distribution_shift(reference, current):
    reference_total = sum(reference.values())
    current_total = sum(current.values())

    if not reference_total or not current_total:
        return None

    labels = set(reference)|set(current)

    return 0.5 * sum(
        abs(reference.get(label, 0)/reference_total-current.get(label, 0)/current_total)
        for label in labels
    )


def check_monitoring(report, reference):
    config = json.loads((ROOT / "config/monitoring.json").read_text())
    alerts = []

    if report["total_requests"] < config["min_requests"]:
        return {"status": "insufficient_data", "alerts": alerts}

    if report["server_error_rate"] > config["server_error_rate_max"]:
        alerts.append("High server error rate")

    latency = report["p95_latency_seconds"]

    if latency is not None and latency > config["p95_latency_max"]:
        alerts.append("High inference latency")

    shift = distribution_shift(reference, report["prediction_distribution"])

    if (
        report["successful_requests"] >= config["min_requests"]
        and shift is not None
        and shift > config["distribution_shift_max"]
    ):
        alerts.append("Prediction distribution drift")

    return {
        "status": "warning" if alerts else "ok",
        "distribution_shift": round(shift, 4) if shift is not None else None,
        "alerts": alerts
    }