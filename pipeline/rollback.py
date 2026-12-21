import argparse
import re
from pathlib import Path
from pipeline.publish import publish

ROOT = Path(__file__).resolve().parents[1]


def rollback(run_name):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", run_name):
        raise ValueError("Invalid release name")

    release_path = ROOT/"artifacts/releases"/f"{run_name}.json"
    active_path = ROOT/"config/active_release.json"

    if not active_path.is_file():
        raise RuntimeError("No active release available")

    if not release_path.is_file():
        raise RuntimeError("Release does not exist")

    release = publish(run_name)

    print(f"Rollback completed: {run_name}")

    return release


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    args = parser.parse_args()
    rollback(args.run_name)