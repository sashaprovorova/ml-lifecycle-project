import os
import subprocess
from pathlib import Path
from datetime import datetime, timezone
from airflow.sdk import DAG, task, Param, get_current_context

def run_command(*args):
    project_python=os.environ["PROJECT_PYTHON"]
    project_root=Path(os.environ["AIRFLOW__CORE__DAGS_FOLDER"]).parent
    result=subprocess.run([project_python, *args], cwd=project_root, capture_output=True, text=True)
    print(result.stdout)

    if result.stderr:
        print(result.stderr)

    result.check_returncode()


with DAG(
    dag_id="clothing_fit_pipeline",
    description="Automated clothing fit LLM evaluation and release",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["llm", "mlops", "clothing-fit"],
    params={
        "dataset": Param("eval_v2", enum=["eval_v1", "eval_v2"]),
        "prompt_version": Param(
            "candidate_v3",
            enum=["baseline", "candidate", "candidate_v2", "candidate_v3"]
        ),
        "model": Param(
            "qwen2.5:3b",
            enum=["qwen2.5:3b", "llama3.2:latest", "llama3:latest"]
        ),
        "run_name": Param(
            "qwen_candidate_v3_airflow",
            type="string",
            pattern="^[a-zA-Z0-9_-]+$"
        )
    }
) as dag:

    @task
    def prepare():
        params=get_current_context()["params"]

        run_command(
            "-m", "pipeline.prepare",
            "--dataset", params["dataset"],
            "--prompt", params["prompt_version"],
            "--model", params["model"],
            "--run-name", params["run_name"]
        )

    @task
    def evaluate():
        params = get_current_context()["params"]

        run_command(
            "-c",
            "import sys; from pipeline.run import evaluate_stage; evaluate_stage(*sys.argv[1:])",
            params["dataset"],
            params["prompt_version"],
            params["model"],
            params["run_name"]
        )

    @task(retries=0)
    def validate():
        params=get_current_context()["params"]
        run_command("-m", "pipeline.validate", "--run-name", params["run_name"])

    @task
    def publish():
        params=get_current_context()["params"]
        run_command("-m", "pipeline.publish", "--run-name", params["run_name"])

    prepare() >> evaluate() >> validate() >> publish()