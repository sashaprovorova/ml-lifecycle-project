import json
import pytest
from pipeline import validate, publish
import shutil
from pipeline import prepare, rollback

@pytest.fixture
def test_root(tmp_path, monkeypatch):
    monkeypatch.setattr(validate, "ROOT", tmp_path)
    monkeypatch.setattr(publish, "ROOT", tmp_path)
    config_dir=tmp_path/"config"
    config_dir.mkdir()
    quality_gate={"macro_f1_min": 0.75, "invalid_input_pass_rate_min": 1.0}
    (config_dir/"quality_gate.json").write_text(json.dumps(quality_gate))
    return tmp_path


def write_metrics(root, macro_f1, invalid_input_pass_rate):
    run_dir=root/"artifacts"/"test_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics = {"macro_f1": macro_f1, "invalid_input_pass_rate": invalid_input_pass_rate}
    (run_dir/"metrics.json").write_text(json.dumps(metrics))
    return run_dir


@pytest.mark.parametrize("macro_f1, invalid_rate, expected", [
    (0.85, 1.0, True),
    (0.75, 1.0, True),
    (0.7499, 1.0, False),
    (0.7152, 1.0, False),
    (0.85, 0.5, False),
    (0.85, None, False),
    (1.1, 1.0, False),
    (0.85, 1.1, False),
    ("0.85", 1.0, False)
])
def test_quality_gate(test_root, macro_f1, invalid_rate, expected):
    run_dir=write_metrics(test_root, macro_f1, invalid_rate)
    result=validate.validate("test_run")
    assert result==expected

    report = json.loads((run_dir/"validation.json").read_text())
    assert report["passed"]==expected
    assert report["release_status"]==("approved" if expected else "blocked")


def test_validation_repeatable(test_root):
    run_dir = write_metrics(test_root, 0.85, 1.0)

    validate.validate("test_run")
    first=json.loads((run_dir/"validation.json").read_text())

    validate.validate("test_run")
    second=json.loads((run_dir/"validation.json").read_text())

    assert first==second


def test_publish_blocked(test_root):
    write_metrics(test_root, 0.60, 1.0)
    assert validate.validate("test_run") is False

    with pytest.raises(RuntimeError, match="Publication blocked by quality gate"):
        publish.publish("test_run")

    assert not (test_root/"config"/"active_release.json").exists()


def test_blocked_release_keeps_previous_release(test_root):
    active_release=test_root/"config"/"active_release.json"
    previous_release = {"release_version": "test_previous_release"}
    active_release.write_text(json.dumps(previous_release))
    write_metrics(test_root, 0.60, 1.0)

    assert validate.validate("test_run") is False

    with pytest.raises(RuntimeError, match="Publication blocked by quality gate"):
        publish.publish("test_run")

    assert json.loads(active_release.read_text())==previous_release


def test_publish_and_rollback(test_root, monkeypatch):
    monkeypatch.setattr(prepare, "ROOT", test_root)
    monkeypatch.setattr(rollback, "ROOT", test_root)

    shutil.copytree(
        "prompts",
        test_root / "prompts"
    )

    (test_root / "eval").mkdir()

    shutil.copy(
        "eval/eval_v2.csv",
        test_root / "eval/eval_v2.csv"
    )

    for name, score in [
        ("test_release_v1", 0.85),
        ("test_release_v2", 0.90)
    ]:
        manifest = prepare.prepare(
            "eval_v2", "candidate_v3", "qwen2.5:3b", name
        )

        run_dir = test_root / "artifacts" / name
        run_dir.mkdir(parents=True)

        metrics = {
            "macro_f1": score,
            "invalid_input_pass_rate": 1.0
        }

        run_info = {
            "run_id": f"synthetic_{name}",
            "parameters": {
                key: manifest[key]
                for key in ["dataset", "prompt_version", "model"]
            },
            "tags": {
                "git_commit": "synthetic_test",
                **{
                    key: manifest.get(key)
                    for key in [
                        "dataset_hash",
                        "prompt_hash",
                        "examples_hash"
                    ]
                }
            },
            "metrics": metrics
        }

        (run_dir / "metrics.json").write_text(json.dumps(metrics))
        (run_dir / "mlflow_run.json").write_text(json.dumps(run_info))

        assert validate.validate(name) is True

        publish.publish(name)

        publish.publish(name)

    active_path = test_root / "config/active_release.json"

    assert json.loads(active_path.read_text())[
        "release_version"
    ] == "test_release_v2"

    rollback.rollback("test_release_v1")

    assert json.loads(active_path.read_text())[
        "release_version"
    ] == "test_release_v1"