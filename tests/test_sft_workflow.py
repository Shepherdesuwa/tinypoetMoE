from contextlib import nullcontext
from importlib import import_module
from pathlib import Path

import pytest

from core.files import sha256, write_json
from core.runtime import configure_device
from train import sft_workflow


@pytest.fixture
def run_files(tmp_path, monkeypatch):
    target = configure_device("cpu")
    training = import_module("train.train")
    evaluation = import_module("eval.eval")
    settings = sft_workflow.load_sft_config()
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    source = tmp_path / "best_val.pt"
    source.write_bytes(b"pretraining weights")
    settings.update(device="cpu", precision="fp32", data=str(tmp_path), output_root=str(tmp_path / "sft"))
    run = tmp_path / "sft" / "demo" / "psi"
    monkeypatch.setattr(sft_workflow, "monitor_progress", lambda _: nullcontext())

    def metadata(config):
        run.mkdir(exist_ok=True)
        write_json(run / "run.json", {
            "run_id": "first-run",
            "config": config,
            "data_signature": sha256(manifest),
            "initial_checkpoint": {"path": str(source), "sha256": sha256(source)},
        })

    def evaluate(config, active, checkpoint, *, output_path):
        assert active == target and config["split"] == "test" and config["data"] == str(tmp_path)
        assert checkpoint == run / "best_val.pt" and output_path == run / "test.json"
        result = {
            "split": "test", "data_signature": sha256(manifest), "checkpoint": {"sha256": sha256(checkpoint)},
            "loss": 1.0,
        }
        write_json(output_path, result, replace=False)
        return result

    monkeypatch.setattr(evaluation, "evaluate", evaluate)
    return settings, target, source, run, training, metadata


def test_luna_sft_resumes_and_checks_saved_test_provenance(run_files, monkeypatch):
    settings, target, source, run, training, metadata = run_files
    calls = []

    def train(config, active, stage, **options):
        calls.append(options)
        assert active == target and stage == "sft"
        assert Path(config["output_root"]) == run.parent
        if "init" in options:
            assert options == {"init": source, "run_name": "psi"}
            metadata(config)
            (run / "last.pt").write_bytes(b"saved training state")
            raise KeyboardInterrupt
        assert options == {"resume": run / "last.pt"}
        (run / "best_val.pt").write_bytes(b"best fine-tuned weights")
        write_json(run / "result.json", {"complete": True})

    monkeypatch.setattr(training, "train", train)
    with pytest.raises(KeyboardInterrupt):
        sft_workflow.run_sft_workflow(settings, target, run_name="demo", init=source)
    complete = sft_workflow.run_sft_workflow(settings, target, run_name="demo", init=source)
    assert complete["test"]["loss"] == 1.0
    summary = run.parent / "summary.json"
    summary.unlink()
    assert sft_workflow.run_sft_workflow(settings, target, run_name="demo", init=source) == complete
    assert summary.is_file()
    assert len(calls) == 2
    source.write_bytes(b"different pretraining weights")
    with pytest.raises(ValueError, match="Checkpoint provenance or configuration differs"):
        sft_workflow.run_sft_workflow(settings, target, run_name="demo", init=source)


def test_luna_sft_archives_run_interrupted_before_first_checkpoint(run_files, monkeypatch):
    settings, target, source, run, training, metadata = run_files
    calls = []

    def train(config, active, stage, **options):
        assert options == {"init": source, "run_name": "psi"}
        metadata(config)
        calls.append(options)
        if len(calls) == 1:
            (run / "metrics.jsonl").write_text("partial run\n", encoding="utf-8")
            raise KeyboardInterrupt
        (run / "best_val.pt").write_bytes(b"best fine-tuned weights")
        write_json(run / "result.json", {"complete": True})

    monkeypatch.setattr(training, "train", train)
    with pytest.raises(KeyboardInterrupt):
        sft_workflow.run_sft_workflow(settings, target, run_name="demo", init=source)
    sft_workflow.run_sft_workflow(settings, target, run_name="demo", init=source)
    assert (run.parent / "psi.interrupted-first-run" / "metrics.jsonl").read_text() == "partial run\n"
    assert (run / "test.json").is_file()
