import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from configs.loader import ROOT, load
from core.files import sha256, write_json
from core.runtime import configure_device
from train.pretraining import load_pretraining_config, run_pretraining

configure_device("cpu")

from core import checkpoints
from data.mixed_pretrain import DOMAINS, SCHEMA, PackWriter
from model.tokenizer import build_tokenizer, load_tokenizer
from train import mixed_pretrain


@pytest.fixture
def workflow(tmp_path, monkeypatch):
    plan = load_pretraining_config()
    plan.update(device="cpu", output_root=str(tmp_path))
    directory = tmp_path / "luna"
    calls = []
    interrupted = {}

    def read_checkpoint(path):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["_file_sha256"] = sha256(path)
        return payload, None, None, None

    def train(config, target, *, run_name=None, extend_from=None, resume=None):
        stage = resume.parent if resume else Path(config["output_root"]) / run_name
        calls.append((stage.name, resume, extend_from))
        if resume:
            metadata = checkpoints.run_metadata(stage)
        else:
            stage.mkdir()
            source = None
            if extend_from:
                source = checkpoints.file_provenance(extend_from, read_checkpoint(extend_from)[0])
            metadata = {
                "config": config, "pipeline": mixed_pretrain.SCHEMA, "stage": "pretrain", "run_kind": "corpus",
                "run_id": stage.name, "data_signature": "corpus", "tokenizer_signature": "vocab",
                "initial_checkpoint": source,
            }
            write_json(stage / "run.json", metadata)
            if interrupted.get(stage.name) == "before_checkpoint":
                del interrupted[stage.name]
                (stage / "metrics.jsonl").write_text("partial log\n", encoding="utf-8")
                raise KeyboardInterrupt

        result = {"complete": True, "input_tokens": config["pretrain"]["token_budget"], "step": 8, "best_step": 7}
        if interrupted.pop(stage.name, None) == "after_checkpoint":
            write_json(stage / "last.pt", {**metadata, "state": {**result, "complete": False}})
            raise KeyboardInterrupt
        write_json(stage / "last.pt", {**metadata, "state": result})
        write_json(stage / "best_val.pt", {**metadata, "state": {**result, "step": 7, "complete": False}})
        write_json(stage / "result.json", result)
        return result

    monkeypatch.setattr(checkpoints, "read_checkpoint", read_checkpoint)
    monkeypatch.setattr(mixed_pretrain, "train_mixed", train)
    return plan, directory, calls, interrupted


def test_two_windows_preserve_schedule_and_checkpoint_roles(workflow):
    plan, directory, calls, _ = workflow
    result = run_pretraining(plan, "cpu", "luna")
    first_dir, second_dir = directory / "300m", directory / "500m"
    first = checkpoints.run_metadata(first_dir)
    second = checkpoints.run_metadata(second_dir)

    assert calls == [("300m", None, None), ("500m", None, first_dir / "last.pt")]
    assert result["best_checkpoint"] == str(second_dir / "best_val.pt")
    assert first["initial_checkpoint"] is None
    assert second["initial_checkpoint"]["sha256"] == sha256(first_dir / "last.pt")
    assert first["config"]["batch_size"] == second["config"]["batch_size"] == 32
    assert first["config"]["grad_accum"] == second["config"]["grad_accum"] == 4
    assert first["config"]["pretrain"]["lr"] == 0.0003
    assert second["config"]["pretrain"]["lr"] == 0.0001
    assert first["config"]["pretrain"]["token_budget"] == 300_000_000
    assert second["config"]["pretrain"]["token_budget"] == 500_000_000
    assert [phase["end"] for phase in second["config"]["pretrain"]["phases"]] == [250_000_000, 300_000_000,
                                                                               450_000_000, 500_000_000]

    (second_dir / "last.pt").unlink()
    assert run_pretraining(plan, "cpu", "luna") == result
    assert len(calls) == 2
    with pytest.raises(ValueError, match="differs from the recorded plan"):
        run_pretraining({**plan, "seed": 43}, "cpu", "luna")
    with (first_dir / "last.pt").open("a", encoding="utf-8") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="checkpoint provenance differs"):
        run_pretraining(plan, "cpu", "luna")


@pytest.mark.parametrize("interruption", ["before_checkpoint", "after_checkpoint"])
def test_restart_only_the_interrupted_window(workflow, interruption):
    plan, directory, calls, interrupted = workflow
    interrupted["500m"] = interruption
    with pytest.raises(KeyboardInterrupt):
        run_pretraining(plan, "cpu", "luna")

    run_pretraining(plan, "cpu", "luna")

    assert len(calls) == 3
    assert calls[0] == ("300m", None, None)
    assert calls[1] == ("500m", None, directory / "300m" / "last.pt")
    if interruption == "before_checkpoint":
        assert calls[2] == calls[1]
        saved, = directory.glob(".500m.interrupted-*")
        assert (saved / "metrics.jsonl").read_text(encoding="utf-8") == "partial log\n"
    else:
        assert calls[2] == ("500m", directory / "500m" / "last.pt", None)
        assert not list(directory.glob(".500m.interrupted-*"))


def test_only_one_process_can_start_a_workflow(workflow):
    plan, directory, calls, _ = workflow
    directory.mkdir()
    with (directory / ".workflow.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            run_pretraining(plan, "cpu", "luna")
    assert not calls
    assert not (directory / "plan.json").exists()


def test_pretraining_cli_runs_both_windows_and_reuses_completed_stages(tmp_path):
    vocab = tmp_path / "vocab.txt"
    tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *"春眠不觉晓处处闻啼鸟夜来风雨声花落知多少"]
    vocab.write_text("\n".join(dict.fromkeys(tokens)) + "\n", encoding="utf-8")
    tokenizer_dir = tmp_path / "tokenizer"
    build_tokenizer({**load("tokenizer"), "base_vocab": str(vocab), "output": str(tokenizer_dir),
                     "sha256": sha256(vocab), "rare_samples": ["春"]})
    tokenizer, signature = load_tokenizer(tokenizer_dir)

    data = tmp_path / "packed"
    data.mkdir()
    splits = {}
    for split in ("train", "val", "test"):
        splits[split] = {}
        for index, domain in enumerate(DOMAINS):
            path = data / f"{split}-{domain}.bin"
            with path.open("wb") as stream:
                writer = PackWriter(stream, 32, tokenizer.pad_token_id)
                for offset in range(8):
                    writer.add([2, 5 + index, 11 + offset, 12, 13, 14], body_tokens=3, unknown=0)
                splits[split][domain] = writer.summary(path)
    write_json(data / "manifest.json", {
        "schema": SCHEMA, "kind": "corpus", "context_length": 32, "tokenizer_signature": signature,
        "config": {"max_unk_ratio": 0.02}, "splits": splits,
    })
    model = tmp_path / "model.yaml"
    model.write_text(yaml.safe_dump({
        "n_layer": 4, "d_model": 24, "n_head": 3, "d_head": 8, "d_ff": 32,
        "dense_ffn_layers": [1, 3], "moe_ffn_layers": [2, 4], "max_context": 32,
    }), encoding="utf-8")
    plan = load_pretraining_config()
    plan.update(model_config=str(model), tokenizer=str(tokenizer_dir), data=str(data),
                output_root=str(tmp_path / "outputs"), precision="fp32", context_length=32,
                batch_size=2, grad_accum=1, eval_every=2)
    plan["pretrain"].update(token_budget=203, milestones=[59, 120, 203], validation_packs_per_domain=1)
    plan["continuation"].update(token_budget=299, milestones=[252, 299])
    for config, ends in ((plan["pretrain"], (120, 203)), (plan["continuation"], (252, 299))):
        for phase, end in zip(config["phases"], ends, strict=True):
            phase["end"] = end
    config_path = tmp_path / "pretraining.yaml"
    config_path.write_text(yaml.safe_dump(plan), encoding="utf-8")
    cli = [sys.executable, "-B", str(ROOT / "scripts/run.py"), "pretrain", "--run-name", "smoke", "--device", "cpu",
           "--config", str(config_path)]
    environment = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    result = subprocess.run(cli, cwd=ROOT, env=environment, text=True, capture_output=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr

    directory = tmp_path / "outputs" / "smoke"
    first_last = directory / "300m" / "last.pt"
    selected = directory / "500m" / "best_val.pt"
    initial = checkpoints.run_metadata(selected.parent)["initial_checkpoint"]
    assert initial["path"] == str(first_last) and initial["sha256"] == sha256(first_last)
    assert all(json.loads((stage / "result.json").read_text())["complete"] for stage in (first_last.parent, selected.parent))
    selected_hash = sha256(selected)

    retry = subprocess.run(cli, cwd=ROOT, env=environment, text=True, capture_output=True, timeout=90)
    assert retry.returncode == 0, retry.stdout + retry.stderr
    assert json.loads(retry.stdout)["best_checkpoint"] == str(selected)
    assert sha256(selected) == selected_hash
