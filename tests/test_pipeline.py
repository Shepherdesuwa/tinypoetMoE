import hashlib
import json
import os
import random
import subprocess
import sys

import pytest
import yaml

from core.runtime import configure_device

configure_device("cpu")

import torch

from configs.loader import ROOT, load
from data.batches import collate, encode_records, make_packs
from data.prepare import group_variants
from model.my_tiny_poemcomposer import ModelConfig, TinyPoetMoE
from model.tokenizer import ADDED, GENRES, load_tokenizer


SMOKE_CHARS = "春眠不觉晓处处闻啼鸟夜来风雨声花落知多少床前明月光疑是地上霜举头望低思故乡"
SMOKE_CHARS += "写一首诗词曲按牌填写体裁五言绝句如梦令天净沙秋江山水云日雪海松高飞竹孔雀，。！：《》"


def cli(*args, success=True, cwd=ROOT, env=None):
    environment = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", **(env or {})}
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/run.py"), *map(str, args)], cwd=cwd, env=environment,
        text=True, capture_output=True, timeout=120,
    )
    assert (result.returncode == 0) == success, result.stdout + result.stderr
    return result.stdout if success else result.stderr


def write_config(path, config):
    path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    temp = tmp_path_factory.mktemp("tiny-poet")
    vocab = temp / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *dict.fromkeys(SMOKE_CHARS)]) + "\n",
                     encoding="utf-8")
    tokenizer = temp / "tokenizer"
    token_config = write_config(temp / "tokenizer.yaml", {
        **load("tokenizer"), "base_vocab": str(vocab), "output": str(tokenizer),
        "sha256": hashlib.sha256(vocab.read_bytes()).hexdigest(), "rare_samples": ["春", "𠮷"],
    })
    summary = json.loads(cli("tokenizer", "--config", token_config, cwd=temp))
    assert summary["rare_samples"]["春"]["round_trip"]
    assert not summary["rare_samples"]["𠮷"]["round_trip"]

    data = temp / "prepared"
    raw = temp / "raw.jsonl"
    rng = random.Random(31)
    alphabet = list(dict.fromkeys(SMOKE_CHARS[:50]))
    rows = []
    for genre in GENRES:
        for _ in range(7):
            rows.append({
                "genre": genre,
                "body": "".join(rng.choices(alphabet, k=21)) + "。",
                "tune": {"ci": "如梦令", "qu": "天净沙"}.get(genre),
                "form": "五言绝句" if genre == "shi" else None,
            })
    rows += [{**rows[0], "body": "<b>" + rows[0]["body"][:-1] + "！</b>"}, {"genre": "shi", "body": "？？"}]
    original = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows) + "invalid json\n"
    raw.write_text(original, encoding="utf-8")
    data_config = write_config(temp / "data.yaml", {
        **load("data"), "kind": "synthetic_smoke", "output": str(data), "tokenizer": str(tokenizer),
        "sources": [{
            "paths": [str(raw)], "format": "jsonl", "origin": "generated fixture", "version": "test-1",
            "license": "fixture", "license_basis": "generated for the unit tests",
        }],
    })
    prep = json.loads(cli("prepare", "--config", data_config))
    assert raw.read_text(encoding="utf-8") == original
    assert prep["exclusions"] == {"duplicate_body": 1, "empty_body": 1, "invalid_json": 1}
    assert prep["sources"][0]["sha256"] == hashlib.sha256(raw.read_bytes()).hexdigest()
    groups = set()
    for split in ("train", "val", "test"):
        records = [json.loads(line) for line in (data / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
        assert all(work["original_body"] == rows[work["source_row"] - 1]["body"] for work in records)
        split_groups = {work["group_id"] for work in records}
        assert not groups & split_groups
        assert {work["genre"] for work in records} == set(GENRES)
        groups.update(split_groups)
    assert sum(item["works"] for item in prep["splits"].values()) == 21
    return temp, tokenizer, data


def small_config(routing):
    return ModelConfig(
        vocab_size=96, n_layer=4, d_model=24, n_head=3, d_head=8, d_ff=32,
        dense_ffn_layers=(1, 3), moe_ffn_layers=(2, 4), max_context=64, routing=routing,
    )


def test_architecture_parameter_counts():
    torch.set_num_threads(1)
    for routing, base, active in (("learned", 46_152_192, 27_277_824), ("fixed", 46_146_048, 27_271_680)):
        model = TinyPoetMoE(ModelConfig(vocab_size=96, routing=routing))
        assert model.lm_head.weight is model.token_embedding.weight
        assert model.parameter_counts() == {"total": base + 96 * 512, "active_per_token": active + 96 * 512}
        assert [i for i, block in enumerate(model.blocks, 1) if block.routing] == [2, 4, 6, 8]
        del model


@pytest.mark.parametrize("routing", ["fixed", "learned"])
def test_causality_boundary_and_expert_gradients(routing):
    torch.set_num_threads(1)
    model = TinyPoetMoE(small_config(routing))
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 0]])
    altered = torch.tensor([[7, 8, 9, 4, 5, 10, 0]])
    genre = torch.tensor([1])
    segments = torch.tensor([[0, 0, 0, 1, 1, 1, -1]])
    labels = ids.clone()
    output = model(ids, genre, labels, segment_ids=segments)
    other = model(altered, genre, segment_ids=segments)
    torch.testing.assert_close(output.logits[:, 3:5], other.logits[:, 3:5])
    assert output.target_tokens == 4
    assert output.router_counts.sum(dim=-1).tolist() == [6, 6]
    if routing == "fixed":
        assert output.router_balance_loss is None
        assert output.router_counts.tolist() == [[0, 6, 0], [0, 6, 0]]
        mixed = model(ids, torch.tensor([[0, 0, 0, 2, 2, 2, -1]]), segment_ids=segments)
        assert mixed.router_counts.tolist() == [[3, 0, 3], [3, 0, 3]]
        output.loss.backward()
    else:
        assert output.router_balance_loss > 0
        (output.loss + 0.01 * output.router_balance_loss).backward()
    for block, counts in zip(model.blocks[1::2], output.router_counts):
        for expert, count in zip(block.ffn.experts, counts):
            assert all((p.grad is not None) == bool(count) for p in expert.parameters())
        if routing == "learned":
            assert block.ffn.router.weight.grad.abs().sum() > 0


def test_approximate_duplicates_and_cpu_device_guard():
    old = "春眠不觉晓处处闻啼鸟夜来风雨声花落知多少"
    assert group_variants([old, old[:-1] + "长", "床前明月光疑是地上霜举头望明月低头思故乡"], 0.9) == [0, 0, 2]
    rejected = cli("pretrain", "--run-name", "reserved-gpu-check", "--device", "cuda:0", success=False)
    assert "Physical GPU 0 is reserved" in rejected
    rejected = cli("pretrain", "--run-name", "reserved-gpu-check", "--device", "cuda:1", env={"CUDA_VISIBLE_DEVICES": "0,1"}, success=False)
    assert "Physical GPU 0 is reserved" in rejected


def test_sft_targets_and_length_exclusions(artifacts):
    _, directory, _ = artifacts
    tokenizer, _ = load_tokenizer(directory)
    assert tokenizer.additional_special_tokens == ADDED
    row = {"genre": "ci", "tune": "如梦令", "body": "春眠不觉晓。", "work_id": "ok"}
    rows = [row, {**row, "work_id": "long", "body": "明月" * 32}]
    sequences, report = encode_records(rows, "sft", tokenizer, 32)
    assert len(report["exclusions"]) == 1
    excluded = report["exclusions"][0]
    assert excluded["work_id"] == "long" and excluded["tokens"] > 64
    assert excluded["reason"] == "exceeds_context_length"
    batch, targets = collate(make_packs(sequences, 32), tokenizer.pad_token_id, "cpu")
    seq = sequences["ci"][0]
    assert batch["labels"][0, :seq.answer_start].eq(-100).all()
    assert batch["labels"][0, seq.answer_start:].tolist() == seq.ids[seq.answer_start:]
    assert batch["labels"][0, -1] == tokenizer.convert_tokens_to_ids("<EOT>")
    assert targets == 7


def test_full_cli_pipeline_and_checkpoint(artifacts):
    temp, tokenizer, data = artifacts
    common_model = vars(small_config("learned")).copy()
    common_model.pop("vocab_size")
    model = write_config(temp / "model.yaml", common_model)
    output = temp / "runs"
    config = load("train")
    config.update({
        "model_config": str(model), "device": "cpu", "context_length": 64, "tokenizer": str(tokenizer),
        "output_root": str(output), "data": str(data), "batch_size": 2, "grad_accum": 2, "eval_every": 1,
    })
    config["pretrain"]["token_budget"] = 250
    config["sft"]["epochs"] = 2
    train_file = write_config(temp / "train.yaml", config)
    cli("pretrain-verse", "--config", train_file, "--run-name", "pre", "--routing", "fixed")
    run = output / "pre"
    last = run / "last.pt"
    before = last.read_bytes()
    cli("pretrain-verse", "--config", train_file, "--resume", last, "--routing", "fixed")
    assert last.read_bytes() == before
    config["sft"].update(dropout=0.1, patience=None)
    sft_config = write_config(temp / "regularized-sft.yaml", config)
    cli("sft-step", "--config", sft_config, "--init", run / "best_val.pt", "--run-name", "sft", "--routing", "fixed")
    sft = output / "sft"
    metadata = json.loads((sft / "result.json").read_text(encoding="utf-8"))
    assert metadata["complete"] and metadata["epoch"] == 2 and metadata["run_kind"] == "synthetic_smoke"
    assert json.loads((sft / "run.json").read_text(encoding="utf-8"))["model_config"]["dropout"] == 0.1

    eval_file = write_config(temp / "eval.yaml", {
        **load("eval"), "device": "cpu", "data": str(data), "max_new_tokens": 3, "temperature": 0.0,
    })
    evaluation_path = temp / "test.json"
    checkpoint = sft / "best_val.pt"
    evaluation = json.loads(cli("evaluate", "--config", eval_file, "--checkpoint", checkpoint, "--output", evaluation_path))
    assert evaluation == json.loads(evaluation_path.read_text(encoding="utf-8"))
    assert evaluation["split"] == "test" and evaluation["target_tokens"] == 69 and evaluation["loss"] > 0
    for genre, task in (("shi", "写一首五言绝句。"), ("ci", "按《如梦令》词牌填词。")):
        result = json.loads(cli("generate", "--config", eval_file, "--checkpoint", checkpoint,
                                "--genre", genre, "--task", task))
        assert result["stage"] == "sft" and result["genre"] == genre
        assert result["prompt"] == f"[CLS]<TASK>{task}<ANSWER>"
        assert 0 <= result["generated_tokens"] <= 3
    error = cli("sft-step", "--config", sft_config, "--init", checkpoint, "--run-name", "invalid", success=False)
    assert "compatible pretraining" in error


def test_resume_restores_sampler_optimizer_and_rng(artifacts, monkeypatch):
    from train import train as training

    torch.set_num_threads(1)
    temp, tokenizer, data = artifacts
    fields = vars(small_config("learned")).copy()
    fields.pop("vocab_size")
    fields["dropout"] = 0.1
    config = load("train")
    config.update({
        "model_config": str(write_config(temp / "resume-model.yaml", fields)),
        "device": "cpu", "context_length": 64, "tokenizer": str(tokenizer), "data": str(data),
        "output_root": str(temp / "resume-runs"), "batch_size": 2, "grad_accum": 1, "eval_every": 1,
    })
    config["pretrain"]["token_budget"] = 420
    append = training.append_metrics

    def interrupt(run_dir, entry):
        append(run_dir, entry)
        if entry["event"] == "train" and entry["step"] == 2:
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(training, "append_metrics", interrupt)
        with pytest.raises(KeyboardInterrupt):
            training.train(config, "cpu", "pretrain", run_name="interrupted")
    last = temp / "resume-runs" / "interrupted" / "last.pt"
    restored = training.train(config, "cpu", "pretrain", resume=last)
    uninterrupted = training.train(config, "cpu", "pretrain", run_name="uninterrupted")
    assert (restored / "metrics.jsonl").read_bytes() == (uninterrupted / "metrics.jsonl").read_bytes()
    actual = torch.load(last, weights_only=True, map_location="cpu")
    expected = torch.load(uninterrupted / "last.pt", weights_only=True, map_location="cpu")
    assert actual["state"] == expected["state"]
    for key, tensor in actual["model"].items():
        torch.testing.assert_close(tensor, expected["model"][key], rtol=0, atol=0)


def test_mixed_pretraining_milestones_and_resume(artifacts, monkeypatch):
    from core.checkpoints import read_checkpoint
    from core.files import sha256
    from data.mixed_pretrain import DOMAINS, SCHEMA, PackWriter, packed_dtype
    from train import mixed_pretrain as training
    from train.pretraining import load_pretraining_config

    temp, tokenizer_path, _ = artifacts
    tokenizer, signature = load_tokenizer(tokenizer_path)
    corpus = temp / "packed"
    corpus.mkdir()
    splits = {}
    for split in ("train", "val", "test"):
        splits[split] = {}
        for index, domain in enumerate(DOMAINS):
            path = corpus / f"{split}-{domain}.bin"
            with path.open("wb") as stream:
                writer = PackWriter(stream, 32, tokenizer.pad_token_id)
                for i in range(14):
                    writer.add([2, 5 + index, 11 + i, 12, 13, 14], body_tokens=3, unknown=0)
                splits[split][domain] = writer.summary(path)
            assert path.stat().st_size == splits[split][domain]["packs"] * packed_dtype(32).itemsize
    (corpus / "manifest.json").write_text(json.dumps({
        "schema": SCHEMA, "kind": "corpus", "context_length": 32, "tokenizer_signature": signature,
        "config": {"max_unk_ratio": 0.02}, "splits": splits,
    }), encoding="utf-8")
    fields = vars(small_config("learned")).copy()
    fields.pop("vocab_size")
    output = temp / "mixed-runs"
    config = load_pretraining_config()
    config.pop("continuation")
    config.update({
        "model_config": str(write_config(temp / "mixed-model.yaml", fields)),
        "device": "cpu", "precision": "fp32", "context_length": 32, "tokenizer": str(tokenizer_path),
        "output_root": str(output), "data": str(corpus), "batch_size": 2, "grad_accum": 1, "eval_every": 2,
    })
    config["pretrain"]["token_budget"] = 204
    config["pretrain"]["milestones"] = [60, 120, 204]
    config["pretrain"]["phases"][0]["end"] = 120
    config["pretrain"]["phases"][1]["end"] = 204
    config["pretrain"]["validation_packs_per_domain"] = 1
    append = training.append_metrics

    def interrupt(run_dir, entry):
        append(run_dir, entry)
        if entry["event"] == "train" and entry["phase"] == 2:
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(training, "append_metrics", interrupt)
        with pytest.raises(KeyboardInterrupt):
            training.train_mixed(config, "cpu", run_name="resumed")
    run = output / "resumed"
    first, _, _, _ = read_checkpoint(run / "tokens-120.pt")
    assert first["state"]["input_tokens"] == 120
    resumed = training.train_mixed(config, "cpu", resume=run / "last.pt")
    uninterrupted = training.train_mixed(config, "cpu", run_name="uninterrupted")
    assert resumed["input_tokens"] == 204 and resumed["complete"]
    assert resumed["sampler"] == uninterrupted["sampler"]
    assert resumed["phase_input_tokens"] == uninterrupted["phase_input_tokens"]
    assert sum(resumed["phase_input_tokens"][1].values()) == 84
    assert sha256(run / "tokens-204.pt") == sha256(run / "last.pt")
    restored, _, _, _ = read_checkpoint(run / "last.pt")
    reference, _, _, _ = read_checkpoint(output / "uninterrupted" / "last.pt")
    for name, weights in reference["model"].items():
        torch.testing.assert_close(restored["model"][name], weights, rtol=0, atol=0)

    extended = json.loads(json.dumps(config))
    settings = extended["pretrain"]
    settings["token_budget"] = 300
    settings["phases"].append({**settings["phases"][-1], "end": 300})
    settings["milestones"].append(300)
    optimize = training.optimizer_step
    inherited_steps = []

    def observe(model, optimizer, *args):
        if not inherited_steps:
            inherited_steps.append(max(int(value["step"]) for value in optimizer.state.values()))
            for name, weights in restored["model"].items():
                torch.testing.assert_close(model.state_dict()[name], weights, rtol=0, atol=0)
        return optimize(model, optimizer, *args)

    with monkeypatch.context() as patch:
        patch.setattr(training, "optimizer_step", observe)
        continuation = training.train_mixed(extended, "cpu", extend_from=run / "last.pt", run_name="extended")
    assert inherited_steps == [resumed["optimizer_steps"]]
    assert continuation["input_tokens"] == 300 and continuation["step"] > resumed["step"]
    assert continuation["phase_input_tokens"][:2] == resumed["phase_input_tokens"]
    assert sum(continuation["phase_input_tokens"][2].values()) == 96
    checkpoint = output / "extended" / "last.pt"
    payload, _, _, _ = read_checkpoint(checkpoint)
    assert payload["initial_checkpoint"]["sha256"] == sha256(run / "last.pt")
    assert training.train_mixed(extended, "cpu", resume=checkpoint)["complete"]
