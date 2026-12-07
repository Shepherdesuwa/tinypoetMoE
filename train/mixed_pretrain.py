"""Token-budgeted pretraining on packed classical prose and verse."""

import fcntl
import json
import math
import time
import uuid
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from configs.loader import load, project_path
from core.checkpoints import (
    file_provenance, random_state, read_checkpoint, restore_random_state, run_metadata, save_checkpoint,
    snapshot_tokenizer,
)
from core.files import atomic_file, new_directory, write_json
from core.runtime import run_environment, setup_torch
from data.batches import Pack, Sequence
from data.mixed_pretrain import DOMAINS, SCHEMA, PackedCorpus, pack_from_row
from eval.eval import measure
from model.my_tiny_poemcomposer import ModelConfig, TinyPoetMoE
from model.tokenizer import load_tokenizer
from train.train import (
    append_metrics, learning_rate, make_optimizer, optimizer_step, publish_best, trim_metrics, validate_config,
)


def schedule(config):
    settings = config["pretrain"]
    phases = settings["phases"]
    ends = [phase["end"] for phase in phases]
    milestones = settings["milestones"]
    if (
        not ends or any(type(value) is not int or value <= 0 for value in [*ends, *milestones])
        or sorted(set(ends)) != ends or ends[-1] != settings["token_budget"]
        or sorted(set(milestones)) != milestones or not set(ends) <= set(milestones)
        or milestones[-1] != ends[-1]
        or type(settings["validation_packs_per_domain"]) is not int or settings["validation_packs_per_domain"] < 1
    ):
        raise ValueError("Invalid phase ends, checkpoint milestones or validation sample size")
    for phase in phases:
        weights = phase["weights"]
        if set(weights) != set(DOMAINS) or not all(weight > 0 for weight in weights.values()):
            raise ValueError("Phases must specify positive weights for all corpus domains")
        if not math.isclose(sum(weights.values()), 1.0):
            raise ValueError("Each phase's weights must sum to one")
    return phases


class DomainSampler:
    def __init__(self, arrays, seed, state):
        if set(arrays) != set(DOMAINS):
            raise ValueError("The training split must include every domain")
        self.arrays = arrays
        self.seed = seed
        self.state = state
        self.orders = {}

    def draw(self, count, weights, phase_tokens, remaining=None):
        packs = []
        total = sum(phase_tokens.values())
        for _ in range(count):
            if remaining is not None and remaining <= 0:
                break
            domain = max(DOMAINS, key=lambda key: weights[key] * (total + 1) - phase_tokens[key])
            key = DOMAINS.index(domain)
            cursor = self.state[domain]
            rows = self.arrays[domain]
            if cursor["offset"] == len(rows):
                cursor["cycle"] += 1
                cursor["offset"] = 0
            cached = self.orders.get(domain)
            if cached is None or cached[0] != cursor["cycle"]:
                rng = np.random.default_rng(np.random.SeedSequence([self.seed, key, cursor["cycle"]]))
                cached = (cursor["cycle"], rng.permutation(len(rows)))
                self.orders[domain] = cached
            row = rows[cached[1][cursor["offset"]]]
            cursor["offset"] += 1
            pack = pack_from_row(domain, row)
            if remaining is not None and pack.tokens > remaining:
                pack = shorten_pack(pack, remaining)
            if remaining is not None:
                remaining -= pack.tokens
            cursor["repeated_tokens"] += pack.tokens if cursor["cycle"] else 0
            packs.append(pack)
            phase_tokens[domain] += pack.tokens
            total += pack.tokens
        return packs


def shorten_pack(pack, limit):
    works = []
    remaining = limit
    for work in pack.works:
        if remaining <= 0:
            break
        # Starting a work requires a context token and at least one target.
        ids = work.ids[:max(2, remaining)]
        works.append(Sequence(ids, work.answer_start))
        remaining -= len(ids)
    return Pack(pack.genre, works, limit - remaining)


def initial_state(phases):
    return {
        "step": 0, "optimizer_steps": 0, "input_tokens": 0, "target_tokens": 0,
        "domain_input_tokens": dict.fromkeys(DOMAINS, 0),
        "phase_input_tokens": [dict.fromkeys(DOMAINS, 0) for _ in phases],
        "sampler": {domain: {"cycle": 0, "offset": 0, "repeated_tokens": 0} for domain in DOMAINS},
        "best_loss": None, "best_step": None, "complete": False,
        "milestone_steps": {}, "training_seconds": 0.0,
    }


def validation_subset(arrays, cap, seed):
    if set(arrays) != set(DOMAINS):
        raise ValueError("The validation split must include every domain")
    packs = []
    for index, domain in enumerate(DOMAINS):
        rows = arrays[domain]
        rng = np.random.default_rng(np.random.SeedSequence([seed, index, 1]))
        indices = sorted(rng.choice(len(rows), min(len(rows), cap), replace=False))
        packs.extend(pack_from_row(domain, rows[i], body_only=True) for i in indices)
    return packs


def publish_milestone(run_dir, milestone):
    with atomic_file(run_dir / f"tokens-{milestone}.pt") as temp:
        temp.unlink()
        temp.hardlink_to(run_dir / "last.pt")


def read_mixed_checkpoint(path, meta, model_config, data_signature, tokenizer_signature, environment):
    payload, recorded, _, _ = read_checkpoint(path)
    if (
        (payload["stage"], payload["run_kind"], payload["run_id"]) != ("pretrain", "corpus", meta["run_id"])
        or meta.get("pipeline") != SCHEMA or meta["environment"] != environment
        or payload["data_signature"] != data_signature or recorded != model_config
        or payload["tokenizer_signature"] != tokenizer_signature
        or payload["initial_checkpoint"] != meta["initial_checkpoint"]
    ):
        raise ValueError("The checkpoint requires matching model, tokenizer, data, device and run provenance")
    return payload


def extend_state(payload, parent_config, config):
    state = payload["state"]
    previous = parent_config["pretrain"]
    settings = config["pretrain"]
    phase_count = len(previous["phases"])
    if (
        not state["complete"] or not previous["token_budget"] <= state["input_tokens"] <= previous["token_budget"] + 1
        or {**config, "pretrain": previous} != parent_config
        or settings["validation_packs_per_domain"] != previous["validation_packs_per_domain"]
        or settings["phases"][:phase_count] != previous["phases"]
        or settings["milestones"][:len(previous["milestones"])] != previous["milestones"]
        or len(state["phase_input_tokens"]) != phase_count or len(settings["phases"]) <= phase_count
        or settings["phases"][phase_count]["end"] <= state["input_tokens"]
    ):
        raise ValueError("Start from a completed run and append phases and milestones to the original configuration")
    rates = {float(group["lr"]) for group in payload["optimizer"]["param_groups"]}
    if len(rates) != 1 or not 0 <= min(rates) <= settings["lr"]:
        raise ValueError("The continuation peak learning rate must be at least the checkpoint's last rate")
    continuation = {"input_tokens": state["input_tokens"], "step": state["step"],
                    "best_loss": state["best_loss"], "learning_rate": rates.pop(), "previous_phases": phase_count}
    state["phase_input_tokens"].extend(dict.fromkeys(DOMAINS, 0) for _ in settings["phases"][phase_count:])
    state.update(complete=False, best_loss=None, best_step=None, milestone_steps={}, training_seconds=0.0)
    return state, continuation


def train_mixed(config, target, *, resume=None, extend_from=None, run_name=None, benchmark=None):
    if (resume and (run_name or extend_from)) or (
        benchmark is not None and (benchmark < 1 or resume or extend_from or run_name)
    ):
        raise ValueError("Invalid combination of benchmark, resume, extension and run name")
    if run_name is not None and (not run_name or run_name in {".", ".."} or Path(run_name).name != run_name):
        raise ValueError("run-name must be a single directory name")
    if any(path and path.name != "last.pt" for path in (resume, extend_from)):
        raise ValueError("Resume and extension require the run's last.pt checkpoint")

    device, dtype, precision = setup_torch(target, config["seed"], config["precision"])
    tokenizer_path = project_path(config["tokenizer"])
    tokenizer, signature = load_tokenizer(tokenizer_path)
    fields = load("model", project_path(config["model_config"]))
    model_config = ModelConfig(vocab_size=len(tokenizer), **fields)
    validate_config(config, model_config, "pretrain")
    if model_config.routing != "learned":
        raise ValueError("Mixed pretraining requires learned routing")
    phases = schedule(config)
    settings = config["pretrain"]
    corpus = PackedCorpus(project_path(config["data"]), signature, config["context_length"])
    if corpus.manifest["kind"] != "corpus":
        raise ValueError("Mixed pretraining requires a formal prepared corpus")
    train_summary = corpus.manifest["splits"]["train"]
    threshold = corpus.manifest["config"]["max_unk_ratio"]
    failed = {domain: row["unk_ratio"] for domain, row in train_summary.items() if row["unk_ratio"] > threshold}
    if failed:
        raise ValueError(f"Train body [UNK] ratio exceeds {threshold}: {failed}")
    train_arrays = dict(corpus.arrays("train"))
    model = TinyPoetMoE(model_config).to(device)
    optimizer = make_optimizer(model, config, "pretrain")
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda" and dtype == torch.float16)
    state = initial_state(phases)
    sampler = DomainSampler(train_arrays, config["seed"], state["sampler"])
    environment = run_environment(device, precision)
    if benchmark is not None:
        return benchmark_phases(model, optimizer, scaler, config, phases, sampler, tokenizer, device, dtype,
                                benchmark, environment)

    validations = validation_subset(dict(corpus.arrays("val")), settings["validation_packs_per_domain"], config["seed"])
    if resume:
        resume = resume.resolve()
        run_dir = resume.parent
    else:
        run_id = uuid.uuid4().hex
        run_dir = project_path(config["output_root"]) / (run_name or f"pretrain-mixed-{run_id[:12]}")
        metadata = {
            "run_id": run_id, "stage": "pretrain", "run_kind": "corpus", "pipeline": SCHEMA,
            "data_signature": corpus.signature, "tokenizer_signature": signature, "initial_checkpoint": None,
            "config": config, "model_config": asdict(model_config), "environment": environment,
            "parameters": model.parameter_counts(), "evaluation_split": "val",
        }
        if extend_from:
            extend_from = extend_from.resolve()
            parent = run_metadata(extend_from.parent)
            payload = read_mixed_checkpoint(extend_from, parent, model_config, corpus.signature, signature, environment)
            state, metadata["continuation"] = extend_state(payload, parent["config"], config)
            metadata["initial_checkpoint"] = file_provenance(extend_from, payload)
            model.load_state_dict(payload["model"], strict=True)
            optimizer.load_state_dict(payload["optimizer"])
            scaler.load_state_dict(payload["scaler"])
            restore_random_state(payload["rng"], device)
            sampler = DomainSampler(train_arrays, config["seed"], state["sampler"])
            del payload
        with new_directory(run_dir) as temp:
            snapshot_tokenizer(tokenizer_path, temp)
            write_json(temp / "run.json", metadata)
            write_json(temp / "data.json", {
                "manifest": str(corpus.path / "manifest.json"), "sha256": corpus.signature,
                "splits": corpus.manifest["splits"],
                "validation_packs": dict(Counter(pack.genre for pack in validations)),
            })
            (temp / "metrics.jsonl").touch()
    with (run_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            metadata = run_metadata(run_dir)
            if metadata["config"] != config:
                raise ValueError("Resume requires the original mixed run, data, config and device")
            payload = read_mixed_checkpoint(resume, metadata, model_config, corpus.signature, signature, environment)
            model.load_state_dict(payload["model"], strict=True)
            optimizer.load_state_dict(payload["optimizer"])
            scaler.load_state_dict(payload["scaler"])
            state = payload["state"]
            sampler = DomainSampler(train_arrays, config["seed"], state["sampler"])
            restore_random_state(payload["rng"], device)
            trim_metrics(run_dir, state["step"])
            if state["best_step"] == state["step"]:
                publish_best(run_dir)
            for milestone, step in state["milestone_steps"].items():
                if step == state["step"]:
                    publish_milestone(run_dir, milestone)
            del payload

        print(json.dumps({"run_directory": str(run_dir), "parameters": metadata["parameters"],
                          "environment": environment}), flush=True)
        if not state["complete"]:
            train_loop(model, optimizer, scaler, config, phases, state, sampler, tokenizer, device, dtype,
                       run_dir, metadata, validations)
        result = {
            "run_directory": str(run_dir), "stage": "pretrain", "run_kind": "corpus",
            **state, "last_checkpoint": "last.pt", "best_checkpoint": "best_val.pt",
        }
        write_json(run_dir / "result.json", result)
    return result


def draw_groups(sampler, phase, phase_tokens, config, remaining=None):
    groups = []
    for _ in range(config["grad_accum"]):
        if remaining is not None and remaining <= 0:
            break
        group = sampler.draw(config["batch_size"], phase["weights"], phase_tokens, remaining)
        groups.append(group)
        if remaining is not None:
            remaining -= sum(pack.tokens for pack in group)
    return groups


def benchmark_phases(model, optimizer, scaler, config, phases, sampler, tokenizer, device, dtype, steps, environment):
    reports = []
    for phase_index, phase in enumerate(phases, 1):
        totals = dict.fromkeys(DOMAINS, 0)
        for step in range(1, steps + 1):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            start = time.monotonic()
            groups = draw_groups(sampler, phase, totals, config)
            stats = optimizer_step(model, optimizer, scaler, groups, tokenizer, device, dtype, config)
            elapsed = time.monotonic() - start
            reports.append({
                "phase": phase_index, "step": step, "seconds": elapsed,
                "tokens_per_second": stats["input_tokens"] / elapsed,
                "pack_fill": stats["input_tokens"] / (config["batch_size"] * config["grad_accum"]
                                                     * config["context_length"]),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
                "domain_input_tokens": totals.copy(), **stats,
            })
    return {"run_kind": "benchmark", "environment": environment, "parameters": model.parameter_counts(),
            "batch_size": config["batch_size"], "grad_accum": config["grad_accum"], "updates": reports}


def train_loop(model, optimizer, scaler, config, phases, state, sampler, tokenizer, device, dtype,
               run_dir, metadata, validations):
    settings = config["pretrain"]
    continuation = metadata.get("continuation", {})
    initial_tokens = continuation.get("input_tokens", 0)
    new_budget = settings["token_budget"] - initial_tokens
    first_step = continuation.get("step", 0) + 1
    while not state["complete"]:
        before = state["input_tokens"]
        phase_index = next(index for index, phase in enumerate(phases) if before < phase["end"])
        phase = phases[phase_index]
        step = state["step"] + 1
        start = time.monotonic()
        next_milestone = next(value for value in settings["milestones"] if before < value)
        groups = draw_groups(sampler, phase, state["phase_input_tokens"][phase_index], config, next_milestone - before)
        current = sum(pack.tokens for group in groups for pack in group)
        progress = (before + current - initial_tokens) / new_budget
        rate = learning_rate(progress, config["warmup_fraction"], settings["lr"], settings["min_lr"],
                             warm_start=continuation.get("learning_rate", 0.0))
        for group in optimizer.param_groups:
            group["lr"] = rate
        stats = optimizer_step(model, optimizer, scaler, groups, tokenizer, device, dtype, config)
        elapsed = time.monotonic() - start
        if not stats["optimizer_updated"] or not math.isfinite(stats["loss"]):
            raise RuntimeError("A mixed pretraining optimizer step failed")
        state["step"] = step
        state["optimizer_steps"] += 1
        state["input_tokens"] += stats["input_tokens"]
        state["target_tokens"] += stats["target_tokens"]
        state["training_seconds"] += elapsed
        for group in groups:
            for pack in group:
                state["domain_input_tokens"][pack.genre] += pack.tokens
        state["complete"] = state["input_tokens"] >= settings["token_budget"]
        milestones = [value for value in settings["milestones"] if before < value <= state["input_tokens"]]
        append_metrics(run_dir, {
            "event": "train", "step": step, "phase": phase_index + 1, "lr": rate,
            "total_input_tokens": state["input_tokens"], "domain_input_tokens": state["domain_input_tokens"],
            "repeated_input_tokens": {domain: cursor["repeated_tokens"] for domain, cursor in state["sampler"].items()},
            "tokens_per_second": current / elapsed, **stats,
        })
        if step != first_step and step % config["eval_every"] and not milestones:
            continue
        result = measure(model, validations, tokenizer.pad_token_id, config["batch_size"], device, dtype,
                         domains=DOMAINS)
        # Each phase's routing mix gets evaluated on the very same body-token set.
        improved = state["best_loss"] is None or result["loss"] < state["best_loss"]
        if improved:
            state["best_loss"] = result["loss"]
            state["best_step"] = step
        for milestone in milestones:
            state["milestone_steps"][str(milestone)] = step
        append_metrics(run_dir, {"event": "val", "step": step, "total_input_tokens": state["input_tokens"],
                                 "milestones": milestones, **result})
        save_checkpoint(run_dir / "last.pt", model, optimizer, scaler, state, metadata, device, random_state(device))
        if improved:
            publish_best(run_dir)
        for milestone in milestones:
            publish_milestone(run_dir, milestone)
