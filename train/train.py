import fcntl
import json
import math
import random
import uuid
from dataclasses import asdict, replace
from pathlib import Path

import torch

from configs.loader import load, project_path
from core.checkpoints import (
    file_provenance, random_state, read_checkpoint, restore_random_state, run_metadata,
    save_checkpoint, snapshot_tokenizer,
)
from core.files import atomic_file, new_directory, sha256, write_json
from core.runtime import run_environment, setup_torch
from data.batches import WeightedPacks, collate, encode_works, load_manifest, make_packs
from data.sft import SCHEMA as STRUCTURED_SFT_SCHEMA
from eval.eval import measure, routing_report
from model.my_tiny_poemcomposer import ModelConfig, TinyPoetMoE
from model.tokenizer import GENRES, load_tokenizer


def validate_config(config, model_config, stage):
    stage_config = config[stage]
    if not 2 <= config["context_length"] <= model_config.max_context:
        raise ValueError("context_length must be between 2 and max_context")
    for key in ("batch_size", "grad_accum", "eval_every"):
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if (not 0 <= config["warmup_fraction"] < 1 or config["gradient_clip"] <= 0
            or config["router_balance_weight"] < 0
            or not 0 <= stage_config["min_lr"] <= stage_config["lr"] or stage_config["lr"] <= 0):
        raise ValueError("Invalid LR, warmup, gradient clipping or router balance configuration")
    for key in (("token_budget",) if stage == "pretrain" else ("epochs",)):
        if not isinstance(stage_config[key], int) or stage_config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if stage == "sft":
        patience = stage_config["patience"]
        if patience is not None and (type(patience) is not int or patience < 1):
            raise ValueError("SFT patience must be a positive integer or null")
    interval = stage_config.get("validation_interval_steps", 0)
    if stage == "sft" and (type(interval) is not int or interval < 0):
        raise ValueError("validation_interval_steps must be a non-negative integer")
    if stage == "sft" and type(stage_config.get("validate_first_step", False)) is not bool:
        raise ValueError("validate_first_step must be a boolean")
    if stage == "sft" and type(stage_config.get("keep_epoch_checkpoints", False)) is not bool:
        raise ValueError("keep_epoch_checkpoints must be a boolean")


def learning_rate(progress, warmup, high, low, *, warm_start=0.0):
    progress = min(progress, 1.0)
    if progress < warmup:
        return warm_start + (high - warm_start) * progress / warmup
    cosine = (1 + math.cos(math.pi * (progress - warmup) / (1 - warmup))) / 2
    return low + (high - low) * cosine


def make_optimizer(model, config, stage):
    groups = [
        {"params": [param for param in model.parameters() if param.ndim >= 2],
         "weight_decay": config["weight_decay"]},
        {"params": [param for param in model.parameters() if param.ndim < 2], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=config[stage]["lr"], eps=config["adamw_epsilon"],
                             betas=tuple(config["adamw_betas"]))


def optimizer_step(model, optimizer, scaler, microbatches, tokenizer, device, dtype, config):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_inputs = sum(pack.tokens for group in microbatches for pack in group)
    total_targets = sum(
        len(sequence.ids) - sequence.answer_start
        for group in microbatches for pack in group for sequence in pack.works
    )
    nll = torch.zeros((), device=device)
    balance = torch.zeros((), device=device)
    counts = torch.zeros((len(model.config.moe_ffn_layers), 3), dtype=torch.long, device=device)
    for packs in microbatches:
        batch, _ = collate(packs, tokenizer.pad_token_id, device)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            output = model(**batch)
        loss = output.nll_sum / total_targets
        if output.router_balance_loss is not None:
            auxiliary = output.router_balance_loss * (sum(pack.tokens for pack in packs) / total_inputs)
            loss = loss + config["router_balance_weight"] * auxiliary
            balance += auxiliary.detach()
        scaler.scale(loss).backward()
        nll += output.nll_sum.detach()
        counts += output.router_counts

    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), config["gradient_clip"], error_if_nonfinite=not scaler.is_enabled(),
    )
    original_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    return {
        "loss": nll.item() / total_targets,
        "router_balance_loss": balance.item() if model.config.routing == "learned" else None,
        "gradient_norm": norm.item() if torch.isfinite(norm) else None,
        "optimizer_updated": scaler.get_scale() >= original_scale,
        "input_tokens": total_inputs,
        "target_tokens": total_targets,
        "routing": routing_report(counts.cpu(), sorted(model.config.moe_ffn_layers)),
    }


def append_metrics(run_dir, entry):
    line = json.dumps(entry, ensure_ascii=False)
    with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


def trim_metrics(run_dir, step):
    path = run_dir / "metrics.jsonl"
    with atomic_file(path) as temp, path.open(encoding="utf-8") as source, temp.open("w", encoding="utf-8") as out:
        for line in source:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                break
            if entry["step"] > step:
                break
            out.write(line)


def publish_best(run_dir):
    best = run_dir / "best_val.pt"
    with atomic_file(best) as temp:
        temp.unlink()
        temp.hardlink_to(run_dir / "last.pt")


def check_coverage(manifest):
    genres = manifest["splits"]["train"]["genres"]
    threshold = manifest["config"]["max_unk_ratio"]
    failed = {genre: item["unk_ratio"] for genre, item in genres.items() if item["unk_ratio"] > threshold}
    if failed:
        raise ValueError(f"Train body [UNK] ratio exceeds {threshold}: {failed}")


def train(config, target, stage, *, init=None, resume=None, run_name=None, overfit=None, routing=None):
    if (resume and (init or run_name)) or (stage == "pretrain" and init) or (stage == "sft" and overfit):
        raise ValueError("Invalid combination of stage, --init, --resume, --run-name and --overfit")
    if stage == "sft" and not (init or resume):
        raise ValueError("SFT requires --init with a pretraining checkpoint")
    if run_name is not None and (not run_name or run_name in {".", ".."} or Path(run_name).name != run_name):
        raise ValueError("run-name must be a single directory name")

    device, dtype, precision = setup_torch(target, config["seed"], config["precision"])
    tokenizer_path = project_path(config["tokenizer"])
    tokenizer, token_signature = load_tokenizer(tokenizer_path)
    fields = load("model", project_path(config["model_config"]))
    if routing is not None:
        fields["routing"] = routing
    sft_dropout = stage == "sft" and "dropout" in config[stage]
    if sft_dropout:
        dropout = config[stage]["dropout"]
        if type(dropout) not in (int, float) or not 0 <= dropout < 1:
            raise ValueError("SFT dropout must be a number in [0, 1)")
        fields["dropout"] = float(dropout)
    model_config = ModelConfig(vocab_size=len(tokenizer), **fields)
    validate_config(config, model_config, stage)
    data_path = project_path(config["data"])
    manifest, data_signature = load_manifest(data_path, token_signature)
    if review_path := config.get("quality_audit"):
        report = json.loads(project_path(review_path).read_text(encoding="utf-8"))
        total = sum(part["works"] for part in manifest["splits"].values())
        if report["dataset_manifest_sha256"] != data_signature or report["full_reviews_verified"] != total:
            raise ValueError("The independent SFT audit does not cover this dataset")
    structured = manifest["schema"] == STRUCTURED_SFT_SCHEMA
    if structured and (stage != "sft" or manifest.get("sft_stage") not in {1, 2} or model_config.routing != "learned"):
        raise ValueError("The structured curriculum requires SFT with learned routing")
    check_coverage(manifest)
    kind = "overfit" if overfit else manifest["kind"]
    if not resume:
        run_id = uuid.uuid4().hex
        run_dir = project_path(config["output_root"]) / (run_name or f"{stage}-{run_id[:12]}")
        if run_dir.exists() or run_dir.is_symlink():
            raise FileExistsError(f"Run directory already exists: {run_dir}")
    else:
        resume = Path(resume).resolve()
        if resume.name != "last.pt":
            raise ValueError("Resume requires the run's last.pt checkpoint")
        run_dir = resume.parent

    initial_checkpoint = None
    initial_payload = None
    if init:
        if (expected_hash := manifest.get("initial_sft_checkpoint_sha256")) and sha256(init) != expected_hash:
            raise ValueError("SFT initialization does not match the dataset's pinned checkpoint")
        initial_payload, initial_config, _, _ = read_checkpoint(init)
        # Dropout has no learned parameters and can be changed on an explicit SFT warm start.
        compatible_config = replace(initial_config, dropout=model_config.dropout) if sft_dropout else initial_config
        expected_stage, expected_data = "pretrain", data_signature
        if structured:
            if manifest["sft_stage"] == 1:
                expected_data = manifest["pretrain_data_signature"]
                if (manifest.get("curriculum") == "mixed_recitation_and_meter"
                        and initial_payload["stage"] == "sft"):
                    if initial_payload.get("pipeline") != STRUCTURED_SFT_SCHEMA:
                        raise ValueError("Mixed SFT warm-start requires a structured SFT checkpoint")
                    source_stage = initial_payload.get("sft_stage")
                    if source_stage == 2:
                        expected_data = manifest["inputs"]["compositions"]
                    elif source_stage == 1 and manifest.get("parent_dataset_sha256"):
                        expected_data = manifest["parent_dataset_sha256"]
                    else:
                        raise ValueError("Mixed SFT warm-start requires stage two or its declared parent dataset")
                    expected_stage = "sft"
            else:
                expected_stage, expected_data = "sft", manifest["initial_sft_data_signature"]
        if (
            initial_payload["stage"] != expected_stage or initial_payload["run_kind"] != kind
            or compatible_config != model_config or initial_payload["data_signature"] != expected_data
            or initial_payload["tokenizer_signature"] != token_signature
        ):
            if structured:
                raise ValueError("Structured SFT requires the compatible checkpoint from the preceding stage")
            raise ValueError("SFT requires compatible pretraining on the same prepared corpus and tokenizer")
        if initial_payload["state"]["step"] != initial_payload["state"]["best_step"]:
            raise ValueError("Initialize SFT with the source run's best validation checkpoint")
        initial_checkpoint = file_provenance(init, initial_payload)

    context = config["context_length"]
    sequences, train_data = encode_works(
        data_path, manifest, "train", stage, tokenizer, context, sample=overfit, seed=config["seed"],
    )
    training_packs = make_packs(sequences, context, seed=config["seed"])
    if not training_packs:
        raise ValueError("No train works fit the configured context")
    if stage == "pretrain":
        sampler = WeightedPacks(training_packs, config["pretrain"]["genre_weights"], require_all=kind == "corpus")
    else:
        sampler = None
    if overfit:
        validation_packs, validation_data = training_packs, train_data
    else:
        val_sequences, validation_data = encode_works(data_path, manifest, "val", stage, tokenizer, context)
        validation_packs = make_packs(val_sequences, context)
    if not validation_packs:
        raise ValueError("No validation works fit the configured context")

    model = TinyPoetMoE(model_config).to(device)
    optimizer = make_optimizer(model, config, stage)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda" and dtype == torch.float16)
    parameters = model.parameter_counts()
    evaluation_split = "overfit_train" if overfit else "val"
    if not resume:
        metadata = {
            "run_id": run_id,
            "stage": stage,
            "run_kind": kind,
            "data_kind": manifest["kind"],
            "overfit": overfit,
            "tokenizer_signature": token_signature,
            "data_signature": data_signature,
            "initial_checkpoint": initial_checkpoint,
            "config": config,
            "model_config": asdict(model_config),
            "parameters": parameters,
            "environment": run_environment(device, precision),
            "evaluation_split": evaluation_split,
        }
        if structured:
            metadata.update(pipeline=STRUCTURED_SFT_SCHEMA, sft_stage=manifest["sft_stage"])
        with new_directory(run_dir) as temp:
            snapshot_tokenizer(tokenizer_path, temp)
            write_json(temp / "run.json", metadata)
            write_json(temp / "data.json", {"train": train_data, evaluation_split: validation_data})
            (temp / "metrics.jsonl").touch()
    print(json.dumps({"run_directory": str(run_dir), "stage": stage, "kind": kind, "parameters": parameters}),
          flush=True)
    with (run_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            payload, recorded, _, _ = read_checkpoint(resume)
            metadata = run_metadata(run_dir)
            if (
                (payload["stage"], payload["run_kind"], payload["run_id"])
                != (stage, kind, metadata["run_id"])
                or metadata["overfit"] != overfit or metadata["config"] != config
                or metadata["environment"] != run_environment(device, precision)
                or payload["data_signature"] != data_signature or recorded != model_config
                or payload["tokenizer_signature"] != token_signature
            ):
                raise ValueError("Resume requires the original stage, resolved configuration, data and device")
            model.load_state_dict(payload["model"], strict=True)
            optimizer.load_state_dict(payload["optimizer"])
            scaler.load_state_dict(payload["scaler"])
            state = payload["state"]
            restore_random_state(payload["rng"], device)
            trim_metrics(run_dir, state["step"])
            if state["best_step"] == state["step"]:
                publish_best(run_dir)
            if stage == "sft" and config["sft"].get("keep_epoch_checkpoints") and state["epoch"] and not state["pack_offset"]:
                epoch_file = run_dir / f"epoch-{state['epoch']:02d}.pt"
                if not epoch_file.exists():
                    epoch_file.hardlink_to(resume)
            del payload
        else:
            if initial_payload is not None:
                model.load_state_dict(initial_payload["model"], strict=True)
                del initial_payload
            state = {
                "step": 0, "optimizer_steps": 0, "input_tokens": 0, "target_tokens": 0,
                "genre_input_tokens": dict.fromkeys(GENRES, 0),
                "epoch": 0, "pack_offset": 0, "best_loss": None, "best_step": None,
                "bad_epochs": 0, "complete": False,
            }
        if not state["complete"]:
            loop(model, optimizer, scaler, config, stage, metadata, state, tokenizer, device, dtype, run_dir,
                 training_packs, validation_packs, sampler)
        write_json(run_dir / "result.json", {
            "stage": stage, "run_kind": kind, "evaluation_split": evaluation_split,
            **state, "last_checkpoint": "last.pt", "best_checkpoint": "best_val.pt",
        })
    return run_dir


def loop(model, optimizer, scaler, config, stage, metadata, state, tokenizer, device, dtype, run_dir,
         training_packs, validation_packs, sampler):
    stage_config = config[stage]
    batch_size = config["batch_size"]
    accumulation = config["grad_accum"]
    packs_per_step = batch_size * accumulation
    steps_per_epoch = math.ceil(len(training_packs) / packs_per_step)
    validation_interval = stage_config.get("validation_interval_steps", 0)
    validate_first = stage_config.get("validate_first_step", False) or bool(validation_interval)
    epoch = None
    epoch_packs = None
    while not state["complete"]:
        step = state["step"] + 1
        if stage == "pretrain":
            groups = [sampler.draw(batch_size) for _ in range(accumulation)]
            current_tokens = sum(pack.tokens for group in groups for pack in group)
            progress = (state["input_tokens"] + current_tokens) / stage_config["token_budget"]
        else:
            if epoch != state["epoch"]:
                epoch = state["epoch"]
                epoch_packs = random.Random(config["seed"] + epoch).sample(training_packs, len(training_packs))
            offset = state["pack_offset"]
            packs = epoch_packs[offset:offset + packs_per_step]
            groups = [packs[i:i + batch_size] for i in range(0, len(packs), batch_size)]
            progress = step / (steps_per_epoch * stage_config["epochs"])
        rate = learning_rate(progress, config["warmup_fraction"], stage_config["lr"], stage_config["min_lr"])
        for group in optimizer.param_groups:
            group["lr"] = rate
        stats = optimizer_step(model, optimizer, scaler, groups, tokenizer, device, dtype, config)
        state["step"] = step
        state["optimizer_steps"] += stats["optimizer_updated"]
        state["input_tokens"] += stats["input_tokens"]
        state["target_tokens"] += stats["target_tokens"]
        for group in groups:
            for pack in group:
                state["genre_input_tokens"][pack.genre] += pack.tokens
        if stage == "pretrain":
            state["complete"] = state["input_tokens"] >= stage_config["token_budget"]
            validate = step == 1 or step % config["eval_every"] == 0 or state["complete"]
        else:
            state["pack_offset"] += sum(len(group) for group in groups)
            end_epoch = state["pack_offset"] == len(training_packs)
            validate = (end_epoch or (validate_first and step == 1)
                        or (validation_interval and step % validation_interval == 0))
            if end_epoch:
                state["epoch"] += 1
                state["pack_offset"] = 0
                state["complete"] = state["epoch"] >= stage_config["epochs"]
        append_metrics(run_dir, {"event": "train", "step": step, "epoch": state["epoch"], "lr": rate,
                                 "total_input_tokens": state["input_tokens"], **stats})
        if not validate:
            continue
        result = measure(model, validation_packs, tokenizer.pad_token_id, batch_size, device, dtype)
        improved = state["best_loss"] is None or result["loss"] < state["best_loss"]
        if improved:
            state["best_loss"] = result["loss"]
            state["best_step"] = step
            state["bad_epochs"] = 0
        elif stage == "sft" and end_epoch and state["best_step"] <= step - steps_per_epoch:
            state["bad_epochs"] += 1
            patience = stage_config["patience"]
            if patience is not None and state["bad_epochs"] >= patience:
                state["complete"] = True
        append_metrics(run_dir, {"event": metadata["evaluation_split"], "step": step, **result})
        save_checkpoint(run_dir / "last.pt", model, optimizer, scaler, state, metadata, device, random_state(device))
        if improved:
            publish_best(run_dir)
        if stage == "sft" and end_epoch and stage_config.get("keep_epoch_checkpoints", False):
            checkpoint = run_dir / f"epoch-{state['epoch']:02d}.pt"
            checkpoint.hardlink_to(run_dir / "last.pt")
