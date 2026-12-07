import hashlib
import json
import random
import shutil
from dataclasses import asdict
from pathlib import Path

import torch

from core.files import atomic_file, new_directory
from model.my_tiny_poemcomposer import ModelConfig, TinyPoetMoE
from model.tokenizer import TOKENIZER_FILES, load_tokenizer


FORMAT = "tiny-poet-moe-checkpoint-v1.2"


def snapshot_tokenizer(tokenizer_path, run_dir):
    destination = run_dir / "tokenizer"
    with new_directory(destination) as temp:
        for name in (*TOKENIZER_FILES, "manifest.json"):
            shutil.copyfile(tokenizer_path / name, temp / name)
    return destination


def random_state(device):
    return {
        "python": random.getstate(),
        "torch": torch.random.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_random_state(state, device):
    random.setstate(state["python"])
    torch.random.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def save_checkpoint(path, model, optimizer, scaler, state, metadata, device, rng):
    with atomic_file(path) as temp:
        torch.save({
            "format": FORMAT,
            "stage": metadata["stage"],
            "run_kind": metadata["run_kind"],
            "pipeline": metadata.get("pipeline"),
            "sft_stage": metadata.get("sft_stage"),
            "run_id": metadata["run_id"],
            "model_config": asdict(model.config),
            "model": model.state_dict(),
            "tokenizer_signature": metadata["tokenizer_signature"],
            "data_signature": metadata["data_signature"],
            "context_length": metadata["config"]["context_length"],
            "initial_checkpoint": metadata["initial_checkpoint"],
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "state": state,
            "rng": rng,
            "training_device": str(device),
            **({"questions_sha256": metadata["questions_sha256"]} if metadata["stage"] == "grpo" else {}),
        }, temp)


def read_checkpoint(path, tokenizer_path=None):
    path = Path(path).resolve()
    with path.open("rb") as stream:
        payload = torch.load(stream, map_location="cpu", weights_only=True)
        stream.seek(0)
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if (not isinstance(payload, dict) or payload.get("format") != FORMAT
            or payload.get("stage") not in {"pretrain", "sft", "grpo"}
            or payload.get("run_kind") not in {"corpus", "overfit", "synthetic_smoke"}
            or not payload.get("run_id")
            or (payload["stage"] in {"sft", "grpo"} and not payload.get("initial_checkpoint"))
            or (payload["stage"] == "grpo" and not payload.get("questions_sha256"))):
        raise ValueError("Checkpoint is not a supported TinyPoet training artifact")
    tokenizer_path = Path(tokenizer_path) if tokenizer_path is not None else path.parent / "tokenizer"
    tokenizer, signature = load_tokenizer(tokenizer_path)
    if signature != payload["tokenizer_signature"] or len(tokenizer) != payload["model_config"]["vocab_size"]:
        raise ValueError("Checkpoint tokenizer does not match")
    config = ModelConfig(**payload["model_config"])
    if not 2 <= payload["context_length"] <= config.max_context:
        raise ValueError("Checkpoint has an invalid training context")
    payload["_file_sha256"] = digest
    return payload, config, tokenizer, tokenizer_path


def restore_model(payload, config, device):
    model = TinyPoetMoE(config)
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device)


def file_provenance(path, payload):
    return {
        "path": str(Path(path).resolve()),
        "sha256": payload["_file_sha256"],
        "stage": payload["stage"],
        "run_kind": payload["run_kind"],
        "run_id": payload["run_id"],
    }


def run_metadata(run_dir):
    return json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
