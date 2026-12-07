import math
from pathlib import Path

import torch

from configs.loader import project_path
from core.checkpoints import file_provenance, read_checkpoint, restore_model, run_metadata
from core.files import write_json
from core.runtime import run_environment, setup_torch
from data.batches import collate, encode_works, load_manifest, make_packs
from data.mixed_pretrain import DOMAINS, SCHEMA, PackedCorpus, pack_from_row
from data.sft import SCHEMA as STRUCTURED_SFT_SCHEMA
from model.tokenizer import GENRES


def summarize_losses(nll, tokens):
    loss = nll / tokens if tokens else None
    return {
        "target_tokens": tokens,
        "loss": loss,
        "perplexity": math.exp(loss) if loss is not None and loss < 709 else None,
    }


def routing_report(counts, layers):
    return {
        str(layer): {"tokens": row, "fractions": [count / max(1, sum(row)) for count in row]}
        for layer, row in zip(layers, counts.tolist())
    }


@torch.inference_mode()
def measure(model, packs, pad_id, batch_size, device, dtype, *, domains=GENRES):
    if not packs or batch_size < 1:
        raise ValueError("Evaluation requires eligible works and a positive batch size")
    model.eval()
    by_genre = {genre: [0.0, 0] for genre in domains}
    counts = torch.zeros((len(model.config.moe_ffn_layers), 3), dtype=torch.long, device=device)
    # Packs are homogeneous, so aggregate exact total NLL per genre without another forward.
    for genre in domains:
        subset = [pack for pack in packs if pack.genre == genre]
        for start in range(0, len(subset), batch_size):
            batch, targets = collate(subset[start:start + batch_size], pad_id, device)
            with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                output = model(**batch)
            by_genre[genre][0] += output.nll_sum.item()
            by_genre[genre][1] += targets
            counts += output.router_counts
    nll = sum(stats[0] for stats in by_genre.values())
    tokens = sum(stats[1] for stats in by_genre.values())
    if not math.isfinite(nll) or not tokens:
        raise ValueError("Evaluation produced no finite target loss")
    return {
        **summarize_losses(nll, tokens),
        "genres": {genre: summarize_losses(*stats) for genre, stats in by_genre.items()},
        "routing": routing_report(counts.cpu(), sorted(model.config.moe_ffn_layers)),
    }


def evaluate(config, target, checkpoint, tokenizer_path=None, output_path=None):
    device, dtype, precision = setup_torch(target, config["seed"], config["precision"])
    payload, model_config, tokenizer, _ = read_checkpoint(checkpoint, tokenizer_path)
    split = config["split"]
    if split not in {"val", "test"}:
        raise ValueError("Standalone evaluation requires split val or test")
    context = payload["context_length"]
    metadata_path = Path(checkpoint).resolve().parent / "run.json"
    metadata = run_metadata(metadata_path.parent) if metadata_path.is_file() else {}
    domains = GENRES
    if metadata.get("pipeline") == SCHEMA:
        config = {**config, "data": metadata["config"]["data"]}
        corpus = PackedCorpus(project_path(config["data"]), payload["tokenizer_signature"], context)
        signature = corpus.signature
        if signature != payload["data_signature"]:
            raise ValueError("Evaluation requires the checkpoint's original prepared splits")
        packs = [pack_from_row(domain, row, body_only=True) for domain, rows in corpus.arrays(split) for row in rows]
        report = corpus.manifest["splits"][split]
        domains = DOMAINS
    else:
        if metadata.get("pipeline") == STRUCTURED_SFT_SCHEMA:
            config = {**config, "data": metadata["config"]["data"]}
        data_path = project_path(config["data"])
        manifest, signature = load_manifest(data_path, payload["tokenizer_signature"])
        if signature != payload["data_signature"]:
            raise ValueError("Evaluation requires the checkpoint's original prepared splits")
        stage = "sft" if payload["stage"] == "grpo" else payload["stage"]
        sequences, report = encode_works(data_path, manifest, split, stage, tokenizer, context)
        packs = make_packs(sequences, context)
    model = restore_model(payload, model_config, device)
    metrics = measure(model, packs, tokenizer.pad_token_id, config["batch_size"], device, dtype, domains=domains)
    result = {
        "checkpoint": file_provenance(checkpoint, payload),
        "split": split,
        "data_signature": signature,
        "config": config,
        "environment": run_environment(device, precision),
        "data": report,
        **metrics,
    }
    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        write_json(output, result, replace=False)
    return result
