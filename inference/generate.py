import math
import re

import torch

from core.checkpoints import file_provenance, read_checkpoint, restore_model
from core.runtime import run_environment, setup_torch
from data.sft import PLAN_MARKER, SCHEMA as STRUCTURED_SFT_SCHEMA, THOUGHT_MARKER, structured_prompt
from model.tokenizer import (
    GENRE_TO_ID, decode_body, encode, has_reserved_token, metadata_prompt, sft_prompt,
)


def pick_token(logits, temperature, top_k):
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k:
        values, indices = logits.topk(min(top_k, logits.size(-1)))
        selected = torch.multinomial(values.softmax(dim=-1), 1)
        return indices.gather(-1, selected)
    return torch.multinomial(logits.softmax(dim=-1), 1)


def generation_prompt(stage, genre, tokenizer, *, task, title, tune, form, structured=False, meter_template=None):
    if any(value is not None and (not value.strip() or has_reserved_token(value, tokenizer))
           for value in (task, title, tune, form, meter_template)):
        raise ValueError("Prompt fields must be nonempty text without tokenizer control tokens")
    if meter_template is not None and (not structured or stage not in {"sft", "grpo"}):
        raise ValueError("A meter template requires a structured SFT checkpoint")
    if stage in {"sft", "grpo"}:
        if task is None or any(value is not None for value in (title, tune, form)):
            raise ValueError("SFT generation needs --task")
        return structured_prompt(task, meter_template) if structured else sft_prompt(task)
    if task is not None or (genre == "shi" and tune is not None) or (genre != "shi" and form is not None):
        raise ValueError("Pretraining generation accepts --title, --form for shi, and --tune for ci/qu")
    return metadata_prompt(genre, title=title, tune=tune, form=form)


@torch.inference_mode()
def generate(config, target, checkpoint, tokenizer_path, genre, *, task=None, title=None, tune=None, form=None,
             meter_template=None):
    device, dtype, precision = setup_torch(target, config["seed"], config["precision"])
    if (config["max_new_tokens"] < 1 or not math.isfinite(config["temperature"])
            or config["temperature"] < 0 or config["top_k"] < 0):
        raise ValueError("Invalid max_new_tokens, temperature or top_k")
    payload, model_config, tokenizer, _ = read_checkpoint(checkpoint, tokenizer_path)
    structured = payload.get("pipeline") == STRUCTURED_SFT_SCHEMA
    if not structured and genre is None:
        raise ValueError("Generation with this checkpoint needs --genre")
    prompt = generation_prompt(payload["stage"], genre, tokenizer, task=task, title=title, tune=tune, form=form,
                               structured=structured, meter_template=meter_template)
    context = config.get("generation_context")
    if context is None:
        context = payload["context_length"]
    if not 2 <= context <= model_config.max_context:
        raise ValueError("generation_context is outside the model's context range")
    prompt_ids = encode(tokenizer, prompt)
    if len(prompt_ids) > context:
        raise ValueError(f"Prompt has {len(prompt_ids)} tokens but context is {context}")
    model = restore_model(payload, model_config, device).eval()
    sequence = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    genre_ids = None if structured else torch.tensor([GENRE_TO_ID[genre]], dtype=torch.long, device=device)
    eot = tokenizer.convert_tokens_to_ids("<EOT>")
    answer = tokenizer.convert_tokens_to_ids("<ANSWER>")
    allowed = {eot, tokenizer.unk_token_id}
    if structured:
        allowed.add(answer)
    blocked = sorted(set(tokenizer.all_special_ids) - allowed)
    generated = []
    stopped = False
    for _ in range(config["max_new_tokens"]):
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            output = model(sequence[:, -context:], genre_ids, last_only=True)
        logits = output.logits[:, -1].float()
        logits[:, blocked] = -torch.inf
        next_token = pick_token(logits, config["temperature"], config["top_k"])
        token = next_token.item()
        if token == eot:
            stopped = True
            break
        generated.append(token)
        sequence = torch.cat((sequence, next_token), dim=1)
    result = {
        "stage": payload["stage"],
        "run_kind": payload["run_kind"],
        "checkpoint": file_provenance(checkpoint, payload),
        "genre": genre,
        "prompt": prompt,
        "text": decode_body(tokenizer, generated),
        "generated_tokens": len(generated),
        "unknown_tokens": generated.count(tokenizer.unk_token_id),
        "stopped_on_eot": stopped,
        "context_length": context,
        "config": config,
        "environment": run_environment(device, precision),
    }
    if structured:
        split = generated.index(answer) if answer in generated else len(generated)
        judgment = decode_body(tokenizer, generated[:split]).removeprefix(THOUGHT_MARKER).removeprefix(PLAN_MARKER).strip()
        predicted_genre = re.search(r"文体\s*=\s*(shi|ci|qu)\b", judgment)
        result.update(genre=predicted_genre.group(1) if predicted_genre else None,
                      thought=judgment, text=decode_body(tokenizer, generated[split + 1:]),
                      answer_started=split < len(generated), sft_stage=payload.get("sft_stage"))
    return result
