"""Cached sampling and greedy decoding for the structured poetry model."""

import torch

from model.my_tiny_poemcomposer import sequence_layout


def blocked_tokens(tokenizer):
    allowed = {tokenizer.unk_token_id, tokenizer.convert_tokens_to_ids("<EOT>"),
               tokenizer.convert_tokens_to_ids("<ANSWER>")}
    return sorted(set(tokenizer.all_special_ids) - allowed)


@torch.inference_mode()
def rollouts(model, prompts, tokenizer, *, device, dtype, limit, temperature):
    batch = len(prompts)
    width = max(map(len, prompts))
    capacity = width + limit
    if capacity > model.config.max_context:
        raise ValueError("Prompt and rollout budget exceed the model context")
    eot = tokenizer.convert_tokens_to_ids("<EOT>")
    blocked = blocked_tokens(tokenizer)
    sequence = torch.tensor([[tokenizer.pad_token_id] * (width - len(ids)) + ids for ids in prompts], device=device)
    segments = torch.tensor([[-1] * (width - len(ids)) + [0] * len(ids) for ids in prompts], device=device)
    lengths = torch.tensor([len(ids) for ids in prompts], device=device)
    positions, mask, valid = sequence_layout(sequence, segments)
    key_mask = torch.zeros((batch, 1, 1, capacity), device=device, dtype=torch.bool)
    key_mask[:, 0, 0, :width] = valid
    shape = (batch, model.config.n_head, capacity, model.config.d_head)
    cache = [(torch.empty(shape, dtype=dtype or model.token_embedding.weight.dtype, device=device),
              torch.empty(shape, dtype=dtype or model.token_embedding.weight.dtype, device=device))
             for _ in model.blocks]
    active = torch.ones(batch, dtype=torch.bool, device=device)
    counts = torch.zeros(batch, dtype=torch.long, device=device)
    responses = torch.empty((batch, limit), dtype=torch.long, device=device)
    logps = torch.empty((batch, limit), dtype=torch.float32, device=device)
    with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
        logits = model.cached_logits(sequence, positions, mask, valid, cache, 0)
        for index in range(limit):
            logits = logits.float()
            logits[:, blocked] = -torch.inf
            if temperature:
                log_probabilities = (logits / temperature).log_softmax(dim=-1)
                token = torch.multinomial(log_probabilities.exp(), 1)
                logps[:, index] = log_probabilities.gather(1, token).squeeze(1)
            else:
                token = logits.argmax(dim=1, keepdim=True)
            responses[:, index] = token[:, 0]
            counts += active
            active &= token[:, 0] != eot
            if index + 1 == limit or not active.any().item():
                break
            offset = width + index
            key_mask[:, 0, 0, offset] = active
            logits = model.cached_logits(token, (lengths + index)[:, None],
                                         key_mask[..., :offset + 1], active[:, None], cache, offset)
    upto = index + 1
    ids = responses[:, :upto].tolist()
    probabilities = logps[:, :upto].tolist() if temperature else [None] * batch
    return [(row[:count], logp[:count] if logp is not None else None)
            for row, logp, count in zip(ids, probabilities, counts.tolist(), strict=True)]
