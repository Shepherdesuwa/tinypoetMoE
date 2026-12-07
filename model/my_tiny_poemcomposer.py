from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    n_layer: int = 8
    d_model: int = 512
    n_head: int = 8
    d_head: int = 64
    d_ff: int = 1536
    dense_ffn_layers: tuple[int, ...] = (1, 3, 5, 7)
    moe_ffn_layers: tuple[int, ...] = (2, 4, 6, 8)
    moe_num_experts: int = 3
    routing: str = "learned"
    max_context: int = 512
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    dropout: float = 0.0

    def __post_init__(self):
        for name in ("dense_ffn_layers", "moe_ffn_layers"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if min(self.vocab_size, self.n_layer, self.d_model, self.n_head, self.d_head, self.d_ff) < 1:
            raise ValueError("Model dimensions must be positive")
        if self.d_model != self.n_head * self.d_head or self.d_head % 2:
            raise ValueError("d_model must equal n_head * d_head, and d_head must be even")
        if sorted(self.dense_ffn_layers + self.moe_ffn_layers) != list(range(1, self.n_layer + 1)):
            raise ValueError("Dense and MoE layer lists must partition the 1-based layer indices")
        if self.routing not in {"fixed", "learned"} or self.moe_num_experts != 3 or not self.moe_ffn_layers:
            raise ValueError("TinyPoet needs fixed or learned 3-expert MoE layers")
        if self.max_context < 2 or self.rope_theta <= 0 or self.norm_eps <= 0 or not 0 <= self.dropout < 1:
            raise ValueError("Invalid context length, RoPE theta, RMSNorm epsilon or dropout")


@dataclass
class ModelOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None
    nll_sum: torch.Tensor | None
    target_tokens: torch.Tensor | None
    router_balance_loss: torch.Tensor | None
    router_counts: torch.Tensor


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        fp32 = x.float()
        normalized = fp32 * torch.rsqrt(fp32.square().mean(dim=-1, keepdim=True) + self.eps)
        return (normalized * self.weight.float()).to(x.dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_context, theta):
        super().__init__()
        inverse = theta ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        angles = torch.outer(torch.arange(max_context, dtype=torch.float32), inverse)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x, positions):
        cos = self.cos[positions].unsqueeze(1).to(x.dtype)
        sin = self.sin[positions].unsqueeze(1).to(x.dtype)
        even, odd = x[..., ::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.n_head
        self.head_dim = config.d_head
        self.dropout = config.dropout
        self.q = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v = nn.Linear(config.d_model, config.d_model, bias=False)
        self.o = nn.Linear(config.d_model, config.d_model, bias=False)

    def forward(self, x, rope, positions, attn_mask, cache=None, offset=0):
        batch, length, dim = x.shape
        shape = (batch, length, self.heads, self.head_dim)
        q = rope(self.q(x).view(shape).transpose(1, 2), positions)
        k = rope(self.k(x).view(shape).transpose(1, 2), positions)
        v = self.v(x).view(shape).transpose(1, 2)
        if cache is not None:
            end = offset + length
            cached_k, cached_v = cache
            cached_k[:, :, offset:end].copy_(k)
            cached_v[:, :, offset:end].copy_(v)
            k, v = cached_k[:, :, :end], cached_v[:, :, :end]
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=attn_mask is None,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.o(y.transpose(1, 2).reshape(batch, length, dim))


class SwiGLU(nn.Module):
    def __init__(self, d_model=512, d_ff=1536):
        super().__init__()
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


def dispatch_experts(experts, x, choices, gates=None):
    flat = x.flatten(0, 1)
    output = torch.zeros_like(flat)
    counts = []
    for index, expert in enumerate(experts):
        tokens = torch.where(choices == index)[0]
        counts.append(tokens.numel())
        if tokens.numel() == 0:
            continue
        y = expert(flat.index_select(0, tokens))
        if gates is not None:
            y = y * gates.index_select(0, tokens).to(y.dtype).unsqueeze(1)
        output.index_copy_(0, tokens, y.to(output.dtype))
    return output.reshape_as(x), torch.tensor(counts, device=x.device, dtype=torch.long)


def expand_genres(genre_ids, shape, device):
    if genre_ids is None or genre_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("Fixed routing requires integer genre_ids")
    if genre_ids.shape == shape[:1]:
        genre_ids = genre_ids[:, None].expand(shape)
    if genre_ids.shape != shape:
        raise ValueError("genre_ids must have shape [B] or [B,T]")
    genre_ids = genre_ids.to(device)
    if ((genre_ids < -1) | (genre_ids >= 3)).any():
        raise ValueError("genre_ids must be -1, 0, 1 or 2")
    return genre_ids


class FixedExpertMoE(nn.Module):
    def __init__(self, d_model=512, d_ff=1536):
        super().__init__()
        self.experts = nn.ModuleList(SwiGLU(d_model, d_ff) for _ in range(3))

    def forward(self, x, genre_ids, *, prepared=False, return_counts=False):
        genres = genre_ids if prepared else expand_genres(genre_ids, x.shape[:2], x.device)
        output, counts = dispatch_experts(self.experts, x, genres.reshape(-1))
        return (output, counts) if return_counts else output


class LearnedExpertMoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.router = nn.Linear(config.d_model, config.moe_num_experts, bias=False)
        self.experts = nn.ModuleList(SwiGLU(config.d_model, config.d_ff) for _ in range(config.moe_num_experts))

    def forward(self, x, valid):
        probabilities = self.router(x.flatten(0, 1)).float().softmax(dim=-1)
        gates, selected = probabilities.max(dim=-1)
        valid = valid.reshape(-1)
        output, counts = dispatch_experts(self.experts, x, selected.masked_fill(~valid, -1), gates)
        denominator = valid.sum().clamp_min(1)
        mass = (probabilities * valid[:, None]).sum(dim=0) / denominator
        balance = len(self.experts) * torch.dot(counts / denominator, mass)
        return output, counts, balance


class Block(nn.Module):
    def __init__(self, config, layer):
        super().__init__()
        self.norm1 = RMSNorm(config.d_model, config.norm_eps)
        self.norm2 = RMSNorm(config.d_model, config.norm_eps)
        self.attn = CausalSelfAttention(config)
        self.routing = config.routing if layer in config.moe_ffn_layers else None
        if self.routing == "learned":
            self.ffn = LearnedExpertMoE(config)
        elif self.routing == "fixed":
            self.ffn = FixedExpertMoE(config.d_model, config.d_ff)
        else:
            self.ffn = SwiGLU(config.d_model, config.d_ff)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, rope, positions, attn_mask, genres, valid, cache=None, offset=0):
        x = x + self.dropout(self.attn(self.norm1(x), rope, positions, attn_mask, cache, offset))
        hidden = self.norm2(x)
        counts = balance = None
        if self.routing == "learned":
            output, counts, balance = self.ffn(hidden, valid)
        elif self.routing == "fixed":
            output, counts = self.ffn(hidden, genres, prepared=True, return_counts=True)
        else:
            output = self.ffn(hidden)
        return x + self.dropout(output), counts, balance


def sequence_layout(input_ids, segment_ids):
    length = input_ids.size(1)
    offsets = torch.arange(length, device=input_ids.device).unsqueeze(0)
    if segment_ids is None:
        return offsets, None, torch.ones_like(input_ids, dtype=torch.bool)
    if segment_ids.shape != input_ids.shape:
        raise ValueError("segment_ids must have shape [B,T]")
    valid = segment_ids >= 0
    starts = F.pad(segment_ids[:, 1:] != segment_ids[:, :-1], (1, 0), value=True)
    positions = offsets - (offsets * starts).cummax(dim=1).values
    contiguous = starts.cumsum(dim=1)
    same_work = contiguous.unsqueeze(2) == contiguous.unsqueeze(1)
    causal = offsets.unsqueeze(2) >= offsets.unsqueeze(1)
    # Padded queries may see their own position so every SDPA row has a key.
    mask = (same_work & causal & valid.unsqueeze(1)) | (
        (offsets.unsqueeze(2) == offsets.unsqueeze(1)) & ~valid.unsqueeze(2)
    )
    return positions, mask.unsqueeze(1), valid


class TinyPoetMoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.rope = RotaryEmbedding(config.d_head, config.max_context, config.rope_theta)
        self.blocks = nn.ModuleList(Block(config, layer) for layer in range(1, config.n_layer + 1))
        self.norm = RMSNorm(config.d_model, config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.dropout = nn.Dropout(config.dropout)
        self.apply(self._initialize)
        self.lm_head.weight = self.token_embedding.weight

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

    def parameter_counts(self):
        total = sum(p.numel() for p in self.parameters())
        inactive = sum(
            p.numel() for block in self.blocks if block.routing
            for expert in list(block.ffn.experts)[1:] for p in expert.parameters()
        )
        return {"total": total, "active_per_token": total - inactive}

    def hidden(self, input_ids, positions, mask, valid, genres, cache=None, offset=0):
        x = self.dropout(self.token_embedding(input_ids))
        counts, balances = [], []
        for index, block in enumerate(self.blocks):
            layer_cache = cache[index] if cache is not None else None
            x, layer_counts, balance = block(x, self.rope, positions, mask, genres, valid, layer_cache, offset)
            if layer_counts is not None:
                counts.append(layer_counts)
            if balance is not None:
                balances.append(balance)
        return x, counts, balances

    def cached_logits(self, input_ids, positions, mask, valid, cache, offset):
        if self.training or self.config.routing != "learned":
            raise ValueError("Cached decoding requires evaluation mode and learned routing")
        x, _, _ = self.hidden(input_ids, positions, mask, valid, None, cache, offset)
        return self.lm_head(self.norm(x[:, -1]))

    def forward(self, input_ids, genre_ids=None, labels=None, *, segment_ids=None, last_only=False):
        if input_ids.ndim != 2 or not 1 <= input_ids.size(1) <= self.config.max_context:
            raise ValueError("input_ids must have shape [B,T] within max_context")
        if labels is not None and (labels.shape != input_ids.shape or last_only):
            raise ValueError("labels require full logits and the same shape as input_ids")
        positions, mask, valid = sequence_layout(input_ids, segment_ids)
        genres = None
        if self.config.routing == "fixed":
            genres = expand_genres(genre_ids, input_ids.shape, input_ids.device)
            valid = valid & (genres >= 0)
            genres = genres.masked_fill(~valid, -1)
        x, counts, balances = self.hidden(input_ids, positions, mask, valid, genres)
        logits = self.lm_head(self.norm(x[:, -1:] if last_only else x))
        loss = nll = targets = None
        if labels is not None:
            shifted = labels[:, 1:].masked_fill(~(valid[:, 1:] & valid[:, :-1]), -100)
            if segment_ids is not None:
                shifted = shifted.masked_fill(segment_ids[:, 1:] != segment_ids[:, :-1], -100)
            targets = shifted.ne(-100).sum()
            nll = F.cross_entropy(
                logits[:, :-1].reshape(-1, self.config.vocab_size).float(),
                shifted.reshape(-1), ignore_index=-100, reduction="sum",
            )
            loss = nll / targets.clamp_min(1)
        balance_loss = torch.stack(balances).mean() if balances else None
        return ModelOutput(logits, loss, nll, targets, balance_loss, torch.stack(counts))
