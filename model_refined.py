# Problem 3 (OPTIONAL): edit this file to try a refinement.
# Use model_refined_config.py to change model settings.
# Reuse your completed Problem 2 implementations or implement alternatives.
# You may modify the architecture and training methods in this file.
# Optional hooks: configure_optimizer(model, settings), learning_rate(step, settings).
"""Independent model implementation for Problem 3."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from model_refined_config import GPTConfig


def get_batch(data, batch_size, block_size, device="cpu", generator=None):
    """Prepare input token IDs and their correct next-token IDs.
    Example: input = [12, 300, 87], target = [300, 87, 42].
    The targets are prepared here; students do not need to move them.
    """
    if data.numel() <= block_size:
        raise ValueError("A split needs at least block_size + 1 tokens.")
    starts = torch.randint(0, data.numel() - block_size, (batch_size,), generator=generator)
    offsets = torch.arange(block_size).unsqueeze(0)
    positions = starts[:, None] + offsets
    x = data[positions].to(device)
    y = data[positions + 1].to(device)
    return x, y

def rotary_tables(block_size, head_dim, base=10000.0):
    """cos/sin of the angle position * frequency for each pair of head dimensions (RoPE)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.outer(torch.arange(block_size).float(), inv_freq)   # (T, head_dim / 2)
    return angles.cos(), angles.sin()


def apply_rotary(x, cos, sin):
    """Rotate each (even, odd) pair of x by its position's angle. x: (B, H, T, head_dim)."""
    length = x.shape[-2]
    cos, sin = cos[:length], sin[:length]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)



class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.block_size = config.block_size
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
            .view(1, 1, config.block_size, config.block_size),
            persistent=False,
        )
        self.rope = config.rope
        self.qk_norm = config.qk_norm
        self.gate = nn.Linear(config.n_embd, config.n_head) if config.attn_gate else None
        if self.rope:
            cos, sin = rotary_tables(config.block_size, self.head_dim)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x):
        """Masked multi-head attention."""
        batch_size, length, embedding_size = x.shape
        q, k, v = self.c_attn(x).chunk(3, dim=-1)
        # Each of q, k, v has shape (B, number of heads, T, head size).
        q, k, v = [a.reshape(batch_size, length, self.n_head, self.head_dim)
                   .transpose(1, 2) for a in (q, k, v)]
        # True means the query may attend to the key position.
        mask = self.causal_mask[:, :, :length, :length]
        if self.rope:   # encode positions by rotating queries and keys
            q = apply_rotary(q, self.rope_cos, self.rope_sin)
            k = apply_rotary(k, self.rope_cos, self.rope_sin)
        if self.qk_norm:   # every q and k gets RMS 1, so |q . k| / sqrt(head_dim) <= sqrt(head_dim)
            q = F.rms_norm(q, (self.head_dim,))
            k = F.rms_norm(k, (self.head_dim,))
        # Copy your implementation of 2a from model.py or implement an alternative.
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)
        out = weights @ v
        if self.gate is not None:   # (B, T, H) -> (B, H, T, 1); 2*sigmoid(0) = 1 at init
            out = out * (2 * torch.sigmoid(self.gate(x))).transpose(1, 2).unsqueeze(-1)
        out = out.transpose(1, 2).reshape(batch_size, length, embedding_size)
        return self.resid_dropout(self.c_proj(out))


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=1e-5)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=1e-5)
        self.mlp = MLP(config)

    def forward(self, x):
        """Transformer block."""
        # Copy your implementation of 2b from model.py or implement an alternative.
        # pre-norm
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        # RoPE puts positions inside attention, so the learned position table is not needed.
        self.wpe = None if config.rope else nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        # pre-norm 은 마지막 block 출력 un normalized -> add final LayerNorm
        self.ln_f = nn.LayerNorm(config.n_embd, eps=1e-5)
        # Unembedding: map each embedding to scores for the vocabulary.
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        self.lm_head.weight = self.wte.weight
        for name, parameter in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(parameter, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, idx):
        """Predict next-token logits of shape (B, T, V), where V=512."""
        token_embeddings = self.wte(idx)
        # Copy your implementation of 2c from model.py or implement an alternative.
        if self.wpe is not None:
            positions = torch.arange(idx.shape[1], device=idx.device)
            token_embeddings = token_embeddings + self.wpe(positions)
        x = self.drop(token_embeddings)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))

    def num_parameters(self):
        return sum(parameter.numel() for parameter in self.parameters())

    def generate(self, idx, max_new_tokens, temperature=0.0, top_k=None, generator=None):
        return generate(self, idx, max_new_tokens, temperature, top_k, generator)


def causal_lm_loss(logits, targets):
    """Cross-entropy loss for predicting the next token."""
    scores = logits.reshape(-1, logits.shape[-1])
    correct_tokens = targets.reshape(-1)
    # Copy your implementation of 2d from model.py or implement an alternative.
    return F.cross_entropy(scores, correct_tokens)

def train_step(model, optimizer, x, y, grad_clip=1.0):
    """Perform one optimizer update and return the loss as a float."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    loss = causal_lm_loss(logits, y)
    loss.backward()
    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return float(loss.detach().item())


def select_next_token(scores, temperature=0.0, top_k=None, generator=None):
    """Provided helper: choose the most likely token, or sample if requested."""
    if temperature == 0:
        return scores.argmax(dim=-1, keepdim=True)
    scores = scores / temperature
    if top_k is not None:
        values, indices = torch.topk(scores, min(top_k, scores.shape[-1]), dim=-1)
        scores = torch.full_like(scores, float("-inf")).scatter(-1, indices, values)
    return torch.multinomial(F.softmax(scores, dim=-1), 1, generator=generator)


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=0.0, top_k=None, generator=None):
    """Generate one token at a time starting from the given prompt."""
    if max_new_tokens < 0 or temperature < 0 or (top_k is not None and top_k < 1):
        raise ValueError("Use nonnegative length/temperature and positive top_k.")
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            context = idx[:, -model.config.block_size:]
            # Copy your implementation of 2e from model.py or implement an alternative.
            logits = model(context)
            scores = logits[:, -1, :]
            next_token = select_next_token(scores, temperature, top_k, generator)
            idx = torch.cat([idx, next_token], dim=1)
        return idx
    finally:
        model.train(was_training)
        
# ---------------------------------------------------------------------------
# Muon optimizer for the hidden weight matrices 
# ---------------------------------------------------------------------------
def orthogonalize(G, steps=5, eps=1e-7):
    """Approximate U V^T of G = U S V^T with a quintic Newton-Schulz iteration."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (G.norm() + eps)               # scale 
    transposed = X.shape[0] > X.shape[1]
    if transposed:                         # iterate on the smaller Gram matrix
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if transposed else X


class Muon(torch.optim.Optimizer):
    """SGD with Nesterov momentum whose update matrix is orthogonalized."""

    def __init__(self, params, lr=0.02, momentum=0.95, ns_steps=5):
        super().__init__(params, dict(lr=lr, momentum=momentum, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                buf = state["momentum_buffer"]
                buf.mul_(group["momentum"]).add_(p.grad)          # M <- mu M + G
                update = p.grad.add(buf, alpha=group["momentum"])  # Nesterov: G + mu M
                update = orthogonalize(update, group["ns_steps"])  # O ~ U V^T
                update *= max(1.0, p.shape[0] / p.shape[1]) ** 0.5  # same RMS for tall matrices
                p.add_(update, alpha=-group["lr"])                 # W <- W - lr O


class CombinedOptimizer:
    """Lets train.py treat Muon + AdamW as one optimizer (lr schedule, zero_grad, step)."""

    def __init__(self, optimizers):
        self.optimizers = optimizers
        self.param_groups = [g for opt in optimizers for g in opt.param_groups]

    def zero_grad(self, set_to_none=True):
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self):
        for opt in self.optimizers:
            opt.step()


def configure_optimizer(model, settings):
    """Hook called by train.py: Muon for 2-D weights inside the blocks, AdamW for the rest."""
    hidden = [p for name, p in model.named_parameters() if name.startswith("blocks.") and p.ndim == 2]
    hidden_ids = {id(p) for p in hidden}
    rest = [p for p in model.parameters() if id(p) not in hidden_ids]   # wte (= lm_head), wpe, LayerNorm, biases
    adamw = torch.optim.AdamW(
        [{"params": [p for p in rest if p.ndim >= 2], "weight_decay": settings["weight_decay"]},
         {"params": [p for p in rest if p.ndim < 2], "weight_decay": 0.0}],
        lr=settings["learning_rate"], betas=(0.9, 0.95))
    muon = Muon(hidden, lr=settings.get("muon_lr", 0.02), momentum=settings.get("muon_momentum", 0.95))
    return CombinedOptimizer([muon, adamw])
