import torch
import torch.nn as nn
import torch.nn.functional as F

if __package__:
    from veil.config import ModelConfig
else:
    from config import ModelConfig


def precompute_rope(head_dim, context_length, theta_freq):
    freqs = torch.arange(0, head_dim, 2, dtype=torch.float32)
    freqs = theta_freq ** -(freqs / head_dim)
    positions = torch.arange(context_length, dtype=torch.float32)
    angles = torch.outer(positions, freqs)
    return torch.polar(torch.ones_like(angles), angles)


def apply_rope(x, freqs):
    """Rotate adjacent pairs in [batch, sequence, heads, head_dim]."""
    pairs = x.float().reshape(*x.shape[:-1], -1, 2)
    rotated = torch.view_as_complex(pairs) * freqs[None, :, None, :]
    return torch.view_as_real(rotated).reshape_as(x).type_as(x)


class MultiHeadAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.d_head = config.head_dim
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads if config.n_kv_heads is not None else config.n_heads
        kv_dim = self.n_kv_heads * self.d_head

        self.k = nn.Linear(config.d_model, kv_dim, bias=False)
        self.q = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v = nn.Linear(config.d_model, kv_dim, bias=False)
        self.out = nn.Linear(config.d_model, config.d_model, bias=False)
        nn.init.normal_(self.out.weight, std=config.residual_std)

        if config.qk_norm:
            self.q_norm = nn.RMSNorm(self.d_head, eps=config.norm_eps)
            self.k_norm = nn.RMSNorm(self.d_head, eps=config.norm_eps)
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()

    def forward(self, x, freqs):
        batch_size, seq_len, _ = x.shape
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)
        q = q.view(batch_size, seq_len, self.n_heads, self.d_head)
        k = k.view(batch_size, seq_len, self.n_kv_heads, self.d_head)
        v = v.view(batch_size, seq_len, self.n_kv_heads, self.d_head)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q = apply_rope(q, freqs)
        k = apply_rope(k, freqs)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        output = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=self.n_heads != self.n_kv_heads
        )
        output = output.transpose(1, 2)
        output = output.contiguous().view(batch_size, seq_len, self.config.d_model)
        output = self.out(output)
        return output


class SwiGLU(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.w_gate = nn.Linear(config.d_model, config.d_ffn, bias=False)
        self.w_up = nn.Linear(config.d_model, config.d_ffn, bias=False)
        self.w_down = nn.Linear(config.d_ffn, config.d_model, bias=False)
        nn.init.normal_(self.w_down.weight, std=config.residual_std)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.norm1 = nn.RMSNorm(config.d_model, eps=config.norm_eps)
        self.norm2 = nn.RMSNorm(config.d_model, eps=config.norm_eps)
        self.att = MultiHeadAttention(config)
        self.swiglu = SwiGLU(config)

    def forward(self, x, freqs):
        x = x + self.att(self.norm1(x), freqs)
        return x + self.swiglu(self.norm2(x))


class Model(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.mlist = nn.ModuleList(TransformerBlock(config) for _ in range(config.n_layers))
        self.rms = nn.RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight
        nn.init.normal_(self.embedding.weight, std=config.embedding_std)
        freqs = precompute_rope(config.head_dim, config.context_length, config.rope_theta)
        self.register_buffer("freqs_complex", freqs)

    def forward(self, idx):
        if idx.size(1) > self.config.context_length:
            raise ValueError("Input exceeds the configured context length")
        freqs = self.freqs_complex[:idx.size(1)]
        x = self.embedding(idx)
        for layer in self.mlist:
            x = layer(x, freqs)
        return self.lm_head(self.rms(x))
