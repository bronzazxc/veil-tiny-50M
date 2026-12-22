import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tokenizer import vocab_size
import math
#hyperparameters
d_model = 512
n_layers = 12
n_heads = 8
batch_size = 32
e_norm = 1e-5
device = 'cuda' if torch.cuda.is_available() else 'cpu'
theta_freq = 10000.0
context_length = 512
d_ffn = 1536
std = 0.02553

residual_std = std / math.sqrt(2 * n_layers)

def precompute_rope(head_dim, context_length, theta_freq, device):
    freqs = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
    out = freqs / head_dim
    out = theta_freq ** -out
    pos_vec = torch.arange(0, context_length, 1, dtype=torch.float32, device=device)
    outer = torch.outer(pos_vec, out)
    res = torch.polar(torch.ones_like(outer), outer)
    return res

def apply_rope(x, res):
    h = x.to(torch.float32)
    h = h.reshape(*x.shape[:-1], -1, 2)
    h = torch.view_as_complex(h)
    res = torch.unsqueeze(res, 0)
    res = torch.unsqueeze(res, 2)
    out = torch.view_as_real(h * res)
    out = out.reshape(*x.shape)
    out = out.type_as(x)
    return out

class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.d_head = d_model // n_heads
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.out.weight, mean=0.0, std=residual_std)
        self.q_norm = nn.RMSNorm(self.d_head, eps=e_norm)
        self.k_norm = nn.RMSNorm(self.d_head, eps=e_norm)
    def forward(self, x, freqs_complex):
        batch_size, seq_len, _ = x.shape
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)
        q = q.view(batch_size, seq_len, n_heads, self.d_head)
        k = k.view(batch_size, seq_len, n_heads, self.d_head)
        v = v.view(batch_size, seq_len, n_heads, self.d_head)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q = apply_rope(q, freqs_complex)
        k = apply_rope(k, freqs_complex)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        output = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        output = output.transpose(1, 2)
        output = output.contiguous().view(batch_size, seq_len, d_model)

        output = self.out(output)

        return output

class swiGLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ffn, bias=False)
        self.w_up = nn.Linear(d_model, d_ffn, bias=False)
        self.w_down = nn.Linear(d_ffn, d_model, bias=False)
        nn.init.normal_(self.w_down.weight, mean=0.0, std=residual_std)
    def forward(self, x):
        x1 = self.w_gate(x)
        x1 = F.silu(x1)
        x2 = self.w_up(x)
        res = x1 * x2
        res = self.w_down(res)
        return res

class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model, eps=e_norm)
        self.norm2 = nn.RMSNorm(d_model, eps=e_norm)
        self.att = MultiHeadAttention()
        self.swiglu = swiGLU()
    def forward(self, x, freqs_complex):
        x1 = self.norm1(x)
        h = self.att(x1, freqs_complex)
        x = x + h
        x2 = self.norm2(x)
        x = x + self.swiglu(x2)
        return x

class Model(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.mlist = nn.ModuleList([TransformerBlock() for _ in range(n_layers)])
        self.rms = nn.RMSNorm(d_model, eps=e_norm)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight
        nn.init.normal_(self.lm_head.weight, 0.0, 0.02)
        tens = precompute_rope(d_model // n_heads, context_length, theta_freq, device)
        self.register_buffer("freqs_complex", tens)
    def forward(self, idx):
        batch_size, seq_len = idx.shape
        freqs = self.freqs_complex[:seq_len]
        x = self.embedding(idx)
        for layer in self.mlist:
            x = layer(x, freqs)
        x = self.rms(x)
        logits = self.lm_head(x)
        return logits
