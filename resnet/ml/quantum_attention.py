"""Stage 3: quantum-inspired attention classifier (pure PyTorch, runs on classical hardware).

Each selected feature becomes a token. Inside the attention layer every token is
mapped to a normalised complex "state vector" |psi_i> (two real projections form
the real and imaginary parts, then the vector is scaled to unit norm, like a
qubit register). Attention scores follow the Born rule / state fidelity:

    score_ij = | <psi_i | psi_j> |^2     (always in [0, 1])

and are sharpened by a learnable temperature before the softmax. Interference
between amplitudes (the phase part) is what separates this from a plain
dot-product attention.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class QuantumInspiredAttention(nn.Module):
    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        if dim % heads != 0:
            raise ValueError("dim must be divisible by heads")
        self.h, self.dh = heads, dim // heads
        self.re = nn.Linear(dim, dim)  # real amplitudes
        self.im = nn.Linear(dim, dim)  # imaginary amplitudes (phase information)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.log_scale = nn.Parameter(torch.tensor(1.5))  # learnable sharpness, exp(1.5) ~ 4.5
        self.drop = nn.Dropout(dropout)

    def _split(self, t):
        b, n, _ = t.shape
        return t.view(b, n, self.h, self.dh).transpose(1, 2)  # (B, heads, T, dh)

    def forward(self, x):
        re, im, v = self._split(self.re(x)), self._split(self.im(x)), self._split(self.v(x))
        norm = torch.sqrt(re.pow(2).sum(-1, keepdim=True) + im.pow(2).sum(-1, keepdim=True) + 1e-8)
        re, im = re / norm, im / norm  # unit-norm complex state per token

        # <psi_i|psi_j> = (re_i.re_j + im_i.im_j) + i (re_i.im_j - im_i.re_j)
        overlap_re = re @ re.transpose(-1, -2) + im @ im.transpose(-1, -2)
        overlap_im = re @ im.transpose(-1, -2) - im @ re.transpose(-1, -2)
        fidelity = overlap_re.pow(2) + overlap_im.pow(2)  # Born-rule probability

        attn = F.softmax(fidelity * self.log_scale.exp(), dim=-1)
        attn = self.drop(attn)
        ctx = (attn @ v).transpose(1, 2).reshape(x.shape[0], x.shape[1], -1)
        return self.out(ctx)


class _Block(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = QuantumInspiredAttention(dim, heads, dropout)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim)
        )

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


class QIAttentionClassifier(nn.Module):
    """Selected features (B, F) -> class logits (B, n_classes).

    token_size=1: every selected feature is its own token (cost grows with F squared; fine up to ~200 features).
    token_size=k: k consecutive selected features form ONE token (like a patch in a vision transformer), so
                  the attention cost depends on ceil(F / k) tokens and many more QAOA-selected features fit.
    """

    def __init__(self, n_features, dim=32, heads=4, depth=2, n_classes=2, dropout=0.2, token_size=1):
        super().__init__()
        self.token_size = token_size
        self.n_tokens = -(-n_features // token_size)  # ceil
        if token_size == 1:
            self.value_embed = nn.Parameter(torch.randn(n_features, dim) * 0.1)  # scales the feature value
            self.feature_id = nn.Parameter(torch.randn(n_features, dim) * 0.1)  # identifies which feature
        else:
            self.patch_embed = nn.Linear(token_size, dim)  # k feature values -> one token
            self.pos = nn.Parameter(torch.randn(self.n_tokens, dim) * 0.02)  # which group of features
        self.blocks = nn.Sequential(*[_Block(dim, heads, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, n_classes))

    def forward(self, x):
        if self.token_size == 1:
            tokens = x.unsqueeze(-1) * self.value_embed + self.feature_id  # (B, F, dim)
        else:
            pad = self.n_tokens * self.token_size - x.shape[1]
            if pad:
                x = F.pad(x, (0, pad))  # zero = the standardised mean, i.e. "no information"
            tokens = self.patch_embed(x.reshape(x.shape[0], self.n_tokens, self.token_size)) + self.pos
        tokens = self.blocks(tokens)
        return self.head(self.norm(tokens).mean(dim=1))
