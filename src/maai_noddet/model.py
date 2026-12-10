"""Nod detection network: head-motion encoder + language-specific Mimi audio encoders -> chunked Conformer.

The attention mask decides how far into the future each frame may look: ``chunk=1`` is fully causal
(online, no lookahead), ``chunk=None`` attends over the whole window (offline). All convolutions are causal.
The state dict layout is the one of the training code, so trained checkpoints load without conversion.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# language_id of the language-specific audio encoders
LANGUAGE_IDS = {"ja": 0, "en": 1}


class CausalConv1d(nn.Conv1d):
    def __init__(self, cin, cout, k, groups=1):
        super().__init__(cin, cout, k, groups=groups)
        self.pad = k - 1

    def forward(self, x):  # (B, C, T)
        return super().forward(F.pad(x, (self.pad, 0)))


def chunk_mask(T, chunk, left, device):
    """(T, T) bool, True = may attend. chunk=None -> full attention."""
    if chunk is None:
        return None
    i = torch.arange(T, device=device)
    c = i // chunk
    hi = (c + 1) * chunk
    lo = c * chunk - left
    j = i[None, :]
    return (j < hi[:, None]) & (j >= lo[:, None])


def rope(x, base=10000.0, pos=None):  # (B, H, T, Dh)
    T, dh = x.shape[-2], x.shape[-1]
    freqs = 1.0 / base ** (torch.arange(0, dh, 2, device=x.device).float() / dh)
    if pos is None:
        pos = torch.arange(T, device=x.device)
    ang = pos.float()[:, None] * freqs[None]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x, mask):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(rope(q), rope(k), v, attn_mask=mask)
        return self.out(y.transpose(1, 2).reshape(B, T, D))


class CrossFusion(nn.Module):
    """Head frames attend over self + partner audio frames under the same chunk mask (no future audio online).
    A learned null key lets a frame attend to "no audio"."""

    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.norm_q, self.norm_kv = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.kv, self.out = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.null = nn.Parameter(torch.zeros(1, 1, d))
        self.drop = nn.Identity()
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.SiLU(), nn.Identity(),
                                nn.Linear(4 * d, d), nn.Identity())

    def forward(self, x, audio, present, mask):
        B, T, D = x.shape
        dh = D // self.h
        q = self.q(self.norm_q(x)).view(B, T, self.h, dh).transpose(1, 2)
        kv = self.kv(torch.cat([self.null.expand(B, 1, D), self.norm_kv(audio)], 1))
        k, v = kv.view(B, 1 + 2 * T, 2, self.h, dh).permute(2, 0, 3, 1, 4)
        t = torch.arange(T, device=x.device)
        k = torch.cat([k[:, :, :1], rope(k[:, :, 1:], pos=torch.cat([t, t]))], 2)
        tm = torch.ones(T, T, dtype=torch.bool, device=x.device) if mask is None else mask
        allowed = torch.cat([tm, tm], 1)[None] & present[:, None, :]
        allowed = torch.cat([torch.ones(B, T, 1, dtype=torch.bool, device=x.device), allowed], 2)
        y = F.scaled_dot_product_attention(rope(q), k, v, attn_mask=allowed[:, None])
        x = x + self.out(y.transpose(1, 2).reshape(B, T, D))
        return x + self.ff(x)


class ConvModule(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.pw1 = nn.Conv1d(d, 2 * d, 1)
        self.dw = CausalConv1d(d, d, k, groups=d)
        self.norm = nn.LayerNorm(d)
        self.pw2 = nn.Conv1d(d, d, 1)

    def forward(self, x):
        y = F.glu(self.pw1(x.transpose(1, 2)), dim=1)
        y = self.norm(self.dw(y).transpose(1, 2)).transpose(1, 2)
        return self.pw2(F.silu(y)).transpose(1, 2)


class ConformerBlock(nn.Module):
    def __init__(self, d, heads, ff, k):
        super().__init__()

        def ffn():
            return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, ff), nn.SiLU(), nn.Identity(),
                                 nn.Linear(ff, d), nn.Identity())

        self.ff1, self.ff2 = ffn(), ffn()
        self.norm_att, self.att = nn.LayerNorm(d), Attention(d, heads)
        self.norm_conv, self.conv = nn.LayerNorm(d), ConvModule(d, k)
        self.norm_out = nn.LayerNorm(d)

    def forward(self, x, mask):
        x = x + 0.5 * self.ff1(x)
        x = x + self.att(self.norm_att(x), mask)
        x = x + self.conv(self.norm_conv(x))
        x = x + 0.5 * self.ff2(x)
        return self.norm_out(x)


class HeadEncoder(nn.Module):
    def __init__(self, din, d):
        super().__init__()
        self.inp = nn.Linear(din, d)
        self.convs = nn.ModuleList([CausalConv1d(d, d, 5) for _ in range(2)])
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        x = self.inp(x).transpose(1, 2)
        for conv in self.convs:
            x = x + F.gelu(conv(x))
        return self.norm(x.transpose(1, 2))


class AudioEncoder(nn.Module):
    """Mimi latents (12.5 Hz) -> model rate (25 Hz), delayed so frame i only sees fully received audio."""

    def __init__(self, din, d):
        super().__init__()
        self.norm_in = nn.LayerNorm(din)
        self.inp = nn.Linear(din, d)
        self.conv = CausalConv1d(d, d, 3)
        self.norm = nn.LayerNorm(d)

    def forward(self, m, T):
        x = self.inp(self.norm_in(m)).transpose(1, 2)
        x = self.norm((x + F.gelu(self.conv(x))).transpose(1, 2))
        x = x.repeat_interleave(2, dim=1)
        return F.pad(x, (0, 0, 1, 0))[:, :T]  # Mimi frame k is complete at the end of model frame 2k+1


class NodNet(nn.Module):
    """Per-frame nod logits from head-motion features and optional own / partner speech (Mimi latents)."""

    def __init__(self, head_dim, mimi_dim=512, d=128, layers=4, heads=4, ff=512, conv_kernel=15,
                 left_context=200, audio_languages=("ja",), start_head=True, reg_head=True, role_embed=True):
        super().__init__()
        self.head_dim, self.left_context = head_dim, left_context
        self.audio_languages = tuple(audio_languages)
        if unknown := set(self.audio_languages) - set(LANGUAGE_IDS):
            raise ValueError(f"unknown audio languages {sorted(unknown)}; known: {list(LANGUAGE_IDS)}")
        self.head_enc = HeadEncoder(head_dim, d)
        for lang in self.audio_languages:
            setattr(self, f"audio_enc_{lang}", AudioEncoder(mimi_dim, d))
        if role_embed:
            self.role = nn.Parameter(torch.zeros(2, d))  # self, partner
        else:
            self.register_buffer("role", torch.zeros(2, d))
        self.missing = nn.Parameter(torch.zeros(2, d))  # replaces an absent audio stream
        self.missing_head = nn.Parameter(torch.zeros(d))
        self.fuse_norm = nn.LayerNorm(d)
        self.cross = CrossFusion(d, heads)
        self.blocks = nn.ModuleList([ConformerBlock(d, heads, ff, conv_kernel) for _ in range(layers)])
        self.nod_head = nn.Linear(d, 1)
        # auxiliary heads of training (kept so that checkpoints load strictly; not used at inference)
        self.self_head = nn.Linear(d, 3)
        self.partner_head = nn.Linear(d, 1)
        self.start_head = nn.Linear(d, 1) if start_head else None
        self.reg_head = nn.Linear(d, 2) if reg_head else None

    def forward(self, head, mimi_self=None, mimi_partner=None, chunk=None, language="ja"):
        """head (B, T, head_dim) normalised features; mimi_* (B, ceil(T/2), 512) or None -> nod logits (B, T)."""
        if language not in self.audio_languages and (mimi_self is not None or mimi_partner is not None):
            raise ValueError(f"this model has audio encoders for {list(self.audio_languages)} only")
        B, T, _ = head.shape
        x = self.head_enc(head)
        mask = chunk_mask(T, chunk, self.left_context, x.device)
        streams, present = [], []
        for r, m in enumerate((mimi_self, mimi_partner)):
            if m is None:
                streams.append(self.missing[r].expand(B, T, -1))
                present.append(torch.zeros(B, T, dtype=torch.bool, device=x.device))
            else:
                streams.append(getattr(self, f"audio_enc_{language}")(m, T) + self.role[r])
                present.append(torch.ones(B, T, dtype=torch.bool, device=x.device))
        x = self.cross(x, torch.cat(streams, 1), torch.cat(present, 1), mask)
        x = self.fuse_norm(x)
        for blk in self.blocks:
            x = blk(x, mask)
        return self.nod_head(x)[..., 0]
