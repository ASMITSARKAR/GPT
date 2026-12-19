import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + self.eps)
        return (out*self.weight.float()).to(x.dtype)

def precompute_rope(head_dim: int, max_seq_len: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0/(theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(positions, freqs)
    return torch.cos(angles), torch.sin(angles)

def _rotate_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    xf = x.float();
    d_half = xf.shape[-1] // 2
    x1, x2 = xf[..., :d_half], xf[..., d_half:]
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.cat([y1, y2], dim=-1).to(x.dtype)

def apply_rotary_emb(
        xq: torch.Tensor,
        xk: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.float().unsqueeze(0).unsqueeze(2)
    sin = sin.float().unsqueeze(0).unsqueeze(2)
    return _rotate_half(xq, cos, sin), _rotate_half(xk, cos, sin)

def silu(x: torch.Tensor) -> torch.Tensor:
    return x*torch.sigmoid(x)

def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    B, T, n_kv_heads, head_dim = x.shape
    return (
        x[:, :, :, None, :]
        .expand(B, T, n_kv_heads,n_rep, head_dim)
        .reshape(B, T, n_kv_heads*n_rep, -1)
    )

def make_causal_mask(seq_len: int, device: torch.device | str = "cpu") -> torch.Tensor:
    # Boolean mask: True = allowed to attend (lower-triangular, including diagonal)
    return torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))


class Attention(nn.Module):
    def __init__(self,  cfg: ModelConfig, use_sdpa: bool = True):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.dim // cfg.n_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.use_sdpa = use_sdpa

        self.wq = nn.Linear(cfg.dim, self.n_heads*self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.dim, self.n_kv_heads*self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.dim, self.n_kv_heads*self.head_dim, bias=False)
        self.wo = nn.Linear(self.n_heads * self.head_dim, cfg.dim, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None, start_pos: int = 0) -> torch.Tensor:
        B, T, _ = x.shape

        q = self.wq(x).view(B, T, self.n_heads, self.head_dim)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim)

        q, k = apply_rotary_emb(q, k, cos, sin)

        if kv_cache is not None:
            cache_k, cache_v = kv_cache
            cache_k[:B, start_pos:start_pos + T] = k
            cache_v[:B, start_pos:start_pos + T] = v
            k = cache_k[:B, :start_pos + T]
            v = cache_v[:B, :start_pos + T]

        k = repeat_kv(k, self.n_rep)
        v = repeat_kv(v, self.n_rep)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        T_q, T_k = q.shape[2], k.shape[2]

        if self.use_sdpa:
            if T_q == T_k:
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=  True)
            elif T_q == 1:
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal = False)
            else:
                pos_q = torch.arange(start_pos, start_pos + T_q, device=q.device)[:, None]
                pos_k = torch.arange(T_k, device=k.device)[None, :]
                mask = pos_k <= pos_q
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal = False)
        else:
            scale = 1.0 / math.sqrt(self.head_dim)
            if T_q == T_k:
                mask = make_causal_mask(T_q, device=q.device)
            elif T_q == 1:
                mask = torch.ones((1, T_k), dtype=torch.bool, device=q.device)
            else:
                pos_q = torch.arange(start_pos, start_pos + T_q, device=q.device)[:, None]
                pos_k = torch.arange(T_k, device=k.device)[:, None]
                mask = pos_k <= pos_q

            with torch.autocast(device_type=q.device.type, enabled=False):
                scores = (q.float() * scale) @ k.float().transpose(-2, -1)
                scores = scores.masked_fill(~mask, float("-inf"))
                probs = torch.softmax(scores, dim=-1)
                out = probs @ v.float()
            out = out.to(v.dtype)

        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.wo(out)


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w_gate = nn.Linear(cfg.dim, cfg.hidden_dim, bias=False)
        self.w_up = nn.Linear(cfg.dim, cfg.hidden_dim, bias=False)
        self.w_down = nn.Linear(cfg.hidden_dim, cfg.dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(silu(self.w_gate(x)) * self.w_up(x))