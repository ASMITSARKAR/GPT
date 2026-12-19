import torch
import torch.nn as nn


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