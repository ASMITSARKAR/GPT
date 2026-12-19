from dataclasses import dataclass
import random
import numpy as np
import torch

@dataclass
class ModelConfig:
    vocab_size: int = 50257
    dim: int = 768
    n_layers: int = 12
    n_heads: int = 12
    n_kv_heads: int = 4
    max_seq_len: int = 1024
    norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    hidden_dim: int | None = None


    def __post_init__(self):
        if self.hidden_dim is None:
            self.hidden_dim = ((8 * self.dim + 767) // 768 ) * 256
        assert self.dim % self.n_heads == 0
        assert self.n_heads % self.n_kv_heads == 0
        assert (self.dim // self.n_heads) % 2 == 0


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

@dataclass
class TrainConfig:
    batch_size: int = 8
    grad_accum_steps: int = 8
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 200
    max_steps: int = 5000
    weight_decay: float = 0.1
    eval_interval: int = 250
    eval_iters: int = 20
    seed: int = 42

    def __post_init__(self):
        assert self.batch_size >= 1
        assert self.grad_accum_steps >= 1
        assert 0.0 <= self.min_lr <= self.lr
        assert 0 <= self.warmup_steps < self.max_steps
        assert self.weight_decay >= 0.0
        assert self.eval_interval >= 1
        assert self.eval_iters >= 1

def configure_runtime(force_cpu: bool = False):
    if not force_cpu and torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability()
        if major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            return "cuda", torch.bfloat16, True, False
        # T4 (sm75): no native bf16 or TF32
        return "cuda", torch.float16, True, True
    return "cpu", torch.float32, False, False