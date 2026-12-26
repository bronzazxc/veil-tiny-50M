from dataclasses import dataclass
from math import isfinite, sqrt

VERSION = "0.0.4"


@dataclass(frozen=True, kw_only=True)
class ModelConfig:
    vocab_size: int = 16384
    d_model: int = 512
    n_layers: int = 12
    n_heads: int = 8
    d_ffn: int = 1536
    context_length: int = 1024
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    init_std: float = 0.02553
    embedding_std: float = 0.02
    qk_norm: bool = True
    n_kv_heads: int | None = None

    def __post_init__(self):
        for name in ("vocab_size", "d_model", "n_layers", "n_heads", "d_ffn", "context_length"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_kv_heads is not None:
            if type(self.n_kv_heads) is not int or self.n_kv_heads <= 0:
                raise ValueError("n_kv_heads must be a positive integer")
            if self.n_heads % self.n_kv_heads:
                raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.head_dim % 2:
            raise ValueError("RoPE requires an even head_dim")
        for name in ("norm_eps", "rope_theta", "init_std", "embedding_std"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def residual_std(self) -> float:
        return self.init_std / sqrt(2 * self.n_layers)


@dataclass(frozen=True, kw_only=True)
class TrainConfig:
    data_path: str = "data.bin"
    version: str = VERSION
    max_steps: int = 31000
    batch_size: int = 32
    accumulation_steps: int = 2
    max_lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_ratio: float = 0.05
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    log_interval: int = 10
    eval_interval: int = 300
    eval_iters: int = 20
    save_interval: int = 1000
    compile_model: bool = True

    @property
    def warmup_steps(self) -> int:
        return max(1, int(self.warmup_ratio * self.max_steps))


@dataclass(frozen=True, kw_only=True)
class GenerationConfig:
    temperature: float = 0.5
    max_new_tokens: int = 100
    repetition_penalty: float = 1.15
    top_k: int = 20
