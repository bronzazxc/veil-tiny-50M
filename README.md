# veil

A tiny decoder-only transformer in plain PyTorch. About 50M parameters by default, but you can [tweak pretty much everything](veil/config.py).

RoPE, RMSNorm, QK-Norm, SwiGLU and tied embeddings. The whole model fits in [about 100 lines](veil/model.py).

## Try it

You only need PyTorch for this bit. Run it from the repo root.

```python
import torch
from veil.config import ModelConfig
from veil.model import Model

model = Model(ModelConfig())
tokens = torch.randint(model.config.vocab_size, (1, 32))
print(model(tokens).shape)  # torch.Size([1, 32, 16384])
```

## Train it

Drop a `python-pretrain.parquet` file with a `content` column in the repo root.

```sh
python -m pip install -r requirements.txt
python veil/prepare_data.py
python veil/train.py
```

You can also run `python train.py` or `python inference.py` from inside `veil/`. Scripts look for input files in the current directory first, then in the repo root. Training checkpoints and prepared data are written to the current directory. The original `python -m veil.train` command still works from the repo root.

I trained the included 16k BPE tokenizer on Python code. If you want your own, run `python -m veil.veil_bpe` before preparing the data. It'll overwrite the tokenizer, so keep a copy for old checkpoints.
