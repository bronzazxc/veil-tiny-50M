# Veil 0.0.4

A tiny decoder-only transformer in plain PyTorch. About 50M parameters by default, but you can [tweak pretty much everything](veil/config.py).

The default training setup uses a 1,024-token context and grouped-query attention with 8 query heads and 4 KV heads. The [model](veil/model.py) also uses RoPE, RMSNorm, QK-Norm, SwiGLU and tied embeddings.

## Try it

You only need PyTorch for this bit. Run it from the repo root.

```python
import torch
from veil.config import ModelConfig
from veil.model import Model

model = Model(ModelConfig(n_kv_heads=4))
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

The default 16K BPE tokenizer (`veil-general-16k.json`) was trained on a mix that includes FineWeb-Edu. Rebuild `data.bin` if you previously used the Python tokenizer. The two vocabularies assign different IDs to the same text.

Running `python -m veil.veil_bpe` overwrites the default tokenizer.

## Generate text

Training saves the final checkpoint as `veil-0.0.4.pt`. The release includes the source and tokenizer. You need trained weights to generate text.

```sh
python veil/inference.py
python veil/inference.py veil-0.0.4-latest-chk.pt
```

Early 16K checkpoints with the original four-field configuration use `veil-bpe-16k.json` automatically.
