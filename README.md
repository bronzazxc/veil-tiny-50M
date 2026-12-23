# veil-tiny-50M

A small transformer for Python code generation with RoPE, SwiGLU, RMSNorm and tied embeddings.

## Usage

Install dependencies with `python -m pip install -r requirements.txt`. Run the following commands from the repository root.

| Command | Purpose |
| --- | --- |
| `python -m veil.inference` | Generate code using a local `veil-0.0.3.pt` checkpoint |
| `python -m veil.prepare_data` | Convert `python-pretrain.parquet` into `data.bin`, replacing any previous file |
| `python -m veil.train` | Train a new model from `data.bin` |
| `python -m unittest -v test_model` | Run model tests |

The tokenizer is included in `veil/veil-bpe-16k.json`. Running `python -m veil.veil_bpe` retrains and replaces it. Existing checkpoints require their original vocabulary.
