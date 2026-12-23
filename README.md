# veil-tiny-50M

Tiny, fast and modern decoder-only framework, for training tiny LLM's.

## Usage

Install dependencies with `python -m pip install -r requirements.txt`. Run the following commands from the repository root.

## More detailed info

The tokenizer that is included in `veil/veil-bpe-16k.json` is currently trained on Python dataset. Running `python -m veil.veil_bpe` retrains and replaces it. Existing checkpoints require their original vocabulary.

## Architecture

It uses RoPE, swiGLU, RMSNorm, QKnorm and much more features to stay modern and lightweight in the same time. With default config, model has around 50M parameters.
