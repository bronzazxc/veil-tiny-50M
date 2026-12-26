import argparse
from pathlib import Path

import torch

if __package__:
    from veil._paths import input_path
    from veil.config import VERSION, GenerationConfig, ModelConfig
    from veil.model import Model
else:
    from _paths import input_path
    from config import VERSION, GenerationConfig, ModelConfig
    from model import Model


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    weights = checkpoint["model_state_dict"]
    settings = dict(checkpoint["config"])
    # Early checkpoints stored only four architecture fields.
    legacy_bpe = settings.get("vocab_size") == 16384 and "context_length" not in settings
    settings.setdefault("context_length", weights["freqs_complex"].size(0))
    settings.setdefault("d_ffn", weights["mlist.0.swiglu.w_up.weight"].size(0))
    settings.setdefault("qk_norm", "mlist.0.att.q_norm.weight" in weights)
    model = Model(ModelConfig(**settings))
    model.load_state_dict(weights)
    model.use_legacy_bpe = legacy_bpe
    return model.to(device).eval()


@torch.inference_mode()
def generate(model, prompt: str, config: GenerationConfig) -> str:
    if model.config.vocab_size == 50257:
        import tiktoken

        tokenizer = tiktoken.get_encoding("gpt2")
        ids = tokenizer.encode_ordinary(prompt)
        eot = tokenizer.eot_token
    else:
        if __package__:
            from veil.tokenizer import enc as tokenizer, eot
        else:
            from tokenizer import enc as tokenizer, eot

        if getattr(model, "use_legacy_bpe", False):
            from tokenizers import Tokenizer

            tokenizer = Tokenizer.from_file(str(Path(__file__).with_name("veil-bpe-16k.json")))
            eot = tokenizer.token_to_id("<|endoftext|>")

        if tokenizer.get_vocab_size() != model.config.vocab_size:
            raise ValueError("Размер словаря модели не совпадает с токенизатором")
        ids = tokenizer.encode(prompt).ids

    if not ids:
        raise ValueError("Пустой промпт")
    tokens = torch.tensor([ids], device=model.embedding.weight.device)
    for _ in range(config.max_new_tokens):
        logits = model(tokens[:, -model.config.context_length:])[:, -1, :]
        seen = tokens.unique()
        values = logits[:, seen]
        penalty = config.repetition_penalty
        logits[:, seen] = torch.where(values < 0, values * penalty, values / penalty)
        logits = logits / config.temperature
        threshold = logits.topk(config.top_k).values[:, -1:]
        logits[logits < threshold] = -torch.inf
        next_token = torch.multinomial(logits.softmax(dim=-1), 1)
        if next_token.item() == eot:
            break
        tokens = torch.cat((tokens, next_token), dim=1)
    return tokenizer.decode(tokens[0].tolist())


def main():
    parser = argparse.ArgumentParser(description="Generate text with Veil")
    parser.add_argument("checkpoint", nargs="?", default=f"veil-{VERSION}.pt")
    path = input_path(parser.parse_args().checkpoint)
    if not path.is_file():
        parser.error(f"Checkpoint not found: {path}. Pass a trained .pt file as the first argument.")
    prompt = input("Enter your prompt: ")
    if not prompt:
        raise SystemExit("Пустой промпт")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(path, device)
    print(generate(model, prompt, GenerationConfig()))


if __name__ == "__main__":
    main()
