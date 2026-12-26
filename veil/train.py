from dataclasses import asdict
from datetime import timedelta
from time import perf_counter

import torch
import torch.nn.functional as F

if __package__:
    from veil._paths import input_path
    from veil.config import ModelConfig, TrainConfig
    from veil.dataset import get_batch, load_data
    from veil.model import Model
else:
    from _paths import input_path
    from config import ModelConfig, TrainConfig
    from dataset import get_batch, load_data
    from model import Model


def make_optimizer(model, config):
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [
        {"params": [p for p in params if p.ndim >= 2], "weight_decay": config.weight_decay},
        {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=config.max_lr)


def make_scheduler(optimizer, config):
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.01, total_iters=config.warmup_steps
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.max_steps - config.warmup_steps, eta_min=config.min_lr
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, [warmup, cosine], milestones=[config.warmup_steps]
    )


def batch_loss(model, data, batch_size):
    device = model.embedding.weight.device
    x, y = get_batch(data, batch_size, model.config.context_length, device)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        logits = model(x)
        return F.cross_entropy(logits.flatten(0, 1), y.reshape(-1))


def train_step(model, data, optimizer, config):
    optimizer.zero_grad(set_to_none=True)
    total = 0
    for _ in range(config.accumulation_steps):
        loss = batch_loss(model, data, config.batch_size) / config.accumulation_steps
        loss.backward()
        total += loss.detach()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
    optimizer.step()
    return total, grad_norm


@torch.no_grad()
def evaluate(model, data, config):
    model.eval()
    losses = [batch_loss(model, data, config.batch_size) for _ in range(config.eval_iters)]
    model.train()
    return torch.stack(losses).mean().item()


def save_checkpoint(path, model, optimizer):
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": asdict(model.config),
    }, path)


def train(model_config: ModelConfig, config: TrainConfig):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_data, val_data = load_data(config.data_path)
    model = Model(model_config).to(device)
    optimizer = make_optimizer(model, config)
    scheduler = make_scheduler(optimizer, config)
    # Keep the original module for portable checkpoints without _orig_mod prefixes.
    net = torch.compile(model) if config.compile_model and device == "cuda" else model

    tokens_per_step = config.batch_size * model_config.context_length * config.accumulation_steps
    last_log = 0
    running_loss = 0
    train_seconds = 0.0
    timer = perf_counter()
    for step in range(1, config.max_steps + 1):
        lr = optimizer.param_groups[0]["lr"]
        loss, grad_norm = train_step(net, train_data, optimizer, config)
        scheduler.step()
        running_loss += loss

        eval_now = step == 1 or step % config.eval_interval == 0 or step == config.max_steps
        log_now = eval_now or step % config.log_interval == 0
        save_now = step % config.save_interval == 0
        if not (log_now or eval_now or save_now):
            continue
        if device == "cuda":
            torch.cuda.synchronize()
        train_seconds += perf_counter() - timer

        if log_now:
            val_loss = f"{evaluate(net, val_data, config):.4f}" if eval_now else "--"
            count = step - last_log
            tps = eta = "--"
            if step > 1:
                seconds = train_seconds / count
                tps = round(tokens_per_step / seconds)
                eta = timedelta(seconds=round((config.max_steps - step) * seconds))
            print(
                f"step: {step} | train loss: {running_loss.item()/count:.4f} | val loss: {val_loss} | lr: {lr:.3e}"
                f"\nETA: {eta} | grad_norm: {grad_norm.item():.4f} | tps: {tps}",
                flush=True,
            )
            running_loss = 0
            train_seconds = 0.0
            last_log = step
        if save_now:
            save_checkpoint(f"veil-{config.version}-latest-chk.pt", model, optimizer)
        timer = perf_counter()

    save_checkpoint(f"veil-{config.version}.pt", model, optimizer)


if __name__ == "__main__":
    if __package__:
        from veil.tokenizer import vocab_size
    else:
        from tokenizer import vocab_size

    train(ModelConfig(vocab_size=vocab_size, n_kv_heads=4), TrainConfig(data_path=str(input_path("data.bin"))))
