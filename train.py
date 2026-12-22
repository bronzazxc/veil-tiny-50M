from datetime import timedelta
from time import perf_counter

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import model

epochs = 13000
data = np.memmap("data.bin", dtype=np.uint16, mode="r") # готовый тензор датасета
max_lr = 3e-4
min_lr = 3e-5
warm_up = int(0.05 * epochs)
accumulation_steps = 2
batch_size = 32
step_loss = 0
weight_decay = 0.1

n = int(0.95 * len(data))
train_data = data[:n]
val_data = data[n:]


def get_batch(split):
    src = train_data if split == "train" else val_data
    ix = torch.randint(0, len(src) - context_length, (batch_size,))
    x = torch.stack([torch.from_numpy(src[i : i + context_length].astype(np.int64)) for i in ix]).to(device)
    y = torch.stack([torch.from_numpy(src[i + 1 : i + context_length + 1].astype(np.int64)) for i in ix]).to(device)
    return x, y

device = model.device
model_1 = model.Model(model.vocab_size).to(device)
model_1 = torch.compile(model_1)

decay_params = []
no_decay_params = []

for param in model_1.parameters():
    if not param.requires_grad:
        continue
    if param.ndim >= 2:
        decay_params.append(param)
    else:
        no_decay_params.append(param)

optim_groups = [
    {"params": decay_params, "weight_decay": weight_decay},
    {"params": no_decay_params, "weight_decay": 0.0},
]
optimizer = torch.optim.AdamW(optim_groups, lr=max_lr)
cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs-warm_up, eta_min=min_lr)
warmup = torch.optim.lr_scheduler.LinearLR(
    optimizer,
    start_factor=0.01,
    end_factor=1.0,
    total_iters=warm_up,
)
scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warm_up])
context_length = model.context_length

@torch.no_grad()
def estimate_val(eval_iters=20):
    model_1.eval()
    losses = torch.zeros(eval_iters)
    for k in range(eval_iters):
        x, y = get_batch('val')
        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
            logits = model_1(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        losses[k] = loss.item()
    model_1.train()
    return losses.mean().item()


tokens_per_step = batch_size * context_length * accumulation_steps
train_seconds = 0.0
last_log_step = 0
interval_start = perf_counter()
for epoch in range(epochs):
    optimizer.zero_grad(set_to_none=True)
    for i in range(accumulation_steps):
        xb, yb = get_batch('train')
        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
            logits = model_1(xb)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1))
            loss = loss / accumulation_steps
        loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model_1.parameters(), 1.0)
    optimizer.step()
    scheduler.step()
    log_step = epoch % 200 == 0
    eval_step = epoch % 300 == 0
    save_step = epoch % 1000 == 0
    if log_step or eval_step or save_step:
        if device == 'cuda':
            torch.cuda.synchronize()
        train_seconds += perf_counter() - interval_start
    if eval_step:
        tr_val = estimate_val()
    if log_step:
        if epoch == 0:
            tps = eta = "--"
        else:
            seconds_per_step = train_seconds / (epoch - last_log_step)
            tps = round(tokens_per_step / seconds_per_step)
            eta = timedelta(seconds=round((epochs - epoch - 1) * seconds_per_step))
        print(f"step: {epoch} | abs loss: {loss.item() * accumulation_steps:.4f} | val loss: {tr_val} | lr: {scheduler.get_last_lr()}"
              f"\nETA: {eta} | grad_norm: {grad_norm.item():.4f} | tps: {tps}")
        last_log_step = epoch
        train_seconds = 0.0
    if save_step:
        torch.save({
            'model_state_dict': model_1._orig_mod.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'config': {
                'vocab_size': model.vocab_size,
                'd_model': model.d_model,
                'n_heads': model.n_heads,
                'n_layers': model.n_layers,
            }
        }, 'veil-0.0.3-latest-chk.pt')
    if log_step or eval_step or save_step:
        interval_start = perf_counter()

torch.save({
    'model_state_dict': model_1._orig_mod.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'config': {
        'vocab_size': model.vocab_size,
        'd_model': model.d_model,
        'n_heads': model.n_heads,
        'n_layers': model.n_layers,
    }
}, 'veil-0.0.3.pt')
