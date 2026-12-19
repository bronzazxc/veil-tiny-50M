import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import model

epochs = 10000
data = np.memmap("data.bin", dtype=np.uint16, mode="r") # готовый тензор датасета
max_lr = 3e-4
min_lr = 3e-5
warm_up = int(0.05 * epochs)
accumulation_steps = 4
# if not isinstance(data, torch.Tensor):
#     data = torch.tensor(data, dtype=torch.long)
# elif data.dtype != torch.long:
#     data = data.long()

batch_size = 32
n = int(0.95 * len(data))
train_data = data[:n]
val_data = data[n:]


def get_batch(split):
    src = train_data if split == "train" else val_data
    ix = torch.randint(0, len(src) - context_length - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(src[i : i + context_length].astype(np.int64)) for i in ix]).to(device)
    x = x.to(torch.long)
    y = torch.stack([torch.from_numpy(src[i + 1 : i + context_length + 1].astype(np.int64)) for i in ix]).to(device)
    y = y.to(torch.long)

    return x, y

device = model.device
model_1 = model.Model(model.vocab_size).to(device)
model_1 = torch.compile(model_1)
optimizer = torch.optim.AdamW(model_1.parameters(), lr=max_lr)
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


for epoch in range(epochs):
    optimizer.zero_grad(set_to_none=True)
    for i in range(accumulation_steps):
        xb, yb = get_batch('train')
        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
            logits = model_1(xb)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1))
            loss = loss / accumulation_steps
        loss.backward()
    torch.nn.utils.clip_grad_norm_(model_1.parameters(), 1.0)
    optimizer.step()
    scheduler.step()
    if epoch % 300 == 0:
        tr_val = estimate_val()
    if epoch % 200 == 0:
        print(f"step: {epoch} | abs loss: {loss.item() * accumulation_steps:.4f} | val loss: {tr_val} | lr: {scheduler.get_last_lr()}")
        # doing some bullshit straight up here cuz i dont want to really count loss, we have +-0.02 loss around it (even this fcking loss is counted, everything is a lie. learn maths. be smarter than me)
    if epoch % 1000 == 0:
        torch.save({
            'model_state_dict': model_1._orig_mod.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'config': {
                'vocab_size': model.vocab_size,
                'd_model': model.d_model,
                'n_heads': model.n_heads,
                'n_layers': model.n_layers,
            }
        }, 'veil-0.0.2-latest-chk.pt')

torch.save({
    'model_state_dict': model_1._orig_mod.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'config': {
        'vocab_size': model.vocab_size,
        'd_model': model.d_model,
        'n_heads': model.n_heads,
        'n_layers': model.n_layers,
    }
}, 'veil-0.0.2.pt')
