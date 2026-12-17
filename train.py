import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import model
from tokenizer import data  # готовый тензор датасета

device = model.device
model_1 = model.Model().to(device)
optimizer = torch.optim.AdamW(model_1.parameters(), lr=3e-4)

if not isinstance(data, torch.Tensor):
    data = torch.tensor(data, dtype=torch.long)
elif data.dtype != torch.long:
    data = data.long()

context_length = model.context_length

for epoch in range(5000):
    i = torch.randint(0, len(data) - context_length - 1, (1,)).item()

    xb = data[i : i + context_length].unsqueeze(0).to(device)
    yb = data[i + 1 : i + context_length + 1].unsqueeze(0).to(device)

    with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
        logits = model_1(xb)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1))

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model_1.parameters(), 1.0)
    optimizer.step()

    if epoch % 100 == 0:
        print(f"step: {epoch} | loss: {loss.item():.4f}")

torch.save({
    'model_state_dict': model_1.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'config': {
        'vocab_size': model.vocab_size,
        'd_model': model.d_model,
        'n_heads': model.n_heads,
        'n_layers': model.n_layers,
    }
}, 'veil-0.0.1.pt')
