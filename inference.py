import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import model
from tokenizer import enc, eot

device = model.device
model_1 = model.Model(model.vocab_size).to(device)

temperature = 0.5
max_new_tokens = 100
repetition_penalty = 1.15
top_k = 20

checkpoint = torch.load('veil-0.0.1.pt', map_location=device)
model_1.load_state_dict(checkpoint['model_state_dict'])
model_1.eval()

prompt = enc.encode("def is_even(n):")
prompt = torch.tensor(prompt, dtype=torch.long).unsqueeze(0).to(device)
idx = prompt

with torch.no_grad():
    for _ in range(max_new_tokens):
        x = idx[:, -model.context_length:]
        res = model_1(x)
        res = res[:, -1, :]
        logits = res
        for token_id in set(idx[0].tolist()):
            if logits[0, token_id] < 0:
                logits[0, token_id] *= repetition_penalty
            else:
                logits[0, token_id] /= repetition_penalty
        logits = res / temperature
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[:, [-1]]] = -float("Inf")
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        if next_token.item() == enc.eot_token:
            break
        idx = torch.cat((idx, next_token), dim=1)
    output = idx[0].tolist()
    output = enc.decode(output)
    print(output)

