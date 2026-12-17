import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import model
import tokenizer

device = model.device
model_1 = model.Model(model.vocab_size).to(device)

temperature = 0.3
max_new_tokens = 50

checkpoint = torch.load('veil-0.0.1.pt', map_location=device)
model_1.load_state_dict(checkpoint['model_state_dict'])
model_1.eval()

prompt = tokenizer.enc.encode("def binary_search(")
prompt = torch.tensor(prompt, dtype=torch.long).unsqueeze(0).to(device)
idx = prompt

with torch.no_grad():
    for _ in range(max_new_tokens):
        x = idx[:, -model.context_length:]
        res = model_1(x)
        res = res[:, -1, :]
        logits = res / temperature
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, next_token), dim=1)
    output = idx[0].tolist()
    output = tokenizer.enc.decode(output)
    print(output)
