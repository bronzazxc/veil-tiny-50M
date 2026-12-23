import numpy as np
import torch


def load_data(path):
    data = np.memmap(path, dtype=np.uint16, mode="r")
    split = int(0.95 * len(data))
    return data[:split], data[split:]


def get_batch(data, batch_size, context_length, device):
    starts = torch.randint(len(data) - context_length, (batch_size,)).numpy()
    windows = data[starts[:, None] + np.arange(context_length + 1)]
    tokens = torch.as_tensor(windows, dtype=torch.long, device=device)
    return tokens[:, :-1], tokens[:, 1:]
