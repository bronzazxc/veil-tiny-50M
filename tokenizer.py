import re
import pyarrow.parquet as pq
import tiktoken
import torch

enc = tiktoken.get_encoding("gpt2")
vocab_size = enc.n_vocab
eot = enc.eot_token
