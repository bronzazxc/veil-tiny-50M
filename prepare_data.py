import re
import pyarrow.parquet as pq
import tiktoken
import torch
import numpy as np

enc = tiktoken.get_encoding("gpt2")
vocab_size = enc.n_vocab
eot = enc.eot_token

table = pq.read_table("python-pretrain.parquet", columns=["content"])
texts = table["content"].to_pylist()

# Убираем префиксы StarCoder вида <reponame>...<gh_stars>1-10 и <gh_stars>0 в начале файла
meta_prefix = re.compile(r"^(?:<reponame>[^<]+)?(?:<gh_stars>[^\s<]+\s*)?")

tokens = []
for text in texts:
    if text:
        clean_text = meta_prefix.sub("", text, count=1)
        tokens.extend(enc.encode_ordinary(clean_text))
        tokens.append(eot)

data = torch.tensor(tokens, dtype=torch.long)


arr = np.array(data, dtype=np.uint16)
arr.tofile("data.bin")


print(f"сохранено {len(arr)} в data.bin")
