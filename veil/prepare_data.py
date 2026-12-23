import pyarrow.parquet as pq
import numpy as np
from .tokenizer import enc, eot


def main():
    parquet_file = pq.ParquetFile("python-pretrain.parquet")
    total = 0

    with open("data.bin", "wb") as output:
        for batch in parquet_file.iter_batches(batch_size=1000, columns=["content"]):
            texts = [text for text in batch["content"].to_pylist() if text]
            tokens = []
            for encoded in enc.encode_batch(texts):
                tokens.extend(encoded.ids)
                tokens.append(eot)
            np.asarray(tokens, dtype=np.uint16).tofile(output)
            total += len(tokens)

    print(f"сохранено {total} в data.bin")


if __name__ == "__main__":
    main()
