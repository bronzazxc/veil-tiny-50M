from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers import pre_tokenizers
from tokenizers import decoders
import pyarrow.parquet as pq

if __package__:
    from veil._paths import input_path
else:
    from _paths import input_path


vocab_size = 16384
min_freq = 3
max_token_len = 64
batch_size = 1000
dataset_path = input_path("python-pretrain.parquet")
save_path = str(Path(__file__).with_name("veil-general-16k.json"))


def batch_iterator(train_rows):
    completed = 0
    parquet_file = pq.ParquetFile(dataset_path)
    for batch in parquet_file.iter_batches(batch_size=batch_size, columns=["content"]):
        yield [text for text in batch["content"].to_pylist() if text is not None]
        completed += batch_size
        if completed >= train_rows:
            break


def main():
    bpe_alg = BPE()
    tokenizer = Tokenizer(bpe_alg)
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tokenizer.decoder = decoders.ByteLevel()
    spec_tokens = ['<|endoftext|>', '<|pad|>', '<|bos|>', '<|user|>', '<|assistant|>', '<|fim_prefix|>', '<|fim_middle|>', '<|fim_suffix|>']
    initial_alphabet = pre_tokenizers.ByteLevel.alphabet()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_freq,
        special_tokens=spec_tokens,
        initial_alphabet=initial_alphabet,
        max_token_length=max_token_len,
        show_progress=True
    )
    train_rows = int(pq.read_metadata(dataset_path).num_rows * 0.95)
    tokenizer.train_from_iterator(batch_iterator(train_rows), trainer=trainer, length=train_rows)
    tokenizer.save(save_path)


if __name__ == "__main__":
    main()
