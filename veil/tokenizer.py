from pathlib import Path

from tokenizers import Tokenizer

enc = Tokenizer.from_file(str(Path(__file__).with_name("veil-general-16k.json")))
vocab_size = enc.get_vocab_size()
eot = enc.token_to_id('<|endoftext|>')
