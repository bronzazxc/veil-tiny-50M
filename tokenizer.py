from tokenizers import Tokenizer

enc = Tokenizer.from_file('veil-bpe-16k.json')
vocab_size = enc.get_vocab_size()
eot = enc.token_to_id('<|endoftext|>')
