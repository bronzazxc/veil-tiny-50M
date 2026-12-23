import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

import torch

from veil.config import ModelConfig
from veil.inference import load_model
from veil.model import Model


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.config = ModelConfig(
            vocab_size=128, d_model=32, d_ffn=64, n_layers=2, n_heads=4, context_length=16
        )

    def test_invalid_heads(self):
        for heads in (0, 3, 32):
            with self.subTest(heads=heads), self.assertRaises(ValueError):
                replace(self.config, n_heads=heads)

    def test_independent_models(self):
        small = Model(self.config)
        large = Model(replace(self.config, n_layers=3, d_model=48, n_heads=6, vocab_size=256))
        x = torch.randint(128, (2, 16))
        self.assertEqual(small(x).shape, (2, 16, 128))
        self.assertEqual(large(x).shape, (2, 16, 256))
        self.assertEqual(len(small.mlist), 2)
        self.assertIs(small.mlist[0].att.config, self.config)
        self.assertIs(small.embedding.weight, small.lm_head.weight)

    def test_checkpoint_round_trip(self):
        model = Model(self.config)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            torch.save({"config": asdict(self.config), "model_state_dict": model.state_dict()}, path)
            restored = load_model(path, "cpu")
        self.assertEqual(restored.config, self.config)
        x = torch.randint(128, (2, 8))
        torch.testing.assert_close(restored(x), model(x), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
