"""Data helpers: tokenization wrapper and packed-bin batch sampling."""

import numpy as np
import torch

from hybridlm.data import encode_texts, sample_batch


class FakeTokenizer:
    vocab_size = 1000
    eos_token_id = 0

    def __call__(self, texts, add_special_tokens=False):
        return {
            "input_ids": [
                [ord(c) % 1000 for c in t] for t in texts
            ]
        }


def test_encode_texts_appends_eos():
    tok = FakeTokenizer()
    out = encode_texts(tok, ["ab", "c"], eos_id=0, max_chars=100)
    assert out.dtype == np.uint16
    # "ab" -> [97, 98, EOS], "c" -> [99, EOS]
    assert out.tolist() == [97, 98, 0, 99, 0], out.tolist()
    print("OK encode_texts appends EOS and truncates to uint16")


def test_sample_batch_shifts_by_one():
    data = np.arange(1000, dtype=np.uint16)
    rng = np.random.default_rng(0)
    x, y = sample_batch(data, batch_size=3, seq_len=8, rng=rng, device="cpu")
    assert x.shape == (3, 8) and y.shape == (3, 8)
    assert x.dtype == torch.int64
    assert torch.equal(y[:, :-1], x[:, 1:])
    print("OK sample_batch windows and shift")
