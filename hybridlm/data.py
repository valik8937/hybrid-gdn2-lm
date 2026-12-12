"""Data helpers: tokenization of streamed docs and packed-bin sampling.

prepare_data.py (root CLI) uses the streaming/tokenization helpers here;
training.py uses sample_batch() on the resulting .bin memmaps.
"""

import numpy as np
import torch


def encode_texts(tokenizer, texts, eos_id, max_chars):
    """Tokenize a list of texts, truncate over-long docs, append EOS."""
    batch = tokenizer(
        [t[:max_chars] for t in texts], add_special_tokens=False
    )["input_ids"]
    pieces = []
    for ids in batch:
        ids.append(eos_id)
        pieces.append(np.asarray(ids, dtype=np.uint16))
    if not pieces:
        return np.empty(0, dtype=np.uint16)
    return np.concatenate(pieces)


def stream_source(config):
    from datasets import load_dataset

    ds = load_dataset(
        "HuggingFaceTB/smollm-corpus", name=config, split="train", streaming=True
    )
    return iter(ds)


def take_texts(iterator, n_docs, min_chars, max_chars):
    texts = []
    while len(texts) < n_docs:
        try:
            item = next(iterator)
        except StopIteration:
            break
        text = item["text"]
        if text is None or len(text) < min_chars:
            continue
        texts.append(text[:max_chars])
    return texts


def local_paragraphs(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    if len(paras) < 10:  # fall back to lines
        paras = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return paras


def sample_batch(data, batch_size, seq_len, rng, device):
    """Random windows from a packed token array/memmap. Returns (x, y) int64."""
    ix = rng.integers(0, len(data) - seq_len - 1, size=batch_size)
    x = np.stack([np.asarray(data[i : i + seq_len], dtype=np.int64) for i in ix])
    y = np.stack(
        [np.asarray(data[i + 1 : i + 1 + seq_len], dtype=np.int64) for i in ix]
    )
    return (
        torch.from_numpy(x).to(device, non_blocking=True),
        torch.from_numpy(y).to(device, non_blocking=True),
    )
