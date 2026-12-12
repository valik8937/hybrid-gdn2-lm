"""Tokenize a SmolLM-Corpus mixture into packed uint16 .bin files.

Streaming only: downloads just enough documents to reach --tokens.
Implementation helpers live in hybridlm/data.py.

Local smoke test without downloads:
  python prepare_data.py --local-text-file sample.txt --tokens 100000
"""

import argparse
import os
import time

from hybridlm.data import (
    encode_texts,
    local_paragraphs,
    stream_source,
    take_texts,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--tokens", type=int, default=700_000_000,
                    help="total target tokens across both sources")
    ap.add_argument("--cosmo-ratio", type=float, default=0.5,
                    help="fraction of tokens from cosmopedia-v2")
    ap.add_argument("--tokenizer", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--batch-docs", type=int, default=2000)
    ap.add_argument("--val-docs-per-source", type=int, default=1000)
    ap.add_argument("--min-chars", type=int, default=500)
    ap.add_argument("--max-chars", type=int, default=20000)
    ap.add_argument("--local-text-file", default=None,
                    help="offline smoke-test mode: tokenize this text file instead of HF")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    os.makedirs(args.out_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    print(f"tokenizer={args.tokenizer} vocab={tokenizer.vocab_size} eos={eos_id}")

    train_path = os.path.join(args.out_dir, "train.bin")
    val_path = os.path.join(args.out_dir, "val.bin")
    t0 = time.time()

    with open(train_path, "wb") as f_train, open(val_path, "wb") as f_val:
        if args.local_text_file:
            paras = local_paragraphs(args.local_text_file)
            n_val = max(1, len(paras) // 20)
            val_ids = encode_texts(tokenizer, paras[:n_val], eos_id, args.max_chars)
            f_val.write(val_ids.tobytes())
            total = 0
            for i in range(n_val, len(paras), 1000):
                ids = encode_texts(
                    tokenizer, paras[i : i + 1000], eos_id, args.max_chars
                )
                f_train.write(ids.tobytes())
                total += len(ids)
            print(f"local mode: wrote {total:,} train tokens, {len(val_ids):,} val tokens")
            return

        targets = {
            "cosmopedia-v2": int(args.tokens * args.cosmo_ratio),
            "fineweb-edu-dedup": int(args.tokens * (1.0 - args.cosmo_ratio)),
        }
        counts = {name: 0 for name in targets}

        for name, target in targets.items():
            it = stream_source(name)
            val_texts = take_texts(
                it, args.val_docs_per_source, args.min_chars, args.max_chars
            )
            if val_texts:
                f_val.write(
                    encode_texts(tokenizer, val_texts, eos_id, args.max_chars).tobytes()
                )

            src_t0 = time.time()
            while counts[name] < target:
                texts = take_texts(
                    it, args.batch_docs, args.min_chars, args.max_chars
                )
                if not texts:
                    print(f"[{name}] stream exhausted at {counts[name]:,} tokens")
                    break
                ids = encode_texts(tokenizer, texts, eos_id, args.max_chars)
                f_train.write(ids.tobytes())
                counts[name] += len(ids)
                if counts[name] % (args.batch_docs * 20) < len(ids):
                    elapsed = time.time() - src_t0
                    print(
                        f"[{name}] {counts[name] / 1e6:.0f}M / {target / 1e6:.0f}M tokens "
                        f"({counts[name] / 1e6 / max(elapsed, 1e-9):.2f}M tok/s)",
                        flush=True,
                    )

    total = sum(counts.values())
    print(f"done in {time.time() - t0:.0f}s: {total:,} train tokens -> {train_path}")


if __name__ == "__main__":
    main()
    # Files are already closed (done is printed after the with-blocks).
    # HF streaming leaves background download threads that can hang on
    # interpreter shutdown retrying fetches ('Bad file descriptor'); exit
    # directly instead of waiting for atexit/thread joins.
    os._exit(0)
