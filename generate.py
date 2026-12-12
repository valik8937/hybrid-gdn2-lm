"""Generate text continuations from a checkpoint produced by train.py."""

import argparse

import torch

from hybridlm import GPT, GPTConfig
from hybridlm.checkpoint import load_checkpoint

DEFAULT_PROMPTS = [
    "Photosynthesis is the process by which plants",
    "The water cycle consists of evaporation, condensation, and",
    "In ancient Rome, the empire was governed by",
    "To make bread, first mix the flour with",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/last.pt")
    ap.add_argument("--prompt", default=None, help="single custom prompt")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--tokenizer", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    ckpt = load_checkpoint(args.checkpoint, map_location=device)
    cfg = GPTConfig(**ckpt["config"])
    model = GPT(cfg).to(device, dtype=dtype)
    model.load_state_dict(ckpt["model"])
    model.eval()

    prompts = [args.prompt] if args.prompt else DEFAULT_PROMPTS
    with torch.no_grad():
        for prompt in prompts:
            ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
            out = ids.clone()
            for _ in range(args.max_new_tokens):
                if out.shape[1] >= cfg.max_seq_len:
                    break
                logits, _ = model(out)
                next_logits = logits[0, -1].float()
                if args.temperature <= 0:
                    nxt = torch.argmax(next_logits)
                else:
                    next_logits = next_logits / args.temperature
                    if args.top_k > 0:
                        topv, _ = torch.topk(next_logits, args.top_k)
                        next_logits[next_logits < topv[-1]] = float("-inf")
                    probs = torch.softmax(next_logits, dim=-1)
                    nxt = torch.multinomial(probs, 1).squeeze(0)
                out = torch.cat([out, nxt.view(1, 1)], dim=1)
            print("=" * 72)
            print("PROMPT:", prompt)
            print(tokenizer.decode(out[0].tolist(), skip_special_tokens=True))


if __name__ == "__main__":
    main()
