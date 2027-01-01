#!/usr/bin/env python
"""LoRA SFT on data/sft (Phase 3). Smoke test first, then the full run:

  python scripts/train_sft.py --run-name sft-smoke --max-steps 30
  python scripts/train_sft.py --run-name sft-v1 --epochs 2
Re-running the same command resumes from the last checkpoint (adapter-latest + state.pt).
Output: checkpoints/<run-name>/{adapter-final, adapter-latest, train_log.jsonl, train_summary.json, config.json}
"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlagent.sft_data import tokenize_file  # noqa: E402
from sqlagent.tools import TOOL_SCHEMAS  # noqa: E402
from sqlagent.train import make_lora_model, train  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    ap.add_argument("--data", default="data/sft")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--token-budget", type=int, default=4096, help="max padded tokens per micro-batch (lower it on CUDA OOM)")
    ap.add_argument("--seqs-per-step", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (smoke test)")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--train-limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--no-grad-checkpointing", action="store_true")
    ap.add_argument("--no-schema-in-prompt", action="store_true", help="omit the tool-schema block from the prompt (about 45%% fewer tokens)")
    ap.add_argument("--plain-calls", action="store_true", help="write assistant tool calls as plain JSON text instead of <tool_call> tokens (needed: those tokens are not learnable with LoRA here)")
    ap.add_argument("--hf-repo", default="", help="private Hugging Face repo (user/name) that receives every checkpoint and is restored on restart; needs HF_TOKEN")
    ap.add_argument("--template-kwargs", default="{}")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    run_dir = Path(args.out) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    on_save = None
    if args.hf_repo:
        from sqlagent.hub import make_uploader, restore

        restore(args.hf_repo, run_dir)
        on_save = make_uploader(args.hf_repo)
    cfg_path = run_dir / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        keys = ("model", "lr", "lora_r", "lora_alpha", "epochs", "seed", "token_budget", "seqs_per_step", "max_len", "train_limit", "max_steps", "no_schema_in_prompt", "plain_calls")
        changed = {k: (old.get(k), getattr(args, k)) for k in keys if k in old and old[k] != getattr(args, k)}
        if changed:
            print(f"run '{args.run_name}' exists with different settings {changed}; use a new --run-name", file=sys.stderr)
            return 2
    cfg_path.write_text(json.dumps(vars(args), indent=2))

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    tok = AutoTokenizer.from_pretrained(args.model)
    kw = json.loads(args.template_kwargs)
    tools = None if args.no_schema_in_prompt else TOOL_SCHEMAS
    train_items, tstats = tokenize_file(tok, f"{args.data}/train.jsonl", tools, max_len=args.max_len, limit=args.train_limit, template_kwargs=kw, plain_calls=args.plain_calls)
    val_items, vstats = tokenize_file(tok, f"{args.data}/val.jsonl", tools, max_len=args.max_len, template_kwargs=kw, plain_calls=args.plain_calls)
    print("train data", json.dumps(tstats), "\nval data", json.dumps(vstats), f"\ndevice {device}, amp {amp}")

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16 if amp else torch.float32, attn_implementation="sdpa")
    model.config.use_cache = False
    if not args.no_grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.to(device)
    model = make_lora_model(model, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)
    model.print_trainable_parameters()
    summary = train(
        model, train_items, val_items, out_dir=run_dir, pad_id=tok.pad_token_id if tok.pad_token_id is not None else 0, device=device,
        epochs=args.epochs, lr=args.lr, token_budget=args.token_budget, seqs_per_step=args.seqs_per_step, seed=args.seed, amp=amp,
        max_steps=args.max_steps, eval_every=args.eval_every, save_every=args.save_every, on_save=on_save,
    )  # fmt: skip
    print("done", json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
