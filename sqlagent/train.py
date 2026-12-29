"""LoRA SFT loop (Phase 3b): plain PyTorch, loss on labeled tokens only, resumable. No Trainer API dependence.

Memory trick: only ~15% of tokens carry loss, so the final hidden states are gathered at labeled positions *before*
the (vocab-wide) lm_head; the full [batch, seq, vocab] logits tensor is never built.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


# ---- batching (pure python) --------------------------------------------------------------


def make_microbatches(items: list[dict], *, token_budget: int, seed: int, epoch: int, bucket: int = 128) -> list[list[int]]:
    """Indices grouped so that (longest sequence x batch size) <= token_budget; similar lengths share a batch."""
    rng = random.Random(f"{seed}:{epoch}")
    idx = list(range(len(items)))
    rng.shuffle(idx)
    batches: list[list[int]] = []
    for s in range(0, len(idx), bucket):
        cur, cur_max = [], 0
        for i in sorted(idx[s : s + bucket], key=lambda i: len(items[i]["input_ids"])):
            n = len(items[i]["input_ids"])
            if cur and max(cur_max, n) * (len(cur) + 1) > token_budget:
                batches.append(cur)
                cur, cur_max = [], 0
            cur.append(i)
            cur_max = max(cur_max, n)
        if cur:
            batches.append(cur)
    rng.shuffle(batches)
    return batches


def plan_steps(items: list[dict], *, epochs: int, token_budget: int, seqs_per_step: int, seed: int) -> list[list[list[int]]]:
    """Every optimizer step = a list of micro-batches (lists of item indices); deterministic, so resume is exact."""
    steps = []
    for epoch in range(epochs):
        cur, n = [], 0
        for mb in make_microbatches(items, token_budget=token_budget, seed=seed, epoch=epoch):
            cur.append(mb)
            n += len(mb)
            if n >= seqs_per_step:
                steps.append(cur)
                cur, n = [], 0
        if cur:
            steps.append(cur)
    return steps


def lr_at(step: int, total: int, *, lr: float, warmup_frac: float = 0.03, min_ratio: float = 0.1) -> float:
    warmup = max(1, int(total * warmup_frac))
    if step < warmup:
        return lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


# ---- torch parts ------------------------------------------------------------------------


def collate(items: list[dict], idx: list[int], pad_id: int, device):
    import torch

    seqs = [items[i] for i in idx]
    n = max(len(s["input_ids"]) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    labels = torch.full((len(seqs), n), -100, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for r, s in enumerate(seqs):
        k = len(s["input_ids"])
        ids[r, :k], labels[r, :k], mask[r, :k] = torch.tensor(s["input_ids"]), torch.tensor(s["labels"]), 1
    return ids.to(device), mask.to(device), labels.to(device)


def n_label_tokens(items: list[dict], idx: list[int]) -> int:
    return sum(sum(1 for x in items[i]["labels"][1:] if x != -100) for i in idx)


def batch_loss_sum(model, ids, mask, labels):
    """(sum of token cross-entropies, number of labeled tokens), computing logits only where labels exist."""
    import torch.nn.functional as F

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = base.model(input_ids=ids, attention_mask=mask).last_hidden_state[:, :-1]
    target = labels[:, 1:]
    keep = target != -100
    logits = base.lm_head(hidden[keep]).float()
    return F.cross_entropy(logits, target[keep], reduction="sum"), int(keep.sum())


def make_lora_model(model, *, r: int, alpha: int, dropout: float, targets=None):
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=targets or LORA_TARGETS, task_type="CAUSAL_LM")
    return get_peft_model(model, cfg)


def load_adapter_weights(model, directory: Path) -> None:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    set_peft_model_state_dict(model, load_file(str(Path(directory) / "adapter_model.safetensors")))


def evaluate(model, items, *, token_budget, pad_id, device, amp, limit: int = 0) -> float:
    import torch

    subset = items[:limit] if limit else items
    total, count = 0.0, 0
    model.eval()
    with torch.no_grad():
        for idx in make_microbatches(subset, token_budget=token_budget, seed=0, epoch=0):
            ids, mask, labels = collate(subset, idx, pad_id, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                s, n = batch_loss_sum(model, ids, mask, labels)
            total, count = total + float(s.detach()), count + n
    model.train()
    return total / max(1, count)


def train(
    model, train_items, val_items, *, out_dir, pad_id, device, epochs=2, lr=2e-4, token_budget=4096, seqs_per_step=16,
    seed=13, amp=False, max_steps=0, eval_every=100, save_every=100, eval_limit=200, grad_clip=1.0, log=print, on_save=None,
):  # fmt: skip
    """Returns a summary dict. Resumes from out_dir/state.pt + out_dir/adapter-latest if present."""
    import torch

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    steps = plan_steps(train_items, epochs=epochs, token_budget=token_budget, seqs_per_step=seqs_per_step, seed=seed)
    total = min(len(steps), max_steps) if max_steps else len(steps)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    start = 0
    if (out / "state.pt").exists():
        load_adapter_weights(model, out / "adapter-latest")
        state = torch.load(out / "state.pt", map_location="cpu")
        opt.load_state_dict(state["opt"])
        scaler.load_state_dict(state["scaler"])
        start = state["step"]
        log_path = out / "train_log.jsonl"
        if log_path.exists():  # drop log lines of steps that will be re-run
            kept = [l for l in log_path.read_text().splitlines() if json.loads(l)["step"] <= start]
            log_path.write_text("".join(l + "\n" for l in kept))
        log(f"resumed at step {start}/{total}")

    def save(step: int, notify: bool = True) -> None:
        model.save_pretrained(out / "adapter-latest")
        torch.save({"step": step, "opt": opt.state_dict(), "scaler": scaler.state_dict()}, out / "state.pt")
        if on_save and notify:
            on_save(out, step)

    history, t0, padded_tokens = [], time.time(), 0
    model.train()
    for step in range(start, total):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, total, lr=lr)
        n_tok = max(1, sum(n_label_tokens(train_items, mb) for mb in steps[step]))
        loss_total = 0.0
        for mb in steps[step]:
            ids, mask, labels = collate(train_items, mb, pad_id, device)
            padded_tokens += ids.numel()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                loss_sum, _ = batch_loss_sum(model, ids, mask, labels)
            scaler.scale(loss_sum / n_tok).backward()
            loss_total += float(loss_sum.detach())
        scaler.unscale_(opt)
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, grad_clip))
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        rec = {"step": step + 1, "loss": round(loss_total / n_tok, 5), "lr": opt.param_groups[0]["lr"], "grad_norm": round(gnorm, 3),
               "tok_per_s": round(padded_tokens / max(1e-9, time.time() - t0))}  # fmt: skip
        if val_items and ((step + 1) % eval_every == 0 or step + 1 == total):
            rec["val_loss"] = round(evaluate(model, val_items, token_budget=token_budget, pad_id=pad_id, device=device, amp=amp, limit=eval_limit), 5)
        history.append(rec)
        with open(out / "train_log.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        if (step + 1) % 10 == 0 or "val_loss" in rec or step + 1 == total:
            log(json.dumps(rec))
        if (step + 1) % save_every == 0 and step + 1 < total:
            save(step + 1)
    model.save_pretrained(out / "adapter-final")
    save(total, notify=False)  # the hook fires once below, after adapter-final and the summary exist
    summary = {"steps": total, "resumed_from": start, "final_loss": history[-1]["loss"] if history else None,
               "final_val_loss": next((h["val_loss"] for h in reversed(history) if "val_loss" in h), None),
               "seconds": round(time.time() - t0), "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else None}  # fmt: skip
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2))
    if on_save:
        on_save(out, total)  # also uploads adapter-final and the summary
    return summary
