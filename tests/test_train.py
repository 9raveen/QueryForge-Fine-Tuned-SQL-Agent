import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

from sqlagent.sft_data import tokenize_record  # noqa: E402
from sqlagent.tools import TOOL_SCHEMAS  # noqa: E402
from sqlagent.train import (  # noqa: E402
    batch_loss_sum, collate, lr_at, make_lora_model, make_microbatches, n_label_tokens, plan_steps, train,
)
from sqlagent.trajectories import build_trajectories  # noqa: E402
from test_sft_data import FakeTok  # noqa: E402

DEVICE = torch.device("cpu")


@pytest.fixture
def data(processed):
    recs, _ = build_trajectories(processed["train"])
    tok = FakeTok()
    items = [tokenize_record(tok, r, TOOL_SCHEMAS, max_len=100000) for r in recs]
    return items, len(tok.vocab) + 8


def tiny_model(vocab, seed=0):
    torch.manual_seed(seed)
    cfg = transformers.Qwen2Config(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, max_position_embeddings=8192, tie_word_embeddings=True)  # fmt: skip
    return transformers.Qwen2ForCausalLM(cfg)


def test_gathered_loss_equals_the_hf_loss(data):
    items, vocab = data
    model = tiny_model(vocab).eval()
    ids, mask, labels = collate(items, [0, 1, 2], 0, DEVICE)
    with torch.no_grad():
        ours, n = batch_loss_sum(model, ids, mask, labels)
        hf = model(input_ids=ids, attention_mask=mask, labels=labels).loss
    assert n == n_label_tokens(items, [0, 1, 2]) > 0
    assert float(ours) / n == pytest.approx(float(hf), rel=1e-4)


def test_microbatches_respect_budget_and_cover_everything_once(data):
    items, _ = data
    budget = 4000
    batches = make_microbatches(items, token_budget=budget, seed=1, epoch=0)
    flat = [i for b in batches for i in b]
    assert sorted(flat) == list(range(len(items)))
    for b in batches:
        assert len(b) == 1 or max(len(items[i]["input_ids"]) for i in b) * len(b) <= budget
    assert batches == make_microbatches(items, token_budget=budget, seed=1, epoch=0)
    assert batches != make_microbatches(items, token_budget=budget, seed=1, epoch=1)


def test_plan_steps(data):
    items, _ = data
    steps = plan_steps(items, epochs=2, token_budget=4000, seqs_per_step=8, seed=3)
    seen = [i for s in steps for mb in s for i in mb]
    assert sorted(seen) == sorted(list(range(len(items))) * 2)
    assert all(sum(len(mb) for mb in s) >= 8 for s in steps[:-1])


def test_lr_schedule():
    assert lr_at(0, 100, lr=1.0) < 0.5 and lr_at(2, 100, lr=1.0) == pytest.approx(1.0)
    assert lr_at(99, 100, lr=1.0) == pytest.approx(0.1, abs=0.01)
    assert lr_at(50, 100, lr=1.0) < lr_at(10, 100, lr=1.0)


def run(items, vocab, out, **kw):
    base = tiny_model(vocab)
    before = {k: v.clone() for k, v in base.state_dict().items()}
    model = make_lora_model(base, r=4, alpha=8, dropout=0.0)
    for p in model.parameters():  # LoRA B starts at zero; make the adapters non-trivial so training has something to move
        if p.requires_grad and p.abs().sum() == 0:
            torch.nn.init.normal_(p, std=0.01)
    summary = train(model, items[:16], items[16:], out_dir=out, pad_id=0, device=DEVICE, token_budget=4000, seqs_per_step=4, **kw)
    return model, before, summary


def test_loop_can_fit_the_data_when_unfrozen(data, tmp_path):
    """Capacity check: with every weight trainable the loop memorises 16 sequences (a tiny frozen-embedding LoRA cannot)."""
    items, vocab = data
    model = tiny_model(vocab)
    train(model, items[:16], [], out_dir=tmp_path / "f", pad_id=0, device=DEVICE, token_budget=100000, seqs_per_step=4, epochs=30, lr=3e-3, save_every=10**6, log=lambda *_: None)
    log = [json.loads(l) for l in (tmp_path / "f" / "train_log.jsonl").read_text().splitlines()]
    assert log[-1]["loss"] < 0.75 * log[0]["loss"]


def test_lora_run_updates_only_adapters_and_writes_artifacts(data, tmp_path):
    items, vocab = data
    model, before, summary = run(items, vocab, tmp_path / "r", epochs=6, lr=5e-3, eval_every=5, save_every=5)
    log = [json.loads(l) for l in (tmp_path / "r" / "train_log.jsonl").read_text().splitlines()]
    assert log[-1]["loss"] < log[0]["loss"] and all(r["grad_norm"] > 0 for r in log)
    assert summary["final_val_loss"] is not None and (tmp_path / "r" / "adapter-final" / "adapter_model.safetensors").exists()
    assert (tmp_path / "r" / "state.pt").exists() and summary["steps"] == len(log)
    after = model.get_base_model().state_dict()
    for key, value in before.items():  # the frozen base weights are bit-identical after training
        name = next(c for c in (key, key.replace(".weight", ".base_layer.weight"), key.replace(".bias", ".base_layer.bias")) if c in after)
        assert torch.equal(after[name], value), key
    trained = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trained and all("lora_" in n for n in trained)


def test_resume_after_a_crash_matches_an_uninterrupted_run(data, tmp_path):
    items, vocab = data
    kw = dict(epochs=3, lr=5e-3, eval_every=3, save_every=2)
    full, _, s_full = run(items, vocab, tmp_path / "full", **kw)
    total = s_full["steps"]
    assert total > 4

    def die(message):  # the session dies right after step 3 is logged; the last checkpoint is from step 2
        if '"step": 3,' in message:
            raise RuntimeError("session died")

    with pytest.raises(RuntimeError, match="session died"):
        run(items, vocab, tmp_path / "part", log=die, **kw)
    resumed, _, s_res = run(items, vocab, tmp_path / "part", **kw)
    assert s_res["resumed_from"] == 2 and s_res["steps"] == total
    log = [json.loads(l) for l in (tmp_path / "part" / "train_log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in log] == list(range(1, total + 1))  # no duplicated steps after the resume
    for (n1, p1), (n2, p2) in zip(full.named_parameters(), resumed.named_parameters()):
        if p1.requires_grad:
            assert torch.allclose(p1, p2, atol=1e-5), n1


def test_on_save_hook_gets_every_checkpoint_and_the_final_save(data, tmp_path):
    items, vocab = data
    seen = []
    model = make_lora_model(tiny_model(vocab), r=4, alpha=8, dropout=0.0)
    train(model, items[:16], items[16:], out_dir=tmp_path / "h", pad_id=0, device=DEVICE, token_budget=4000, seqs_per_step=4,
          epochs=2, lr=1e-3, save_every=3, eval_every=1000, log=lambda *_: None,
          on_save=lambda out, step: seen.append((step, (out / "state.pt").exists(), (out / "adapter-latest").exists())))  # fmt: skip
    total = json.loads((tmp_path / "h" / "train_summary.json").read_text())["steps"]
    assert [s for s, *_ in seen][:-1] == list(range(3, total, 3)) and seen[-1][0] == total
    assert all(state and adapter for _, state, adapter in seen)
