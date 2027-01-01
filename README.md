# sql-agent

Fine-tuned tool-calling SQL agent, built end to end on free compute (Kaggle / Colab T4).
Plan: see the project plan doc. This repo is currently at **Phase 0: setup**.

## Layout

```
sqlagent/sandbox.py   read-only SQLite sandbox (authorizer, timeout, row/cell/value caps)
sqlagent/tools.py     the 5 agent tools, JSON schemas, step budget (ToolEnv)
sqlagent/data.py      Spider/BIRD loaders, gold-SQL verification, database-level splits, leakage check
scripts/prepare_data.py   build or re-verify the frozen splits
configs/splits.json   frozen database -> split assignment (generated; commit it)
tests/                58 tests on synthetic Spider/BIRD-shaped databases
```

## Quickstart

```bash
pip install -e ".[dev]"
make test
```

Get the datasets yourself (official sites: Spider at yale-lily.github.io/spider, BIRD at bird-bench.github.io)
and unpack them like this. Directory names are searched recursively, so small layout differences are fine:

```
data/raw/spider/            train_spider.json  train_others.json  dev.json  database/<db_id>/<db_id>.sqlite
data/raw/bird/train/        train.json  train_databases/<db_id>/<db_id>.sqlite
data/raw/bird/dev/          dev.json    dev_databases/<db_id>/<db_id>.sqlite
```

```bash
make data    # loads, verifies every gold query, splits by database, writes data/processed/*.jsonl
make check   # re-verifies processed files against configs/splits.json; run before every training job
```

## Splits

| Split | Source | Use |
| --- | --- | --- |
| train / val | Spider train + BIRD train, split by database cluster (about 10% of databases to val, stratified by source) | training, early stopping |
| test_a | BIRD dev | headline metric |
| test_b | Spider dev | cross-benchmark generalisation |

- Databases that share a **name or a schema** with a test database are dropped from train/val.
- Databases that share a name or schema with each other always land in the same split.
- Exact question or gold-SQL matches with a test set are dropped from train/val.
- Gold queries that fail to execute are excluded and logged in `data/processed/dropped.jsonl`.
- `configs/splits.json` freezes the assignment; later runs reuse it (`--refreeze` to recompute).

## Phase 0 gate

- [x] sandbox and tool unit tests pass (writes blocked, timeouts, row cap, step budget)
- [x] leakage check passes on the synthetic benchmark trees
- [ ] on the real data: `make data` finishes and reports gold failures; `make check` passes
- [ ] `configs/splits.json` committed

## Phase 1: evaluation harness

Harness self-test (no GPU, must score 100% on every split):

```powershell
python scripts/run_eval.py --run-name oracle-val    --split val    --backend oracle --oracle-style full
python scripts/run_eval.py --run-name oracle-test-a --split test_a --backend oracle --oracle-style full
python scripts/run_eval.py --run-name oracle-test-b --split test_b --backend oracle --oracle-style full
```

Real model (GPU machine, e.g. Kaggle T4):

```powershell
# agent, zero-shot, 100 sampled val questions
python scripts/run_eval.py --run-name qwen3b-agent-zs --split val --backend hf --model Qwen/Qwen2.5-Coder-3B-Instruct --limit 100
# single-shot baseline / few-shot agent
python scripts/run_eval.py --run-name qwen3b-single --split val --backend hf --model <id> --mode single_shot
python scripts/run_eval.py --run-name qwen3b-agent-3shot --split val --backend hf --model <id> --few-shot 3
```

Outputs land in `runs/<run-name>/`: `config.json`, `episodes.jsonl` (full transcripts), `metrics.json`.
Re-running the same command resumes; changed settings under an old run name are refused.
`--metrics-only` recomputes `metrics.json` from the episodes.

## Phase 1 gate
- Oracle: 100% EX on val, test_a, test_b.
- Two greedy runs of one baseline agree.
- 100-question smoke run completes on a T4.

## Phase 2a: programmatic SFT trajectories

```powershell
python scripts/build_sft.py          # -> data/sft/{train,val}.jsonl and results/sft_stats.json
```
Gold SQL is replayed through the real tools (same `ToolEnv`/`run_episodes` as inference), so transcripts match
what the model sees at serving time. Styles: `full`, `sample`, `lean`, `recover_column`, `recover_table`.
Rules: the schema is always viewed before SQL is written; injected errors are verified by execution and their
assistant turn is excluded from the loss (`train_turns`); every trajectory is replayed and must reach EX = 1.
`--max-per-db` caps dominant databases; the build aborts if any training example duplicates a test question or SQL.

## Phase 2a gate
- 100% of trajectories replay to EX = 1 (enforced; failures are counted under `skipped`).
- `results/sft_stats.json` reviewed: style mix, step histogram, approximate token lengths (p95 within the context budget).

## Phase 3a: loss mask check (real tokenizer)
```powershell
pip install transformers
python scripts/check_sft_tokens.py --model Qwen/Qwen2.5-Coder-3B-Instruct
```
Prints real token-length stats and one decoded example with trained spans marked `[[ ... ]]`. Gate: only assistant tool calls
(plus `<|im_end|>`) are trained, the injected-error turn is not, and no sequence exceeds the context limit.

## Phase 3b: LoRA SFT
```powershell
python scripts/train_sft.py --run-name sft-smoke --max-steps 30     # smoke test: loss falls, memory fits (GPU)
python scripts/train_sft.py --run-name sft-v1 --epochs 2            # full run, resumable (re-run the same command)
```
Output in `checkpoints/<run>/` (ignored by git): `adapter-final`, `adapter-latest`, `train_log.jsonl`, `train_summary.json`.
Plain PyTorch loop, loss only on the trained assistant turns, logits computed only at labeled positions.
Evaluate with `scripts/run_eval.py ... --backend hf --model <base> --adapter checkpoints/<run>/adapter-final`.
`--max-steps` changes the LR schedule, so smoke tests and full runs need different run names (enforced).

### Schema-free prompt (faster)
The Qwen chat template prints the tool schemas (~450 tokens) into every system prompt. A fine-tuned model does not need
them, so `--no-schema-in-prompt` (train_sft.py, check_sft_tokens.py, run_eval.py) omits that block: about 45% fewer tokens
in training and inference. Use the same flag for training and evaluation of an adapter.

## Durable training on Kaggle (Phase 3d)

Kaggle wipes `/kaggle/working` on a session restart. `--hf-repo user/name` makes training upload every checkpoint
(adapter, optimizer state, log) to a private Hugging Face repo and restore from it on start, so re-running the same
command resumes exactly where it stopped. Needs `HF_TOKEN` (write scope) in the environment.

    !python scripts/train_sft.py --run-name sft-v1 --epochs 2 --no-schema-in-prompt --hf-repo <hf-user>/sql-agent-sft-v1

## Plain-JSON tool calls (Phase 3e)

`sft-v1` trained fine (val loss 0.534) but generated garbage at inference. Diagnosis on the real model: it wrote the correct
call content but emitted `<|im_start|>`/`<|im_end|>` where the chat template wants the special tokens `<tool_call>` /
`</tool_call>`; P(`<tool_call>`) at the first answer position was about 0.001. Those output embeddings are barely trained
in Qwen2.5-Coder, and LoRA on the attention/MLP projections cannot teach the model to produce them. That also explains why val
loss stalled at 0.53 from step 100. Qwen2.5's default `repetition_penalty=1.05` (applied even to greedy decoding) then pushed
the model off `<|im_start|>` onto junk tokens.

Fix: `--plain-calls` (train, eval, check_sft_tokens) writes each call as plain JSON text in the assistant message
(`{"name": "list_tables", "arguments": {}}`), which uses ordinary, well-trained tokens; `parse_tool_call` already accepts it.
`run_eval.py --repetition-penalty 1.0` disables the default penalty. Note: the baselines in `results/` ran with the model default
(1.05); re-run them with `--repetition-penalty 1.0` for an equal-footing comparison.
