# Running on Kaggle (T4) — Phase 1b smoke test

## One-time: get data and code onto Kaggle
1. Raw data as a private Kaggle Dataset: zip `data\raw` (Spider + BIRD dev, about 2 GB unzipped), then kaggle.com/datasets > New Dataset > upload > Private. Name it `sql-agent-raw`.
2. Code: either make the GitHub repo public, or upload the repo (without `data/`, `.venv/`, `runs/`) as a second private dataset `sql-agent-code`.
3. Notebook settings: Accelerator = GPU T4 x2 (use one), Internet = On, Persistence = Files only.

## Notebook cells
```python
# 1. code + data (adjust paths to your dataset slugs)
!cp -r /kaggle/input/sql-agent-code /kaggle/working/sql-agent   # or: !git clone https://github.com/9raveen/<repo>
%cd /kaggle/working/sql-agent
!pip install -q -e . 2>&1 | tail -1
!pip list 2>/dev/null | grep -i -E "^(torch|transformers|peft|accelerate) "
```
```python
# 2. rebuild processed data (frozen splits come with the repo: configs/splits.json)
!python scripts/prepare_data.py --spider-root /kaggle/input/sql-agent-raw/spider/spider_data \
    --bird-dev-root /kaggle/input/sql-agent-raw/bird/dev/dev_20240627 --out data/processed --workers 4
```
Adjust the two `--root` paths to the real folder layout (`!find /kaggle/input/sql-agent-raw -maxdepth 4 -name "*.json" | head`).
It must report the same counts as on your laptop: train 6284, val 678, test_a 1532, test_b 1034.
(Same flags you used locally, including `--bird-train-root` if you passed one.)

```python
# 3. smoke test: 100 val questions, agent mode
!python scripts/run_eval.py --run-name smoke-qwen3b --split val --limit 100 --backend hf \
    --model Qwen/Qwen2.5-Coder-3B-Instruct --batch-size 8
```
Then the real baselines, one run name each, same `--limit 300 --seed 13` on `--split val`:
(a) `--mode single_shot`, (b) agent zero-shot, (c) `--few-shot 3`.

## Teacher API baseline (d) — run locally, no GPU
```powershell
$env:GROQ_API_KEY = "..."      # or GEMINI_API_KEY
python scripts/run_eval.py --run-name teacher-groq --split val --limit 200 --backend api --provider groq --model <model-id> --workers 2 --min-interval 2
```
Free-tier limits and model ids change; check the provider's current limits page and pick a model that supports tool calling. If you hit 429s, raise `--min-interval`. Never paste keys into notebooks you share.
