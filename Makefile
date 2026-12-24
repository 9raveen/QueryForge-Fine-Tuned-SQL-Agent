.PHONY: test data check

test:
	python -m pytest

data:
	python scripts/prepare_data.py \
	  --spider-root data/raw/spider \
	  --bird-train-root data/raw/bird/train --bird-dev-root data/raw/bird/dev \
	  --out data/processed --splits-file configs/splits.json

check:
	python scripts/prepare_data.py --check-only --out data/processed --splits-file configs/splits.json
