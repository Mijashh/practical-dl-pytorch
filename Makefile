# Local convenience targets for 05-nn-from-scratch

.PHONY: install test train clean reproduce

install:
	pip install -e .

test:
	python -m pytest -v

train:
	python -m src.nn_from_scratch.train --epochs 10 --plot

reproduce:
	python scripts/train_torch.py --epochs 50

clean:
	rm -rf __pycache__ src/nn_from_scratch/__pycache__ tests/__pycache__
	rm -rf .pytest_cache
	rm -f loss_curve.png
	find . -type f -name '*.pyc' -delete