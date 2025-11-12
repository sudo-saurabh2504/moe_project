.PHONY: help install download-data prepare-data train evaluate demo docker-build docker-run clean

help:
	@echo "Available commands:"
	@echo "  make install        - Install dependencies"
	@echo "  make download-data  - Download datasets"
	@echo "  make prepare-data   - Generate synthetic damage dataset"
	@echo "  make train          - Train all models (classifier + experts)"
	@echo "  make evaluate       - Evaluate MoE system"
	@echo "  make demo           - Launch Gradio demo"
	@echo "  make docker-build   - Build Docker image"
	@echo "  make docker-run     - Run Docker container"
	@echo "  make clean          - Clean temporary files"

install:
	pip install -r requirements.txt

download-data:
	python scripts/download_datasets.py --dataset all

prepare-data:
	@echo "Note: Modify input directory in config.yaml before running"
	python scripts/prepare_data.py --input_dir data/nyu_depth --num_samples 3000

train-classifier:
	python scripts/train_classifier.py --config config.yaml

train-experts:
	python scripts/train_expert.py --damage_type blur --config config.yaml
	python scripts/train_expert.py --damage_type noise --config config.yaml
	python scripts/train_expert.py --damage_type scratch --config config.yaml

train: train-classifier train-experts

evaluate:
	python scripts/evaluate_moe.py --config config.yaml

demo:
	python app.py

inference:
	@echo "Usage: make inference INPUT=path/to/image OUTPUT=outputs"
	python scripts/inference.py --input $(INPUT) --output $(OUTPUT)

docker-build:
	docker-compose build

docker-run:
	docker-compose up

docker-stop:
	docker-compose down

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type f -name ".DS_Store" -delete
	rm -rf .pytest_cache
	rm -rf *.egg-info

test:
	@echo "Running model tests..."
	python -m pytest tests/ -v

format:
	black models/ data/ utils/ scripts/ app.py
	isort models/ data/ utils/ scripts/ app.py

lint:
	flake8 models/ data/ utils/ scripts/ app.py
	mypy models/ data/ utils/ scripts/ app.py

