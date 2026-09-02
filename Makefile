.PHONY: help install install-dev bootstrap seed train eval report test lint type check ci clean docker-up docker-down docker-logs demo-api demo-dashboard pre-commit

help:
	@echo "Abuse-Ring Sentinel — Makefile"
	@echo ""
	@echo "  make install        Install runtime dependencies"
	@echo "  make install-dev    Install dev + runtime dependencies"
	@echo "  make bootstrap      Full first-time setup: install + seed + train + eval + report"
	@echo "  make seed           Generate synthetic data (pipelines.generate_data)"
	@echo "  make graph          Build graph + community detection (pipelines.build_graph)"
	@echo "  make train          Train the model (pipelines.train_model)"
	@echo "  make eval           Run held-out evaluation (pipelines.run_evaluation)"
	@echo "  make ablation       Run ablation study across 5 variants"
	@echo "  make report         Generate docs/metrics_report.md and docs/ablation.md"
	@echo "  make test           Run the test suite"
	@echo "  make test-fast      Run the test suite excluding slow tests"
	@echo "  make lint           Run ruff"
	@echo "  make type           Run mypy --strict"
	@echo "  make check          Run lint + type check"
	@echo "  make ci             Run full CI locally: lint + type + test"
	@echo "  make clean          Remove generated artifacts"
	@echo "  make docker-up      Start api + dashboard + db via docker-compose"
	@echo "  make docker-down    Stop docker-compose stack"
	@echo "  make docker-logs    Tail docker-compose logs"
	@echo "  make demo-api       Run API locally on port 8000"
	@echo "  make demo-dashboard Run Streamlit dashboard locally on port 8501"
	@echo "  make pre-commit     Install pre-commit hooks"

install:
	python -m pip install -r requirements.txt

install-dev:
	python -m pip install -r requirements.txt -r requirements-dev.txt
	pre-commit install

bootstrap: install-dev seed graph train eval report
	@echo ""
	@echo "Bootstrap complete."
	@echo "  Metrics report:  docs/metrics_report.md"
	@echo "  Ablation report: docs/ablation.md"
	@echo "  Start API:       make demo-api"
	@echo "  Start dashboard: make demo-dashboard"

seed:
	python -m pipelines.generate_data --n-transactions 15000 --n-rings 7 --output-dir data/raw/

graph:
	python -m pipelines.build_graph --input data/raw/transactions.csv --output-dir data/processed/

train:
	python -m pipelines.train_model --input data/raw/transactions.csv --graph-dir data/processed/ --output-dir data/models/

eval:
	python -m pipelines.run_evaluation --model data/models/lgbm_risk_scorer.pkl --test-dir data/test_set/ --output docs/metrics_report.md

ablation:
	python -m pipelines.run_evaluation --ablation --output docs/ablation.md

report: eval ablation

test:
	pytest -q

test-fast:
	pytest -q -m "not slow"

lint:
	ruff check src tests pipelines dashboard

type:
	mypy src

check: lint type

ci: check test

clean:
	rm -rf data/raw/*.csv data/processed/*.parquet data/test_set/*.csv data/models/*.pkl data/models/*.json
	rm -rf docs/metrics_report.md docs/ablation.md docs/bias_audit.md
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov
	rm -f abuse_ring_sentinel.db

docker-up:
	docker compose up -d
	@echo "Waiting for services to be healthy..."
	@sleep 10
	@docker compose ps

docker-down:
	docker compose down

docker-logs:
	docker compose logs -f

demo-api:
	uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

demo-dashboard:
	streamlit run dashboard/app.py --server.port 8501 --server.address 0.0.0.0

demo-e2e:
	python -m demo.run_razorpay_e2e --offline

pre-commit:
	pre-commit install