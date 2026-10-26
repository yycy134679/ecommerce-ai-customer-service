.PHONY: langfuse-up langfuse-down flywheel cost-report eval-flywheel calibrate-confidence test
langfuse-up:
	uv run python -m scripts.langfuse_setup
	docker compose --env-file .env.langfuse -p mewhelp-langfuse -f docker-compose.langfuse.yml up -d --wait
langfuse-down:
	docker compose --env-file .env.langfuse -p mewhelp-langfuse -f docker-compose.langfuse.yml stop
flywheel:
	uv run python -m scripts.ch09 flywheel
cost-report:
	uv run python -m scripts.ch09 cost-report
eval-flywheel:
	uv run python -m scripts.ch09 eval-flywheel
calibrate-confidence:
	uv run python -m scripts.ch09 calibrate-confidence
test:
	uv run pytest -q
