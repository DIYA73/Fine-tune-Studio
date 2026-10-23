# Fine-tune Studio

Upload company data, clean it, fine-tune a small open model with LoRA, evaluate it and
deploy it behind an API, with a GPU job queue and cost tracking.

Run the API:  uv run uvicorn studio.api:app --reload   then open http://127.0.0.1:8000/docs
Run the tests:  uv run pytest -v
