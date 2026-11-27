# Fine-tune Studio

[![tests](https://github.com/DIYA73/Fine-tune-Studio/actions/workflows/tests.yml/badge.svg)](https://github.com/DIYA73/Fine-tune-Studio/actions/workflows/tests.yml)

Upload company data, clean it, train a model, evaluate it and serve it behind an API,
with a job queue and cost tracking.

Version 0.2 trains a small character-level language model with PyTorch on the CPU. It is a
complete, working pipeline. The planned upgrade is a LoRA fine-tune of a real open model on a
GPU: only studio/trainer.py changes, the API, the queue and the cost tracking stay the same.

## Run it

    uv run uvicorn studio.api:app --reload     then open http://127.0.0.1:8000/docs
    uv run python demo.py                      upload, train and ask questions in one go
    uv run pytest -v                           the test suite

## The pipeline

    POST /datasets                 upload a JSON Lines file of {"prompt": ..., "response": ...} rows.
                                   Invalid rows and duplicates are dropped and you get a report back.
    GET  /datasets/{id}/preview    the first rows of the cleaned dataset
    POST /jobs                     queue a training job (name, dataset_id, lr, epochs)
    GET  /jobs/{id}                status (queued, running, done, failed), the loss after every epoch,
                                   validation loss and perplexity, measured seconds, estimated and actual cost
    POST /jobs/{id}/generate       ask the trained model a question (prompt, temperature, seed)

## How it fits together

    studio/dataset_tools.py   parse, validate, clean and write JSON Lines
    studio/trainer.py         the model, training, evaluation, saving and text generation
    studio/jobs.py            the queue: one worker thread trains one job at a time
    studio/costs.py           cost tracking: the estimate is fitted from the jobs that already finished
    studio/api.py             the HTTP endpoints; studio/schemas.py is their contract

## Known limits

- Jobs are kept in memory: restart the server and the job list is empty (trained models stay on disk).
- The built-in trainer accepts up to 200,000 characters of data and ignores the LoRA rank.
- The queue is one worker thread, not a GPU cluster.
- The cost uses a pretend GPU price; real prices come with the GPU backend.

## Next

LoRA fine-tuning of a Hugging Face model, a database for the jobs, evaluation sets.
