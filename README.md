# Fine-tune Studio

[![tests](https://github.com/DIYA73/Fine-tune-Studio/actions/workflows/tests.yml/badge.svg)](https://github.com/DIYA73/Fine-tune-Studio/actions/workflows/tests.yml)

Upload company data, clean it, train a model, evaluate it and serve it behind an API, with a job
queue and cost tracking.

It has two training backends, chosen per job:

- char: a tiny character-level language model trained from scratch. It takes seconds, runs on the
  CPU and needs nothing downloaded, so it proves the whole pipeline.
- lora: LoRA fine-tuning of a real open model from Hugging Face (SmolLM2-135M-Instruct by default,
  Qwen2.5-0.5B-Instruct as a bigger choice). LoRA freezes the model and trains small extra matrices,
  about 1% of the parameters, so the result is a small adapter file. Ask the tuned model a question,
  or the untouched base model with "adapter": false, and compare the answers.

## Run it

    uv run uvicorn studio.api:app --reload     then open http://127.0.0.1:8000/docs
    uv run python demo.py                      the character model: upload, train, ask
    uv run python demo_lora.py                 LoRA on a company FAQ: tuned model against base model
    uv run pytest -v                           the test suite (no downloads: a tiny model is built locally)

## Results

LoRA fine-tuning of SmolLM2-135M-Instruct on the 36-row made-up company FAQ in examples/acme_faq.jsonl,
run on a laptop CPU with demo_lora.py:

- 4,884,480 of 139,399,488 parameters trained (3.5%), 20 epochs in 33 seconds
- training loss 2.51 down to 0.001; loss on rows it never trained on 0.29 (perplexity 1.34)
- the original model invented its answers ("The refund window for Acme Cloud is 10 days"); the tuned
  model answered 4 of 5 questions correctly, including a new wording of a question it had seen
- the one miss: "Can I get my money back?" got the student-discount answer, a confident wrong fact.
  That is what the evaluate endpoint is for: it scores both models on questions worded differently
  from the training data, and tells you when a question was also in the training data

## The pipeline

    POST /datasets                 upload a JSON Lines file of {"prompt": ..., "response": ...} rows.
                                   Invalid rows and duplicates are dropped and you get a report back.
    GET  /datasets/{id}/preview    the first rows of the cleaned dataset
    POST /jobs                     queue a training job: name, dataset_id, lr, epochs and, for LoRA,
                                   backend "lora", base_model and rank
    GET  /jobs/{id}                status (queued, running, done, failed), the loss after every epoch,
                                   validation loss and perplexity, measured seconds, estimated and actual cost
    POST /jobs/{id}/generate       ask the trained model a question (prompt, temperature, seed);
                                   for LoRA jobs "adapter": false asks the base model instead
    POST /jobs/{id}/evaluate       LoRA jobs: score the base model and the tuned model on an uploaded
                                   dataset of questions the model never trained on (exact match, contains, f1)

## Settings that matter

    lr              character model: about 0.01. LoRA: about 0.0002 to 0.0005 (the API refuses more than 0.01)
    epochs          one epoch is one pass over the dataset; LoRA on a small dataset needs 10 to 30
    rank            LoRA only: the size of the adapter (4, 8, 16 or 32); bigger learns more and costs more
    STUDIO_DEVICE   the CPU by default, a CUDA GPU when there is one; STUDIO_DEVICE=mps tries the Mac GPU

## How it fits together

    studio/dataset_tools.py   parse, validate, clean and write JSON Lines
    studio/trainer.py         the character model: training, evaluation, saving and generation
    studio/lora.py            the LoRA backend: tokens and labels, training, adapter saving, generation
    studio/jobs.py            the queue: one worker thread trains one job at a time
    studio/costs.py           cost tracking: each backend's estimate is fitted from its own finished jobs
    studio/api.py             the HTTP endpoints; studio/schemas.py is their contract

## Known limits

- Jobs are kept in memory: restart the server and the job list is empty (trained models stay on disk).
- Both trainers run on the CPU. The character model takes up to 200,000 characters of data and LoRA up
  to 1,000 rows of at most 256 tokens. Bigger datasets need a GPU backend.
- LoRA downloads its base model the first time it is used (about 270 MB for SmolLM2-135M-Instruct).
- LoRA uses a plain "Q: ... A: ..." format instead of the model's chat template, so it works with any
  causal language model.
- A model trained on a few dozen examples learns those facts, not general skills. New wordings of a
  question need more, and more varied, data.
- The queue is one worker thread, not a GPU cluster, and the cost uses a pretend GPU price.

## Next

A GPU run with a larger model, a database for the jobs, retrieval (answering from documents the model
was never trained on).
