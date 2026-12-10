# Fine-tune Studio

[![tests](https://github.com/DIYA73/Fine-tune-Studio/actions/workflows/tests.yml/badge.svg)](https://github.com/DIYA73/Fine-tune-Studio/actions/workflows/tests.yml)

Upload company data, clean it, train a model, evaluate it and serve it behind an API, with a job
queue and cost tracking.

It answers questions in two ways, and they combine: fine-tune a model on your data (LoRA), or
hand a model the relevant parts of your documents when it is asked (retrieval, also called RAG).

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
    uv run python demo_rag.py                  four ways to answer, scored on the same questions: original, tuned, retrieval, both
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

### Four ways to answer, scored on the same 18 reworded questions

demo_rag.py trains the LoRA model and then answers 18 questions that are worded differently from the
training data (examples/acme_eval.jsonl), in four ways. An answer counts as right when its f1 against
the true answer is at least 0.8.

    original model            0 of 18
    tuned with LoRA          11 of 18
    original + retrieval      1 of 18
    tuned + retrieval         9 of 18

Retrieval itself worked: the chunk with the right answer was ranked first for 15 of 18 questions and
within the top 3 for 17 of 18.

- Fine-tuning taught the model the company's facts: 0 of 18 became 11 of 18, on questions it never
  trained on.
- Search was not the problem, the model was. Even with the right chunk in its prompt, the original
  135M-parameter model answered only 1 of 18 correctly: a model this small cannot reliably use text it
  is shown.
- Adding retrieval to the tuned model made it worse (11 down to 9). It was tuned on bare questions and
  never saw a prompt with context in it, so the extra text probably confused it. Tuning on prompts that
  include retrieved chunks, or using a larger model, is the next experiment.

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

## Retrieval (RAG)

Upload a document and ask questions that are answered from it, with no training:

    POST /knowledge                upload a text or markdown file (up to 1 MB). It is cut into chunks, an
                                   embedding model turns each chunk into a vector, and the index is saved
    POST /knowledge/{id}/ask       a question: the most similar chunks (cosine similarity) are put into the
                                   prompt and the model answers from them; the answer comes with its sources.
                                   Give a LoRA "job_id" to answer with the tuned model
    POST /knowledge/{id}/evaluate  score retrieval (is the right chunk found?) and the answers (is the model
                                   right?) separately, on a dataset of questions and their right answers

Embedding models: minilm (English, 90 MB) or multilingual-e5-small (many languages, 470 MB).

## Settings that matter

    lr              character model: about 0.01. LoRA: about 0.0002 to 0.0005 (the API refuses more than 0.01)
    epochs          one epoch is one pass over the dataset; LoRA on a small dataset needs 10 to 30
    rank            LoRA only: the size of the adapter (4, 8, 16 or 32); bigger learns more and costs more
    STUDIO_DEVICE   the CPU by default, a CUDA GPU when there is one; STUDIO_DEVICE=mps tries the Mac GPU

## How it fits together

    studio/dataset_tools.py   parse, validate, clean and write JSON Lines
    studio/trainer.py         the character model: training, evaluation, saving and generation
    studio/lora.py            the LoRA backend: tokens and labels, training, adapter saving, generation
    studio/retrieval.py       chunking, embedding, cosine-similarity search, saving the index
    studio/rag.py             the prompt with the retrieved chunks, and scoring retrieval and answers apart
    studio/knowledge.py       the /knowledge endpoints
    studio/evaluation.py      exact match, contains and f1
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

A GPU run with a larger model, a database for the jobs and the knowledge bases, several documents in one
knowledge base, a web dashboard.
