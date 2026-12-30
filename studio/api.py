"""The Fine-tune Studio HTTP API.

Run it:  uv run uvicorn studio.api:app --reload
Then open http://127.0.0.1:8000/docs for an interactive page where you can try every endpoint.
"""
import io
from dataclasses import asdict

from fastapi import FastAPI, File, HTTPException, Path, UploadFile

from studio import costs, dpo, evaluation, jobs, knowledge, lora, preview, storage, trainer
from studio.dataset_tools import DatasetError, clean_dataset, dataset_kind, parse_jsonl, read_jsonl, write_jsonl
from studio.jobs import JOBS
from studio.schemas import (
    ID_PATTERN,
    DatasetOut,
    DatasetReportOut,
    EvaluateRequest,
    EvaluationOut,
    GenerateOut,
    GenerateRequest,
    JobOut,
    JobStatus,
    TrainingJobRequest,
)

MAX_UPLOAD_BYTES = 5 * 1024 * 1024

app = FastAPI(title="Fine-tune Studio", version="0.5.0")
app.include_router(preview.router)
app.include_router(knowledge.router)


def start_job(job_id: str) -> JobOut:
    """The finished LoRA job a DPO job starts from."""
    start = JOBS.get(job_id)
    if start is None:
        raise HTTPException(status_code=404, detail="the job to start from was not found")
    if start.backend != "lora":
        raise HTTPException(status_code=422, detail="a DPO job starts from a LoRA job (or from the base model, without from_job)")
    if start.status != JobStatus.DONE:
        raise HTTPException(status_code=409, detail=f"the job to start from is {start.status.value}, not done")
    if not storage.adapter_dir(job_id).exists():
        raise HTTPException(status_code=404, detail="the adapter of the job to start from is missing")
    return start


def tuned_model(job: JobOut):
    """The trained model of a LoRA or DPO job and its tokenizer. A DPO job's adapter sits on the model it
    started from, so switching the adapter off answers with that model."""
    adapter = storage.adapter_dir(job.id)
    if not adapter.exists():
        raise HTTPException(status_code=404, detail="the trained adapter is missing")
    if job.backend == "dpo":
        start = storage.adapter_dir(job.from_job) if job.from_job else None
        if start is not None and not start.exists():
            raise HTTPException(status_code=404, detail="the adapter of the LoRA job this DPO job started from is missing")
        return dpo.load(str(adapter), job.base_model, str(start) if start is not None else None)
    return lora.load(str(adapter), job.base_model)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/datasets", response_model=DatasetOut, status_code=201)
async def upload_dataset(file: UploadFile = File(...)):
    # async def: while the server waits for the upload, it can serve other requests
    raw = await file.read(MAX_UPLOAD_BYTES + 1)      # one byte over the limit is enough to refuse the file
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="the file is larger than 5 MB")
    try:
        text = raw.decode("utf-8-sig")          # -sig: some Windows programs put an invisible mark (a BOM) in front
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="the file must be UTF-8 text")
    try:
        rows = parse_jsonl(io.StringIO(text))
    except DatasetError as err:
        raise HTTPException(status_code=422, detail=str(err))

    kind = dataset_kind(rows)            # question and answer rows, or preference rows (prompt, chosen, rejected)
    kept, report = clean_dataset(rows, kind)
    if not kept:
        raise HTTPException(status_code=422, detail="the file has no valid rows")

    dataset_id = storage.new_id()
    write_jsonl(kept, storage.dataset_file(dataset_id))
    out = DatasetOut(
        id=dataset_id,
        filename=file.filename or "upload.jsonl",
        report=DatasetReportOut(**asdict(report), keep_ratio=report.keep_ratio),
        kind=kind,
    )
    storage.save_meta(dataset_id, out.model_dump())
    return out


@app.get("/datasets", response_model=list[DatasetOut])
def list_datasets():
    return storage.list_dataset_meta()


@app.get("/datasets/{dataset_id}", response_model=DatasetOut)
def get_dataset(dataset_id: str = Path(pattern=ID_PATTERN)):
    meta = storage.load_meta(dataset_id)
    if meta is None:
        raise HTTPException(status_code=404, detail="dataset not found")
    return meta


@app.post("/jobs", response_model=JobOut, status_code=201)
def create_job(request: TrainingJobRequest):
    # FastAPI has already validated the body with the Pydantic model: bad input never gets here
    dataset_path = storage.dataset_file(request.dataset_id)
    if not dataset_path.exists():
        raise HTTPException(status_code=404, detail="dataset not found")

    rows = read_jsonl(dataset_path)
    kind = (storage.load_meta(request.dataset_id) or {}).get("kind", "sft")
    if (kind == "preference") != (request.backend == "dpo"):
        detail = ("a DPO job needs a preference dataset: rows with a prompt, a chosen and a rejected answer"
                  if request.backend == "dpo" else
                  "this is a preference dataset (prompt, chosen, rejected): it trains DPO jobs")
        raise HTTPException(status_code=422, detail=detail)
    job_id = storage.new_id()
    if request.backend == "dpo":
        if len(rows) > dpo.MAX_ROWS:
            raise HTTPException(status_code=422, detail=f"the dataset has {len(rows):,} pairs; the built-in DPO trainer accepts up to {dpo.MAX_ROWS:,}")
        if request.from_job is not None:
            start = start_job(request.from_job)
            base_model = start.base_model
        else:
            base_model = lora.BASE_MODELS[request.base_model]
        num_examples = len(rows)
        model_path = storage.adapter_dir(job_id)
    elif request.backend == "lora":
        num_examples = len(rows)
        if num_examples > lora.MAX_ROWS:
            raise HTTPException(
                status_code=422,
                detail=f"the dataset has {num_examples:,} rows; the built-in LoRA trainer accepts up to {lora.MAX_ROWS:,}",
            )
        base_model = lora.BASE_MODELS[request.base_model]
        model_path = storage.adapter_dir(job_id)
    else:
        num_examples = len(trainer.rows_to_text(rows))
        if num_examples > trainer.MAX_CHARS:
            raise HTTPException(
                status_code=422,
                detail=f"the dataset has {num_examples:,} characters; the built-in trainer accepts up to {trainer.MAX_CHARS:,}",
            )
        base_model = None
        model_path = storage.model_file(job_id)

    job = JobOut(
        id=job_id,
        name=request.name,
        dataset_id=request.dataset_id,
        status=JobStatus.QUEUED,
        lr=request.lr,
        epochs=request.epochs,
        rank=request.rank,
        backend=request.backend,
        base_model=base_model,
        num_examples=num_examples,
        from_job=request.from_job,
        beta=request.beta if request.backend == "dpo" else None,
        alpha=request.alpha if request.backend == "dpo" else None,
        estimated_cost_usd=costs.estimate_cost(
            num_examples * request.epochs,
            jobs.observations(request.backend),
            default=costs.default_rate(request.backend),
        ),
    )
    queued = job.model_copy(deep=True)       # the answer we send is the job as it was queued: the worker keeps changing the original
    jobs.submit(job, dataset_path, model_path)
    return queued


@app.get("/jobs", response_model=list[JobOut])
def list_jobs():
    return list(JOBS.values())


@app.get("/jobs/{job_id}", response_model=JobOut)
def get_job(job_id: str = Path(pattern=ID_PATTERN)):
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return job


@app.post("/jobs/{job_id}/generate", response_model=GenerateOut)
def generate_answer(request: GenerateRequest, job_id: str = Path(pattern=ID_PATTERN)):
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    if job.status != JobStatus.DONE:
        raise HTTPException(status_code=409, detail=f"the job is {job.status.value}, not done")

    if job.backend in ("lora", "dpo"):
        model, tokenizer = tuned_model(job)
        answer = lora.generate(
            model, tokenizer, request.prompt, request.max_new_chars, request.temperature, request.seed,
            use_adapter=request.adapter,
        )
        return GenerateOut(job_id=job_id, answer=answer)

    if not request.adapter:
        raise HTTPException(status_code=422, detail="adapter=false only applies to LoRA and DPO jobs: the character model has no base model to compare with")
    try:
        model, stoi = trainer.load_model(storage.model_file(job_id))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="the trained model file is missing")
    answer = trainer.generate(model, stoi, request.prompt, request.max_new_chars, request.temperature, request.seed)
    return GenerateOut(job_id=job_id, answer=answer)


@app.post("/jobs/{job_id}/evaluate", response_model=EvaluationOut)
def evaluate_job(request: EvaluateRequest, job_id: str = Path(pattern=ID_PATTERN)):
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    if job.status != JobStatus.DONE:
        raise HTTPException(status_code=409, detail=f"the job is {job.status.value}, not done")
    if job.backend not in ("lora", "dpo"):
        raise HTTPException(status_code=422, detail="an evaluation compares a tuned model with its base model: only LoRA and DPO jobs have one")

    eval_path = storage.dataset_file(request.dataset_id)
    if not eval_path.exists():
        raise HTTPException(status_code=404, detail="dataset not found")
    rows = read_jsonl(eval_path)
    if any("response" not in row for row in rows):
        raise HTTPException(status_code=422, detail="an evaluation needs rows with a prompt and a response: this is a preference dataset")
    if len(rows) > evaluation.MAX_ROWS:
        raise HTTPException(status_code=422, detail=f"the evaluation set has {len(rows)} rows; one evaluation takes up to {evaluation.MAX_ROWS}")
    model, tokenizer = tuned_model(job)

    def answer(prompt: str, use_adapter: bool) -> str:
        return lora.generate(model, tokenizer, prompt, max_new_chars=evaluation.MAX_CHARS, use_adapter=use_adapter, greedy=True)

    result = evaluation.compare(rows, answer)

    trained_on = set()                    # the job's own training prompts, and for DPO those of the LoRA job it started from
    for source in [job] + ([JOBS[job.from_job]] if job.from_job in JOBS else []):
        training_file = storage.dataset_file(source.dataset_id)
        if training_file.exists():
            trained_on |= {evaluation.normalize(row["prompt"]) for row in read_jsonl(training_file)}
    leaked = sum(evaluation.normalize(row["prompt"]) in trained_on for row in rows)
    return EvaluationOut(job_id=job_id, dataset_id=request.dataset_id, rows=len(rows), prompts_also_in_training=leaked, **result)
