"""The Fine-tune Studio HTTP API.

Run it:  uv run uvicorn studio.api:app --reload
Then open http://127.0.0.1:8000/docs for an interactive page where you can try every endpoint.
"""
import io
from dataclasses import asdict

from fastapi import FastAPI, File, HTTPException, Path, UploadFile

from studio import costs, evaluation, jobs, knowledge, lora, preview, storage, trainer
from studio.dataset_tools import DatasetError, clean_dataset, parse_jsonl, read_jsonl, write_jsonl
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

app = FastAPI(title="Fine-tune Studio", version="0.4.0")
app.include_router(preview.router)
app.include_router(knowledge.router)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/datasets", response_model=DatasetOut, status_code=201)
async def upload_dataset(file: UploadFile = File(...)):
    # async def: while the server waits for the upload, it can serve other requests
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="the file is larger than 5 MB")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="the file must be UTF-8 text")
    try:
        rows = parse_jsonl(io.StringIO(text))
    except DatasetError as err:
        raise HTTPException(status_code=422, detail=str(err))

    kept, report = clean_dataset(rows)
    if not kept:
        raise HTTPException(status_code=422, detail="the file has no valid rows")

    dataset_id = storage.new_id()
    write_jsonl(kept, storage.dataset_file(dataset_id))
    out = DatasetOut(
        id=dataset_id,
        filename=file.filename or "upload.jsonl",
        report=DatasetReportOut(**asdict(report), keep_ratio=report.keep_ratio),
    )
    storage.save_meta(dataset_id, out.model_dump())
    return out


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
    job_id = storage.new_id()
    if request.backend == "lora":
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

    if job.backend == "lora":
        adapter = storage.adapter_dir(job_id)
        if not adapter.exists():
            raise HTTPException(status_code=404, detail="the trained adapter is missing")
        model, tokenizer = lora.load(str(adapter), job.base_model)
        answer = lora.generate(
            model, tokenizer, request.prompt, request.max_new_chars, request.temperature, request.seed,
            use_adapter=request.adapter,
        )
        return GenerateOut(job_id=job_id, answer=answer)

    if not request.adapter:
        raise HTTPException(status_code=422, detail="adapter=false only applies to LoRA jobs: the character model has no base model to compare with")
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
    if job.backend != "lora":
        raise HTTPException(status_code=422, detail="an evaluation compares a tuned model with its base model: only LoRA jobs have one")

    eval_path = storage.dataset_file(request.dataset_id)
    if not eval_path.exists():
        raise HTTPException(status_code=404, detail="dataset not found")
    rows = read_jsonl(eval_path)
    if len(rows) > evaluation.MAX_ROWS:
        raise HTTPException(status_code=422, detail=f"the evaluation set has {len(rows)} rows; one evaluation takes up to {evaluation.MAX_ROWS}")
    adapter = storage.adapter_dir(job_id)
    if not adapter.exists():
        raise HTTPException(status_code=404, detail="the trained adapter is missing")
    model, tokenizer = lora.load(str(adapter), job.base_model)

    def answer(prompt: str, use_adapter: bool) -> str:
        return lora.generate(model, tokenizer, prompt, max_new_chars=evaluation.MAX_CHARS, use_adapter=use_adapter, greedy=True)

    result = evaluation.compare(rows, answer)

    training_file = storage.dataset_file(job.dataset_id)
    trained_on = {evaluation.normalize(row["prompt"]) for row in read_jsonl(training_file)} if training_file.exists() else set()
    leaked = sum(evaluation.normalize(row["prompt"]) in trained_on for row in rows)
    return EvaluationOut(job_id=job_id, dataset_id=request.dataset_id, rows=len(rows), prompts_also_in_training=leaked, **result)
