"""The Fine-tune Studio HTTP API.

Run it:  uv run uvicorn studio.api:app --reload
Then open http://127.0.0.1:8000/docs for an interactive page where you can try every endpoint.
"""
import io
from dataclasses import asdict

from fastapi import FastAPI, File, HTTPException, Path, UploadFile

from studio import preview, storage
from studio.costs import estimate_cost
from studio.dataset_tools import DatasetError, clean_dataset, parse_jsonl, write_jsonl
from studio.schemas import (
    ID_PATTERN,
    DatasetOut,
    DatasetReportOut,
    JobOut,
    JobStatus,
    TrainingJobRequest,
)

MAX_UPLOAD_BYTES = 5 * 1024 * 1024

app = FastAPI(title="Fine-tune Studio", version="0.1.0")
app.include_router(preview.router)

JOBS: dict[str, JobOut] = {}        # kept in memory for now; a database comes in a later phase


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
    if not storage.dataset_file(request.dataset_id).exists():
        raise HTTPException(status_code=404, detail="dataset not found")
    job = JobOut(
        id=storage.new_id(),
        name=request.name,
        dataset_id=request.dataset_id,
        status=JobStatus.QUEUED,
        lr=request.lr,
        epochs=request.epochs,
        rank=request.rank,
        estimated_cost_usd=estimate_cost(request.epochs),
    )
    JOBS[job.id] = job
    return job


@app.get("/jobs", response_model=list[JobOut])
def list_jobs():
    return list(JOBS.values())


@app.get("/jobs/{job_id}", response_model=JobOut)
def get_job(job_id: str = Path(pattern=ID_PATTERN)):
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return job
