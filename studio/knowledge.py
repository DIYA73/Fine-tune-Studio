"""The knowledge-base endpoints: upload documents, ask questions that are answered from them, and
measure how well that works."""
from typing import Literal

from fastapi import APIRouter, File, HTTPException, Path, UploadFile
from pydantic import BaseModel, Field

from studio import evaluation, lora, rag, retrieval, storage
from studio.dataset_tools import read_jsonl
from studio.jobs import JOBS
from studio.schemas import ID_PATTERN, BaseModelName, JobStatus, ScoreOut

MAX_BYTES = 1024 * 1024                              # one document, up to 1 MB of text
EmbeddingName = Literal["minilm", "multilingual-e5-small"]      # the models the server is willing to download (see studio/retrieval.py)

router = APIRouter()


class KnowledgeOut(BaseModel):
    id: str
    filename: str
    chunks: int
    embedding_model: EmbeddingName


class SourceOut(BaseModel):
    source: str             # the file the chunk came from
    text: str
    score: float            # cosine similarity with the question: 1 is the same direction


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=3, ge=1, le=10)                      # how many chunks to hand to the model
    base_model: BaseModelName = "smollm2-135m"                      # who writes the answer (ignored when job_id is given)
    job_id: str | None = Field(default=None, pattern=ID_PATTERN)    # a finished LoRA job: answer with its tuned model


class AskOut(BaseModel):
    answer: str
    answered_by: Literal["base", "tuned"]
    sources: list[SourceOut]


class RagEvaluateRequest(BaseModel):
    dataset_id: str = Field(pattern=ID_PATTERN)         # an uploaded dataset of questions and their right answers
    top_k: int = Field(default=3, ge=1, le=10)
    base_model: BaseModelName = "smollm2-135m"
    job_id: str | None = Field(default=None, pattern=ID_PATTERN)    # with a LoRA job, the tuned model is scored too


class RagExampleOut(BaseModel):
    prompt: str
    reference: str
    found: bool             # was the right answer inside the retrieved chunks?
    top_source: str         # the best chunk
    base: str
    base_f1: float
    tuned: str | None = None
    tuned_f1: float | None = None


class RagEvaluationOut(BaseModel):
    knowledge_id: str
    dataset_id: str
    rows: int
    top_k: int
    recall_at_1: float      # share of questions whose best chunk holds the right answer
    recall_at_k: float      # share of questions where one of the top_k chunks does
    base: ScoreOut          # answers written by the base model from the retrieved chunks
    tuned: ScoreOut | None = None
    examples: list[RagExampleOut]


def kb_dir(kb_id: str):
    return storage.data_dir() / f"{kb_id}.kb"


def load_knowledge(kb_id: str) -> retrieval.Index:
    folder = kb_dir(kb_id)
    if not (folder / "chunks.json").exists():
        raise HTTPException(status_code=404, detail="knowledge base not found")
    return retrieval.load_index(folder)


def generators_for(job_id: str | None, base_model: str) -> dict:
    """The functions that write answers: just the base model, or the base and the tuned model of a LoRA job."""
    if job_id is None:
        model, tokenizer = lora.load_plain(lora.BASE_MODELS[base_model])
        return {"base": lambda text: lora.generate_from_text(model, tokenizer, text, max_new_chars=evaluation.MAX_CHARS, greedy=True)}

    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    if job.status != JobStatus.DONE:
        raise HTTPException(status_code=409, detail=f"the job is {job.status.value}, not done")
    if job.backend != "lora":
        raise HTTPException(status_code=422, detail="only LoRA jobs have a tuned model to answer with")
    adapter = storage.adapter_dir(job_id)
    if not adapter.exists():
        raise HTTPException(status_code=404, detail="the trained adapter is missing")
    model, tokenizer = lora.load(str(adapter), job.base_model)

    def write(text: str, use_adapter: bool) -> str:
        return lora.generate_from_text(model, tokenizer, text, max_new_chars=evaluation.MAX_CHARS, use_adapter=use_adapter, greedy=True)

    return {"base": lambda text: write(text, False), "tuned": lambda text: write(text, True)}


@router.post("/knowledge", response_model=KnowledgeOut, status_code=201)
def create_knowledge(file: UploadFile = File(...), embedding_model: EmbeddingName = "minilm"):
    # a plain def: embedding the chunks takes a moment of CPU time, and FastAPI runs it in a worker thread
    raw = file.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="the document is larger than 1 MB")
    try:
        text = raw.decode("utf-8-sig")          # -sig: some Windows programs put an invisible mark (a BOM) in front
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="the document must be UTF-8 text")
    filename = file.filename or "document.txt"
    try:
        index = retrieval.build_index({filename: text}, embedding_model)
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err))
    kb_id = storage.new_id()
    retrieval.save_index(kb_dir(kb_id), index)
    return KnowledgeOut(id=kb_id, filename=filename, chunks=len(index.chunks), embedding_model=embedding_model)


@router.post("/knowledge/{kb_id}/ask", response_model=AskOut)
def ask(request: AskRequest, kb_id: str = Path(pattern=ID_PATTERN)):
    index = load_knowledge(kb_id)
    generators = generators_for(request.job_id, request.base_model)
    who = "tuned" if request.job_id else "base"
    text, sources = rag.answer(index, request.question, request.top_k, generators[who])
    return AskOut(answer=text, answered_by=who, sources=sources)


@router.post("/knowledge/{kb_id}/evaluate", response_model=RagEvaluationOut)
def evaluate_knowledge(request: RagEvaluateRequest, kb_id: str = Path(pattern=ID_PATTERN)):
    index = load_knowledge(kb_id)
    eval_path = storage.dataset_file(request.dataset_id)
    if not eval_path.exists():
        raise HTTPException(status_code=404, detail="dataset not found")
    rows = read_jsonl(eval_path)
    if any("response" not in row for row in rows):
        raise HTTPException(status_code=422, detail="an evaluation needs rows with a prompt and a response: this is a preference dataset")
    if len(rows) > evaluation.MAX_ROWS:
        raise HTTPException(status_code=422, detail=f"the evaluation set has {len(rows)} rows; one evaluation takes up to {evaluation.MAX_ROWS}")
    generators = generators_for(request.job_id, request.base_model)
    result = rag.evaluate(rows, index, request.top_k, generators)
    return RagEvaluationOut(
        knowledge_id=kb_id,
        dataset_id=request.dataset_id,
        rows=len(rows),
        top_k=request.top_k,
        recall_at_1=result["recall_at_1"],
        recall_at_k=result["recall_at_k"],
        base=result["scores"]["base"],
        tuned=result["scores"].get("tuned"),
        examples=result["examples"],
    )
