"""Request and response models: the contract of the API (Lesson 5)."""
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

# Ids are 12 hex characters. Checking this pattern means a client can never smuggle a file
# path (like ../../etc/passwd) into a request.
ID_PATTERN = r"^[0-9a-f]{12}$"


class DatasetReportOut(BaseModel):
    total: int
    kept: int
    invalid: int
    duplicates: int
    keep_ratio: float


class DatasetOut(BaseModel):
    id: str
    filename: str
    report: DatasetReportOut


class JobStatus(Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class TrainingJobRequest(BaseModel):
    name: str = Field(min_length=1, max_length=50)
    dataset_id: str = Field(pattern=ID_PATTERN)     # an id the API handed out, not a file path
    lr: float = Field(gt=0, le=1)
    epochs: int = Field(default=3, ge=1, le=100)
    rank: Literal[4, 8, 16, 32] = 8                 # LoRA rank: used by the LoRA backend, ignored by the built-in trainer


class JobOut(BaseModel):
    id: str
    name: str
    dataset_id: str
    status: JobStatus
    lr: float
    epochs: int
    rank: int
    estimated_cost_usd: float
    num_examples: int = 0                            # training examples per epoch (characters of text)
    loss_history: list[float] = Field(default_factory=list)   # average training loss of each finished epoch
    val_loss: float | None = None                    # loss on rows the model never trained on (10+ rows only)
    perplexity: float | None = None                  # exp(val_loss): how many characters it is "choosing between"
    train_seconds: float | None = None
    actual_cost_usd: float | None = None
    error: str | None = None


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=500)
    max_new_chars: int = Field(default=200, ge=1, le=1000)
    temperature: float = Field(default=0.8, gt=0, le=2)
    seed: int | None = Field(default=None, ge=0)     # set it to get the same answer every time


class GenerateOut(BaseModel):
    job_id: str
    answer: str
