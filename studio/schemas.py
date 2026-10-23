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
    rank: Literal[4, 8, 16, 32] = 8


class JobOut(BaseModel):
    id: str
    name: str
    dataset_id: str
    status: JobStatus
    lr: float
    epochs: int
    rank: int
    estimated_cost_usd: float
