"""Request and response models: the contract of the API (Lesson 5)."""
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, model_validator

# Ids are 12 hex characters. Checking this pattern means a client can never smuggle a file
# path (like ../../etc/passwd) into a request.
ID_PATTERN = r"^[0-9a-f]{12}$"

MAX_LORA_LR = 0.01                  # LoRA wants about 0.0002; the character model wants about 0.01

Backend = Literal["char", "lora"]
BaseModelName = Literal["smollm2-135m", "qwen2.5-0.5b"]      # the models the server is willing to download (see studio/lora.py)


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
    rank: Literal[4, 8, 16, 32] = 8                 # LoRA rank: how big the adapter is. The character model ignores it
    backend: Backend = "char"                       # "char": the tiny built-in model. "lora": fine-tune a real open model
    base_model: BaseModelName = "smollm2-135m"      # the model LoRA starts from. The character model ignores it

    @model_validator(mode="after")
    def lora_needs_a_small_learning_rate(self):
        if self.backend == "lora" and self.lr > MAX_LORA_LR:
            raise ValueError(f"lr {self.lr} is too high for LoRA: use about 0.0002 (at most {MAX_LORA_LR})")
        return self


class JobOut(BaseModel):
    id: str
    name: str
    dataset_id: str
    status: JobStatus
    lr: float
    epochs: int
    rank: int
    estimated_cost_usd: float
    backend: Backend = "char"
    base_model: str | None = None                    # the Hugging Face model LoRA started from (lora only)
    num_examples: int = 0                            # work per epoch: characters of text (char) or rows (lora)
    loss_history: list[float] = Field(default_factory=list)   # average training loss of each finished epoch
    val_loss: float | None = None                    # loss on rows the model never trained on (10+ rows only)
    perplexity: float | None = None                  # exp(val_loss): how many options it is "choosing between"
    trainable_params: int | None = None              # lora only: what the adapter trains...
    total_params: int | None = None                  # ...out of everything in the model
    train_seconds: float | None = None
    actual_cost_usd: float | None = None
    error: str | None = None


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=500)
    max_new_chars: int = Field(default=200, ge=1, le=1000)
    temperature: float = Field(default=0.8, gt=0, le=2)
    seed: int | None = Field(default=None, ge=0)     # set it to get the same answer every time
    adapter: bool = True                             # lora only: false answers with the untouched base model (before/after)


class GenerateOut(BaseModel):
    job_id: str
    answer: str


class EvaluateRequest(BaseModel):
    dataset_id: str = Field(pattern=ID_PATTERN)     # an uploaded dataset of questions the model never trained on


class ScoreOut(BaseModel):
    exact_match: float      # the whole answer is right (ignoring case and punctuation)
    contains: float         # the right answer appears somewhere in what the model said
    f1: float               # how many of the right words it used, without padding the answer with extras


class ExampleOut(BaseModel):
    prompt: str
    reference: str
    base: str
    tuned: str
    base_f1: float
    tuned_f1: float


class EvaluationOut(BaseModel):
    job_id: str
    dataset_id: str
    rows: int
    prompts_also_in_training: int       # questions the model trained on: above 0, the scores are inflated
    base: ScoreOut
    tuned: ScoreOut
    examples: list[ExampleOut]
