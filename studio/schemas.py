"""Request and response models: the contract of the API (Lesson 5)."""
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

# Ids are 12 hex characters. Checking this pattern means a client can never smuggle a file
# path (like ../../etc/passwd) into a request.
ID_PATTERN = r"^[0-9a-f]{12}$"

MAX_LORA_LR = 0.01                  # LoRA wants about 0.0002; the character model wants about 0.01

Backend = Literal["char", "lora", "dpo"]
DatasetKind = Literal["sft", "preference"]      # prompt and response, or prompt with a chosen and a rejected answer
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
    kind: DatasetKind = "sft"                       # "preference" rows train DPO jobs


class PreviewOut(BaseModel):
    id: str
    rows: list[dict[str, Any]]                      # as stored: the fields depend on the dataset's kind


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
    backend: Backend = "char"                       # "char": the tiny built-in model. "lora": fine-tune a real open model. "dpo": teach it preferences
    base_model: BaseModelName = "smollm2-135m"      # the model LoRA starts from. The character model ignores it
    from_job: str | None = Field(default=None, pattern=ID_PATTERN)   # dpo only: a finished LoRA job to start from
    beta: float = Field(default=0.1, gt=0, le=1)    # dpo only: how strongly the starting model holds the tuned one back
    alpha: float = Field(default=1.0, ge=0, le=10)  # dpo only: weight of the chosen answers' own loss (RPO); 0 is plain DPO

    @model_validator(mode="after")
    def lora_needs_a_small_learning_rate(self):
        if self.backend in ("lora", "dpo") and self.lr > MAX_LORA_LR:
            raise ValueError(f"lr {self.lr} is too high for {self.backend}: use about 0.0002 (at most {MAX_LORA_LR})")
        if self.from_job is not None and self.backend != "dpo":
            raise ValueError("from_job only applies to DPO jobs")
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
    val_loss: float | None = None                    # loss on rows the model never trained on (10+ rows only); dpo: its DPO loss
    perplexity: float | None = None                  # exp(val_loss): how many options it is "choosing between" (not for dpo)
    trainable_params: int | None = None              # lora and dpo: what the adapter trains...
    total_params: int | None = None                  # ...out of everything in the model
    from_job: str | None = None                      # dpo: the LoRA job it started from (None: the base model)
    beta: float | None = None                        # dpo: the strength of the pull back to the start model
    alpha: float | None = None                       # dpo: the weight of the chosen answers' own loss (0: plain DPO)
    reward_accuracy: float | None = None             # dpo: share of held-out pairs where the chosen answer wins
    reward_margin: float | None = None               # dpo: by how much, on average (beta times log-probabilities)
    prefers_before: float | None = None              # dpo: share of those pairs where the start model finds the chosen answer more likely
    prefers_after: float | None = None               # dpo: ...and the tuned model
    chosen_before: float | None = None               # dpo: the chosen answers' log-probability per token, start model...
    chosen_after: float | None = None                # ...and tuned model: it should rise, or at least not fall far
    rejected_before: float | None = None             # dpo: the same for the rejected answers...
    rejected_after: float | None = None              # ...which should fall
    measured_on: str | None = None                   # dpo: "validation" pairs, or "training" pairs for datasets under 10 rows
    train_seconds: float | None = None
    actual_cost_usd: float | None = None
    error: str | None = None


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=500)
    max_new_chars: int = Field(default=200, ge=1, le=1000)
    temperature: float = Field(default=0.8, gt=0, le=2)
    seed: int | None = Field(default=None, ge=0)     # set it to get the same answer every time
    adapter: bool = True                             # lora and dpo: false answers with the model the job started from (before/after)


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
    base: ScoreOut                      # the model the job started from: the base model, or for DPO the LoRA job's model
    tuned: ScoreOut
    examples: list[ExampleOut]
