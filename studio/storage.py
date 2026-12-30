"""Where datasets and trained models live on disk. The folder comes from STUDIO_DATA_DIR (default: ./data)."""
import json
import os
from pathlib import Path
from uuid import uuid4


def data_dir() -> Path:
    path = Path(os.environ.get("STUDIO_DATA_DIR", "data"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def new_id() -> str:
    return uuid4().hex[:12]          # 12 hex characters


def dataset_file(dataset_id: str) -> Path:
    return data_dir() / f"{dataset_id}.jsonl"


def meta_file(dataset_id: str) -> Path:
    return data_dir() / f"{dataset_id}.meta.json"


def model_file(job_id: str) -> Path:
    """The trained character model: one file."""
    return data_dir() / f"{job_id}.model.pt"


def adapter_dir(job_id: str) -> Path:
    """The trained LoRA adapter: a folder (the base model is not stored, only the small change on top of it)."""
    return data_dir() / f"{job_id}.adapter"


def save_meta(dataset_id: str, meta: dict) -> None:
    meta_file(dataset_id).write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


def load_meta(dataset_id: str) -> dict | None:
    path = meta_file(dataset_id)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def list_dataset_meta() -> list[dict]:
    """Return the stored dataset metadata in dataset ID order."""
    paths = sorted(data_dir().glob("*.meta.json"))
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths if path.is_file()]
