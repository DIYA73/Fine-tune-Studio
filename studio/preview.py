"""Dataset preview endpoint: the first rows of a stored dataset."""
from itertools import islice

from fastapi import APIRouter, HTTPException, Path, Query

from studio import storage
from studio.dataset_tools import stream_jsonl
from studio.schemas import ID_PATTERN, PreviewOut

router = APIRouter()


@router.get("/datasets/{dataset_id}/preview", response_model=PreviewOut)
def preview(
    dataset_id: str = Path(pattern=ID_PATTERN),
    limit: int = Query(default=5, ge=1, le=100),
):
    """Return {"id": dataset_id, "rows": [...]} with the first `limit` rows of the stored dataset.
    Unknown dataset id: HTTP 404. Read the file with stream_jsonl and islice, never the whole file."""
    file = storage.dataset_file(dataset_id)
    if not file.exists():
        raise HTTPException(status_code=404, detail="dataset not found")
    return {"id": dataset_id, "rows": list(islice(stream_jsonl(file), limit))}
