"""The job queue. One worker thread trains one job at a time, like a single GPU would:
the jobs behind it wait in the queued state."""
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from studio import costs, lora, trainer
from studio.dataset_tools import read_jsonl
from studio.schemas import JobOut, JobStatus

JOBS: dict[str, JobOut] = {}        # kept in memory for now; a database comes in a later phase
_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="trainer")


def submit(job: JobOut, dataset_path: Path, model_path: Path) -> None:
    """Register the job and put it in the queue."""
    JOBS[job.id] = job
    _worker.submit(_run, job, dataset_path, model_path)


def drain(timeout: float = 120) -> None:
    """Block until every queued job has finished (the queue is first in, first out)."""
    _worker.submit(lambda: None).result(timeout=timeout)


def observations(backend: str = "char") -> list[tuple[float, float]]:
    """(units, seconds) of every finished job of this backend: what its cost estimate learns from.
    The backends are kept apart because a character costs far less than a row of text."""
    return [
        (job.num_examples * job.epochs, job.train_seconds)
        for job in list(JOBS.values())
        if job.backend == backend and job.status == JobStatus.DONE and job.train_seconds
    ]


def _run(job: JobOut, dataset_path: Path, model_path: Path) -> None:
    job.status = JobStatus.RUNNING
    try:
        rows = read_jsonl(dataset_path)

        def on_epoch(epoch: int, loss: float) -> None:
            job.loss_history = [*job.loss_history, round(loss, 6)]

        if job.backend == "lora":
            result = lora.train(rows, job.epochs, job.lr, job.rank, job.base_model, on_epoch=on_epoch)
            lora.save(model_path, result)
            job.trainable_params = result.trainable_params
            job.total_params = result.total_params
        else:
            result = trainer.train(rows, job.epochs, job.lr, on_epoch=on_epoch)
            trainer.save_model(model_path, result)
    except Exception as err:        # a failed job must never take the worker down with it
        job.error = str(err) or type(err).__name__
        job.status = JobStatus.FAILED
        return

    if result.val_loss is not None:
        job.val_loss = round(result.val_loss, 6)
        job.perplexity = round(math.exp(result.val_loss), 4)
    job.train_seconds = round(result.seconds, 4)
    job.actual_cost_usd = costs.seconds_to_usd(result.seconds)
    job.status = JobStatus.DONE      # last, so anyone who sees "done" sees everything else too
