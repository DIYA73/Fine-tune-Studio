"""End-to-end demo: start the API, upload sample.jsonl, train a model, ask it questions.

Run it from the project folder:  uv run python demo.py
"""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

PORT = 8765
BASE = f"http://127.0.0.1:{PORT}"
QUESTIONS = ["2+2?", "Capital of France?", "Say hello in Sorani Kurdish"]


def ok(response):
    """The JSON of a successful response; a readable error message otherwise."""
    if response.is_error:
        raise SystemExit(f"{response.request.method} {response.request.url.path} failed: {response.status_code} {response.text}")
    return response.json()


def wait_for_server(server, timeout=90):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise SystemExit("the server stopped: start it by hand to see the error")
        try:
            if httpx.get(f"{BASE}/health", timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise SystemExit("the server did not start in time")


def main():
    sample = Path(__file__).parent / "sample.jsonl"
    with tempfile.TemporaryDirectory() as data_dir:      # a throw-away data folder: the demo leaves nothing behind
        env = {**os.environ, "STUDIO_DATA_DIR": data_dir}
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "studio.api:app", "--port", str(PORT), "--log-level", "warning"],
            env=env,
        )
        try:
            wait_for_server(server)
            with httpx.Client(base_url=BASE, timeout=30) as api:
                files = {"file": ("sample.jsonl", sample.read_bytes())}
                dataset = ok(api.post("/datasets", files=files))
                print("1. uploaded:", dataset["report"])

                body = {"name": "demo", "dataset_id": dataset["id"], "lr": 0.01, "epochs": 100}
                job = ok(api.post("/jobs", json=body))
                print(f"2. job {job['id']} queued, estimated cost ${job['estimated_cost_usd']}")

                last = None
                while True:
                    job = ok(api.get(f"/jobs/{job['id']}"))
                    if job["status"] != last:
                        print("   status:", job["status"])
                        last = job["status"]
                    if job["status"] in ("done", "failed"):
                        break
                    time.sleep(0.3)
                if job["status"] == "failed":
                    raise SystemExit(f"training failed: {job['error']}")
                losses = job["loss_history"]
                print(f"3. trained: loss {losses[0]:.3f} -> {losses[-1]:.3f} in {job['train_seconds']}s, actual cost ${job['actual_cost_usd']}")

                print("4. asking the model:")
                for question in QUESTIONS:
                    ask = {"prompt": question, "temperature": 0.2, "seed": 0}
                    answer = ok(api.post(f"/jobs/{job['id']}/generate", json=ask))["answer"]
                    print(f"   {question!r} -> {answer!r}")
        finally:
            server.terminate()
            server.wait()


if __name__ == "__main__":
    main()
