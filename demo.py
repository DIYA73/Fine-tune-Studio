"""End-to-end demo: start the API, upload sample.jsonl, train a model, ask it questions.

Run it from the project folder:  uv run python demo.py
It talks to the API with the standard library only, so it needs no extra packages.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

PORT = 8765
BASE = f"http://127.0.0.1:{PORT}"
QUESTIONS = ["2+2?", "Capital of France?", "Say hello in Sorani Kurdish"]


def call(method, path, body=None, upload=None):
    """Call the API and return its JSON answer. Send a JSON body, or upload a file."""
    headers, data = {}, None
    if upload is not None:
        boundary = uuid.uuid4().hex
        head = f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{upload.name}"\r\n'
        data = (head + "Content-Type: application/jsonl\r\n\r\n").encode() + upload.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
        headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
    elif body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)
    except urllib.error.HTTPError as err:
        raise SystemExit(f"{method} {path} failed: {err.code} {err.read().decode()}")


def wait_for_server(server, timeout=90):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise SystemExit("the server stopped: start it by hand to see the error")
        try:
            urllib.request.urlopen(f"{BASE}/health", timeout=2).close()
            return
        except OSError:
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
            dataset = call("POST", "/datasets", upload=sample)
            print("1. uploaded:", dataset["report"])

            body = {"name": "demo", "dataset_id": dataset["id"], "lr": 0.01, "epochs": 100}
            job = call("POST", "/jobs", body)
            print(f"2. job {job['id']} queued, estimated cost ${job['estimated_cost_usd']}")

            last = None
            while True:
                job = call("GET", f"/jobs/{job['id']}")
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
                answer = call("POST", f"/jobs/{job['id']}/generate", ask)["answer"]
                print(f"   {question!r} -> {answer!r}")
        finally:
            server.terminate()
            server.wait()


if __name__ == "__main__":
    main()
