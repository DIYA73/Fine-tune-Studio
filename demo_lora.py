"""LoRA demo: fine-tune a small open model on a made-up company FAQ, compare it with the original,
then score both on 18 questions worded differently from the training data.

Run it from the project folder:  uv run python demo_lora.py
The first run downloads the base model (about 270 MB) and trains on your CPU: allow a few minutes.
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

PORT = 8766
BASE = f"http://127.0.0.1:{PORT}"
EPOCHS = 20
QUESTIONS = [
    "What is the refund window for Acme Cloud?",         # asked exactly as in the data
    "How much does the Team plan cost?",                  # asked exactly as in the data
    "Where is my data stored?",                           # asked exactly as in the data
    "Can I get my money back?",                           # new wording of a fact it saw
    "How many API calls can I make each minute?",         # new wording of a fact it saw
]


def call(method, path, body=None, upload=None, timeout=180):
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
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as err:
        raise SystemExit(f"{method} {path} failed: {err.code} {err.read().decode()}")


def wait_for_server(server, timeout=120):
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
    faq = Path(__file__).parent / "examples" / "acme_faq.jsonl"
    with tempfile.TemporaryDirectory() as data_dir:      # a throw-away data folder: the demo leaves nothing behind
        env = {**os.environ, "STUDIO_DATA_DIR": data_dir}
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "studio.api:app", "--port", str(PORT), "--log-level", "warning"],
            env=env,
        )
        try:
            wait_for_server(server)
            dataset = call("POST", "/datasets", upload=faq)
            print("1. uploaded:", dataset["report"])

            body = {
                "name": "acme-faq", "dataset_id": dataset["id"], "backend": "lora", "base_model": "smollm2-135m",
                "rank": 16, "lr": 0.0005, "epochs": EPOCHS,
            }
            job = call("POST", "/jobs", body)
            print(f"2. LoRA job {job['id']} queued on {job['base_model']}, estimated cost ${job['estimated_cost_usd']}")
            print("   loading the base model: the first run downloads it, so this can take a few minutes...")

            shown = 0
            while True:
                job = call("GET", f"/jobs/{job['id']}")
                for epoch, loss in enumerate(job["loss_history"][shown:], start=shown + 1):
                    print(f"   epoch {epoch:>2}/{EPOCHS}  loss {loss:.3f}")
                shown = len(job["loss_history"])
                if job["status"] in ("done", "failed"):
                    break
                time.sleep(1)
            if job["status"] == "failed":
                raise SystemExit(f"training failed: {job['error']}")
            share = 100 * job["trainable_params"] / job["total_params"]
            print(f"3. trained {job['trainable_params']:,} of {job['total_params']:,} parameters ({share:.1f}%) in {job['train_seconds']}s, actual cost ${job['actual_cost_usd']}")
            if job["perplexity"]:
                print(f"   on rows it never trained on: loss {job['val_loss']}, perplexity {job['perplexity']}")

            print("4. the original model against the fine-tuned one:")
            for question in QUESTIONS:
                ask = {"prompt": question, "temperature": 0.2, "seed": 0, "max_new_chars": 120}
                before = call("POST", f"/jobs/{job['id']}/generate", {**ask, "adapter": False})["answer"]
                after = call("POST", f"/jobs/{job['id']}/generate", ask)["answer"]
                print(f"\n   Q: {question}\n   original: {before!r}\n   tuned:    {after!r}")

            print("\n5. scoring both models on 18 questions worded differently from the training data (a minute or two)...")
            held_out = call("POST", "/datasets", upload=Path(__file__).parent / "examples" / "acme_eval.jsonl")
            result = call("POST", f"/jobs/{job['id']}/evaluate", {"dataset_id": held_out["id"]}, timeout=900)
            print(f"   questions that were also in the training data: {result['prompts_also_in_training']} (0 means the test is fair)")
            print(f"   {'':14}{'original':>10}{'tuned':>10}")
            for metric in ("exact_match", "contains", "f1"):
                print(f"   {metric:<14}{result['base'][metric]:>10.2f}{result['tuned'][metric]:>10.2f}")
            missed = [item for item in result["examples"] if item["tuned_f1"] < 0.8]
            print(f"   the tuned model got {len(result['examples']) - len(missed)} of {len(result['examples'])} right (f1 of 0.8 or more)")
            for item in missed:
                print(f"\n   missed: {item['prompt']}\n   tuned:    {item['tuned']!r}\n   expected: {item['reference']!r}")
        finally:
            server.terminate()
            server.wait()


if __name__ == "__main__":
    main()
