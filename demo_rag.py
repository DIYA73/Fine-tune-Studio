"""RAG demo: four ways to answer questions about a company, scored on the same 18 reworded questions.

    1. the original model (SmolLM2-135M-Instruct)
    2. the same model fine-tuned with LoRA on the company FAQ
    3. the original model, shown the relevant lines of the company handbook (retrieval)
    4. the fine-tuned model, shown the relevant lines (both together)

Run it from the project folder:  uv run python demo_rag.py
It trains a LoRA model first and downloads a small embedding model (about 90 MB) the first time:
allow ten minutes. It talks to the API with the standard library only.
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

PORT = 8767
BASE = f"http://127.0.0.1:{PORT}"
EPOCHS = 20
RIGHT = 0.8              # an answer counts as right when its f1 is at least this
SAMPLE_QUESTIONS = ["Can I get my money back?", "In which country is my data kept?", "How can I cancel?"]


def call(method, path, body=None, upload=None, timeout=900):
    """Call the API and return its JSON answer. Send a JSON body, or upload a file."""
    headers, data = {}, None
    if upload is not None:
        boundary = uuid.uuid4().hex
        head = f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{upload.name}"\r\n'
        data = (head + "Content-Type: text/plain\r\n\r\n").encode() + upload.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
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
    examples = Path(__file__).parent / "examples"
    with tempfile.TemporaryDirectory() as data_dir:      # a throw-away data folder: the demo leaves nothing behind
        env = {**os.environ, "STUDIO_DATA_DIR": data_dir}
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "studio.api:app", "--port", str(PORT), "--log-level", "warning"],
            env=env,
        )
        try:
            wait_for_server(server)

            faq = call("POST", "/datasets", upload=examples / "acme_faq.jsonl")
            body = {"name": "acme-faq", "dataset_id": faq["id"], "backend": "lora", "rank": 16, "lr": 0.0005, "epochs": EPOCHS}
            job = call("POST", "/jobs", body)
            print(f"1. training a LoRA model on the FAQ ({EPOCHS} epochs; the first run downloads the base model)...")
            shown = 0
            while True:
                job = call("GET", f"/jobs/{job['id']}")
                for epoch, loss in enumerate(job["loss_history"][shown:], start=shown + 1):
                    if epoch % 5 == 0:
                        print(f"   epoch {epoch:>2}/{EPOCHS}  loss {loss:.3f}")
                shown = len(job["loss_history"])
                if job["status"] in ("done", "failed"):
                    break
                time.sleep(1)
            if job["status"] == "failed":
                raise SystemExit(f"training failed: {job['error']}")

            questions = call("POST", "/datasets", upload=examples / "acme_eval.jsonl")
            print("2. scoring the original and the tuned model on 18 reworded questions, without retrieval...")
            plain = call("POST", f"/jobs/{job['id']}/evaluate", {"dataset_id": questions["id"]})

            handbook = call("POST", "/knowledge", upload=examples / "acme_handbook.md")
            print(f"3. the handbook is cut into {handbook['chunks']} chunks and embedded ({handbook['embedding_model']})")
            for question in SAMPLE_QUESTIONS:
                reply = call("POST", f"/knowledge/{handbook['id']}/ask", {"question": question, "top_k": 3})
                best = reply["sources"][0]
                print(f"\n   Q: {question}\n   A: {reply['answer']!r}\n   found (similarity {best['score']:.2f}): {best['text']!r}")

            print("\n4. scoring the same 18 questions with retrieval (original and tuned model)...")
            rag = call("POST", f"/knowledge/{handbook['id']}/evaluate", {"dataset_id": questions["id"], "top_k": 3, "job_id": job["id"]})

            setups = [
                ("original model", plain["base"], [e["base_f1"] for e in plain["examples"]]),
                ("tuned with LoRA", plain["tuned"], [e["tuned_f1"] for e in plain["examples"]]),
                ("original + retrieval", rag["base"], [e["base_f1"] for e in rag["examples"]]),
                ("tuned + retrieval", rag["tuned"], [e["tuned_f1"] for e in rag["examples"]]),
            ]
            total = len(rag["examples"])
            print(f"\n   {'setup':<24}{'exact':>7}{'contains':>10}{'f1':>7}{'right':>9}")
            for name, scores, f1s in setups:
                right = sum(value >= RIGHT for value in f1s)
                print(f"   {name:<24}{scores['exact_match']:>7.2f}{scores['contains']:>10.2f}{scores['f1']:>7.2f}{right:>6}/{total}")
            print(f"\n   retrieval put the right chunk first for {round(rag['recall_at_1'] * total)} of {total} questions,")
            print(f"   and within the top {rag['top_k']} for {round(rag['recall_at_k'] * total)} of {total}")

            print(f"\n   {'question':<48}" + "".join(f"{name:>8}" for name in ("orig", "tuned", "+ret", "t+ret")))
            for i, example in enumerate(rag["examples"]):
                marks = ["yes" if f1s[i] >= RIGHT else "-" for _, _, f1s in setups]
                print(f"   {example['prompt']:<48}" + "".join(f"{mark:>8}" for mark in marks))
        finally:
            server.terminate()
            server.wait()


if __name__ == "__main__":
    main()
