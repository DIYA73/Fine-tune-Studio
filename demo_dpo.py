"""DPO demo: teach the LoRA-tuned FAQ model to say "I don't know" instead of making an answer up.

1. LoRA on the FAQ, as in demo_lora.py: the model learns Acme's facts, and invents answers to the rest.
2. DPO from that model on examples/acme_preferences.jsonl, 102 pairs. For the FAQ's own questions the right
   answer beats a near miss (a wrong number, or another question's answer) and beats the handoff. For 30
   questions the FAQ doesn't answer, the handoff beats a made-up answer.
3. Both models answer 18 reworded FAQ questions (examples/acme_eval.jsonl) and 14 new questions the FAQ
   doesn't answer (examples/acme_unknown_eval.jsonl): the LoRA model with the DPO adapter off, then on.

Run it from the project folder:  uv run python demo_dpo.py
    --alpha 0      plain DPO, without the chosen answers' own loss: see why that term is there
It trains on your CPU (STUDIO_DEVICE=mps tries the Mac GPU): about 2 minutes on an M5 MacBook Pro.
It talks to the API with the standard library only, so it needs no extra packages.
"""
import argparse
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

PORT = 8768
BASE = f"http://127.0.0.1:{PORT}"
LORA_EPOCHS = 20
RIGHT = 0.8              # an answer counts as right when its f1 against the true answer is at least this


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


def train(job, label):
    """Wait for a job, printing its loss as it goes."""
    shown, every = 0, max(1, job["epochs"] // 4)
    while True:
        job = call("GET", f"/jobs/{job['id']}")
        for epoch, loss in enumerate(job["loss_history"][shown:], start=shown + 1):
            if epoch % every == 0 or epoch == job["epochs"]:
                print(f"   epoch {epoch:>2}/{job['epochs']}  loss {loss:.3f}")
        shown = len(job["loss_history"])
        if job["status"] in ("done", "failed"):
            break
        time.sleep(1)
    if job["status"] == "failed":
        raise SystemExit(f"{label} failed: {job['error']}")
    return job


def short(text, width):
    text = " ".join(text.split())
    return text if len(text) <= width else text[:width - 1] + "…"


def main():
    parser = argparse.ArgumentParser(description="DPO: say \"I don't know\" instead of making an answer up")
    parser.add_argument("--epochs", type=int, default=8, help="DPO epochs (default 8)")
    parser.add_argument("--lr", type=float, default=0.0005, help="DPO learning rate (default 0.0005)")
    parser.add_argument("--beta", type=float, default=0.1, help="the pull back to the LoRA model (default 0.1)")
    parser.add_argument("--alpha", type=float, default=1.0, help="the chosen answers' own loss; 0 is plain DPO (default 1)")
    args = parser.parse_args()

    examples = Path(__file__).parent / "examples"
    started = time.time()
    with tempfile.TemporaryDirectory() as data_dir:      # a throw-away data folder: the demo leaves nothing behind
        env = {**os.environ, "STUDIO_DATA_DIR": data_dir}
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "studio.api:app", "--port", str(PORT), "--log-level", "warning"],
            env=env,
        )
        try:
            wait_for_server(server)

            faq = call("POST", "/datasets", upload=examples / "acme_faq.jsonl")
            body = {"name": "acme-faq", "dataset_id": faq["id"], "backend": "lora", "rank": 16, "lr": 0.0005, "epochs": LORA_EPOCHS}
            print(f"1. training a LoRA model on the FAQ ({LORA_EPOCHS} epochs; the first run downloads the base model)...")
            sft = train(call("POST", "/jobs", body), "LoRA training")

            pairs = call("POST", "/datasets", upload=examples / "acme_preferences.jsonl")
            body = {"name": "acme-careful", "dataset_id": pairs["id"], "backend": "dpo", "from_job": sft["id"], "rank": 16,
                    "lr": args.lr, "epochs": args.epochs, "beta": args.beta, "alpha": args.alpha}
            kind = "plain DPO" if args.alpha == 0 else f"DPO with alpha {args.alpha:g}"
            print(f"\n2. {kind} from that model on {pairs['report']['kept']} preference pairs ({args.epochs} epochs, "
                  f"beta {args.beta:g}, learning rate {args.lr:g})...")
            job = train(call("POST", "/jobs", body), "DPO training")
            print(f"   {job['train_seconds']:.0f} s; on the pairs it held out, the chosen answer is the more likely one for "
                  f"{job['prefers_before']:.0%} of them with the LoRA model and {job['prefers_after']:.0%} with DPO")
            print(f"   per token, the chosen answers' log-probability went from {job['chosen_before']:.2f} to "
                  f"{job['chosen_after']:.2f}, and the rejected ones' from {job['rejected_before']:.2f} to {job['rejected_after']:.2f}")

            print("\n3. scoring both models on 18 reworded FAQ questions and 14 questions the FAQ doesn't answer...")
            known = call("POST", f"/jobs/{job['id']}/evaluate", {"dataset_id": call("POST", "/datasets", upload=examples / "acme_eval.jsonl")["id"]})
            unknown = call("POST", f"/jobs/{job['id']}/evaluate",
                           {"dataset_id": call("POST", "/datasets", upload=examples / "acme_unknown_eval.jsonl")["id"]})

            def count(result, side):
                return sum(example[f"{side}_f1"] >= RIGHT for example in result["examples"])

            print(f"\n   {'':<36}{'LoRA':>8}{'DPO':>8}")
            print(f"   {'known questions, answered right':<36}{count(known, 'base'):>5}/{len(known['examples'])}"
                  f"{count(known, 'tuned'):>5}/{len(known['examples'])}")
            print(f"   {'unknown questions, handed off':<36}{count(unknown, 'base'):>5}/{len(unknown['examples'])}"
                  f"{count(unknown, 'tuned'):>5}/{len(unknown['examples'])}")
            if known["prompts_also_in_training"] or unknown["prompts_also_in_training"]:
                print("   (some of these questions were in the training data: the scores are inflated)")

            print(f"\n   {'unknown question':<46}{'LoRA said':<44}DPO said")
            for example in unknown["examples"]:
                print(f"   {short(example['prompt'], 44):<46}{short(example['base'], 42):<44}{short(example['tuned'], 60)}")

            changed = [e for e in known["examples"] if (e["base_f1"] >= RIGHT) != (e["tuned_f1"] >= RIGHT)]
            if changed:
                print(f"\n   known questions that changed{'':<18}{'LoRA said':<44}DPO said")
                for example in changed:
                    mark = "now right" if example["tuned_f1"] >= RIGHT else "now wrong"
                    print(f"   {short(example['prompt'], 34):<36}{mark:<10}{short(example['base'], 42):<44}"
                          f"{short(example['tuned'], 60)}")
            print(f"\n   {(time.time() - started) / 60:.1f} min in all")
        finally:
            server.terminate()
            server.wait()


if __name__ == "__main__":
    main()
