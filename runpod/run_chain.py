"""Serve a list of HF models one at a time on a RunPod pod (vLLM) and score exact
BPB locally through an SSH tunnel, following PROVIDERS.md section 2.

For each model: start vLLM on the pod -> wait for /health -> run bpb/score.py
against http://localhost:8000 on every slice -> SIGINT vLLM -> wait for the GPU
to empty -> delete that model's HF cache -> next. Slice text never leaves this
machine except as scoring requests to our own pod. Cached results are skipped,
so the script is safe to re-run.

The pod needs vLLM installed and a /root/pod_secrets.sh that exports HF_TOKEN.

Usage: uv run runpod/run_chain.py <ssh_host> <ssh_port> [--tag 2026-11] [--only LABEL ...]
"""
import argparse
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

MODELS = [  # (HF id, results label) — same-size Qwen chain, base then instruct, plus two size controls
    ("Qwen/Qwen1.5-7B", "vllm--Qwen1.5-7B"),
    ("Qwen/Qwen2-7B", "vllm--Qwen2-7B"),
    ("Qwen/Qwen2.5-7B", "vllm--Qwen2.5-7B"),
    ("Qwen/Qwen3-8B-Base", "vllm--Qwen3-8B-Base"),
    ("Qwen/Qwen3.5-9B-Base", "vllm--Qwen3.5-9B-Base"),
    ("Qwen/Qwen3.5-4B-Base", "vllm--Qwen3.5-4B-Base"),
    ("Qwen/Qwen3-4B-Base", "vllm--Qwen3-4B-Base"),
    ("Qwen/Qwen1.5-7B-Chat", "vllm--Qwen1.5-7B-Chat"),
    ("Qwen/Qwen2-7B-Instruct", "vllm--Qwen2-7B-Instruct"),
    ("Qwen/Qwen2.5-7B-Instruct", "vllm--Qwen2.5-7B-Instruct"),
    ("Qwen/Qwen3-8B", "vllm--Qwen3-8B"),
    ("Qwen/Qwen3.5-9B", "vllm--Qwen3.5-9B"),
]
SLICE_NAMES = ["hansard", "congressional", "arxiv", "code_gentoo", "code_linux", "code_cpython",
               "code_vscode", "code_transformers", "code_rust"]  # add your own held-out slices here
RAW = Path("results/raw")
LOAD_TIMEOUT_S = 30 * 60

ap = argparse.ArgumentParser()
ap.add_argument("host")
ap.add_argument("port")
ap.add_argument("--tag", default="2026-11")
ap.add_argument("--only", nargs="*")
ap.add_argument("--skip-slices", nargs="*", default=[])
ap.add_argument("--local-port", default="18411")
ap.add_argument("--hf-home", default="/root/.cache/huggingface",
                help="HF cache dir on the pod; /dev/shm/hf keeps downloads off a full disk")
a = ap.parse_args()
SSH = ["ssh", "-i", str(Path.home() / ".ssh/id_runpod"), "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
       "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR", "-o", "ServerAliveInterval=30",
       "-p", a.port, f"root@{a.host}"]
slices = [Path(f"data/slices/{s}_{a.tag}.jsonl") for s in SLICE_NAMES if s not in a.skip_slices]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def ssh(cmd, check=False):
    try:
        r = subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        if check:
            raise
        return ""
    if check and r.returncode != 0:
        raise RuntimeError(f"ssh failed: {r.stderr[:300]}")
    return r.stdout.strip()


LOCAL = f"http://localhost:{a.local_port}"


def healthy(label=None):
    """True if the tunnelled endpoint is up — and, if label is given, serving that model
    (guards against scoring some other service that happens to own the local port)."""
    try:
        with urllib.request.urlopen(f"{LOCAL}/health", timeout=5) as r:
            if r.status != 200:
                return False
        if label is None:
            return True
        import json
        with urllib.request.urlopen(f"{LOCAL}/v1/models", timeout=5) as r:
            return label in [m["id"] for m in json.load(r)["data"]]
    except Exception:  # noqa: BLE001
        return False


def gpu_mib():
    """GPU memory in use, or None if the reading failed (ssh hiccup): never treat
    an unknown reading as a free GPU."""
    out = ssh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits")
    try:
        return int(out.split()[0])
    except (IndexError, ValueError):
        return None


def stop_vllm():
    # SIGINT first (PROVIDERS.md rule 9). Background jobs of a non-interactive shell
    # inherit SIGINT=ignore, so a fully loaded server may not react: then SIGTERM,
    # which vLLM/uvicorn handles as a graceful shutdown. Only called after load.
    for sig, waits in (("INT", 4), ("TERM", 40)):
        ssh(f"pkill -{sig} -f '[v]llm serve' || true")
        for _ in range(waits):
            time.sleep(5)
            used = gpu_mib()
            if used is not None and used < 500:
                return True
    return False


while (missing := [s.name for s in slices if not s.exists()]):
    log(f"waiting for slices: {missing}")
    time.sleep(60)

tunnel = subprocess.Popen(SSH[:-1] + ["-o", "ExitOnForwardFailure=yes", "-N", "-L",
                           f"{a.local_port}:localhost:8000", SSH[-1]])
time.sleep(4)
if tunnel.poll() is not None:
    sys.exit(f"SSH tunnel failed to bind local port {a.local_port}")
try:
    used = gpu_mib()
    if used is None:
        sys.exit("could not read GPU memory over ssh — check the pod before starting")
    if used >= 500 or healthy():
        log("GPU busy at start — stopping leftover vLLM")
        if not stop_vllm():
            sys.exit("GPU did not free — pod needs a relaunch")
    for hf_id, label in MODELS:
        if a.only and label not in a.only:
            continue
        todo = [s for s in slices if not (RAW / f"{label}__{s.stem}.json").exists()]
        if not todo:
            log(f"{label}: all slices cached — skip")
            continue
        log(f"{label}: serving {hf_id} ({len(todo)} slices to score)")
        ssh("setsid bash -c 'source /root/pod_secrets.sh; export VLLM_USE_FLASHINFER_SAMPLER=0; export HF_HOME=" + a.hf_home + "; vllm serve " + hf_id + " --served-model-name " + label +
            " --port 8000 --max-model-len 16384 --gpu-memory-utilization 0.90 --enforce-eager"
            " > /root/vllm.log 2>&1' > /dev/null 2>&1 &", check=True)
        t0 = time.time()
        ok = False
        while time.time() - t0 < LOAD_TIMEOUT_S:
            time.sleep(15)
            if healthy(label):
                ok = True
                break
            if not ssh("pgrep -f '[v]llm serve' | head -1"):
                break  # process died
        if not ok:
            log(f"{label}: FAILED to become healthy — vllm.log tail:\n" + ssh("tail -15 /root/vllm.log")[-1800:])
            if ssh("pgrep -f '[v]llm serve' | head -1"):
                log(f"{label}: vLLM still running after timeout — leaving it (never interrupt a download); aborting chain")
                sys.exit(2)
            continue
        log(f"{label}: healthy after {int(time.time() - t0)}s — scoring")
        r = subprocess.run(["uv", "run", "bpb/score.py", "--models", label, "--slices", *map(str, todo),
                            "--base-url", f"{LOCAL}/v1/completions", "--key-env", "NONE",
                            "--provider", "vllm"], capture_output=True, text=True)
        for line in r.stdout.splitlines():
            if "done:" in line:
                log("  " + line.strip())
        n_fail = r.stderr.count("chunk failed")
        if n_fail or r.returncode:
            log(f"  {label}: exit {r.returncode}, {n_fail} failed chunks; first errors: " +
                " | ".join(x.strip()[:160] for x in r.stderr.splitlines() if "chunk failed" in x or "Error" in x)[:600])
        if not stop_vllm():
            log(f"{label}: GPU did not free after SIGINT — aborting chain (pod needs a relaunch)")
            sys.exit(3)
        # Weights live in a shared content-addressed <HF_HOME>/hub/blobs store, so removing only
        # models--<id> frees nothing (the disk filled after 10 models). Clear this run's hub dir.
        ssh("rm -rf " + a.hf_home + "/hub")
    log("chain complete")
finally:
    tunnel.terminate()
