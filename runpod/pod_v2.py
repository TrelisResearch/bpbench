"""RunPod pod control via the v2 REST API (https://api.runpod.io/v2).

The v1 host (rest.runpod.io) no longer resolves as of 2026-12; v2 has a different
schema (gpu.{id,count,minCudaVersion}, image, disk, cloud, startSsh; pod.status,
pod.ssh.direct). Spec: https://api.runpod.io/v2/openapi.json

Launches IDLE (no start command) so sshd stays up; drive over SSH + tunnel, score
locally (PROVIDERS.md section 2). `minCudaVersion` replaces the manual "check the
host driver first" step: modern vLLM's torch needs a CUDA 13.0 host.

Usage:
    uv run runpod/pod_v2.py --status
    uv run runpod/pod_v2.py --gpus                       # 48 GB-class availability + CUDA versions
    uv run runpod/pod_v2.py --launch NAME --gpu "NVIDIA L40S" [--disk 150] [--min-cuda 13.0] [--dry-run]
    uv run runpod/pod_v2.py --details POD_ID
    uv run runpod/pod_v2.py --watch POD_ID SECONDS       # teardown backstop: terminate after timeout
    uv run runpod/pod_v2.py --kill POD_ID
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

from dotenv import load_dotenv

load_dotenv()
KEY = os.environ["RUNPOD_API_KEY"]
API = "https://api.runpod.io/v2"
IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"


def call(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(API + path, data=data, method=method,
                                 headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json",
                                          "User-Agent": "pretrain-bpb/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read().decode()
            return r.status, (json.loads(raw) if raw.strip() else None)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:2000]
    except (urllib.error.URLError, OSError) as e:  # DNS failure, reset, timeout
        return 0, f"network error: {e}"


def pod_line(p):
    ssh = (p.get("ssh") or {}).get("direct") or {}
    cost = p.get("cost")
    return (f"{p.get('id')}  {p.get('status')}  {p.get('name')}  gpu={(p.get('gpu') or {}).get('id')} "
            f"cuda={p.get('cudaVersion')}  cost={json.dumps(cost)[:80]}  ssh={ssh.get('host')}:{ssh.get('port')}")


ap = argparse.ArgumentParser()
ap.add_argument("--status", action="store_true")
ap.add_argument("--gpus", action="store_true")
ap.add_argument("--launch")
ap.add_argument("--gpu", default="NVIDIA L40S")
ap.add_argument("--disk", type=int, default=150)
ap.add_argument("--min-cuda", default="13.0")
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--details")
ap.add_argument("--watch", nargs=2, metavar=("POD_ID", "SECONDS"))
ap.add_argument("--kill")
a = ap.parse_args()

if a.status:
    s, r = call("GET", "/pods")
    pods = r.get("pods", []) if isinstance(r, dict) else []
    print(f"HTTP {s}: {len(pods)} pods")
    for p in pods:
        print(" ", pod_line(p))
elif a.gpus:
    s, r = call("GET", "/catalog/gpus?include=AVAILABILITY&product=POD")
    print(f"HTTP {s}")
    for g in (r.get("gpus", r.get("items", [])) if isinstance(r, dict) else []):
        if any(k in g.get("id", "") for k in ("L40", "A6000", "6000 Ada", "A40", "A100", "RTX 5090", "H100")):
            print(" ", json.dumps(g)[:700])
    if not isinstance(r, dict):
        print(r)
elif a.details:
    s, r = call("GET", f"/pods/{a.details}")
    print(json.dumps(r, indent=2) if isinstance(r, dict) else r)
elif a.kill:
    print(call("DELETE", f"/pods/{a.kill}"))
elif a.watch:
    pod, limit = a.watch[0], int(a.watch[1])
    t0 = time.time()
    print(f"[watch] {pod}: terminate after {limit}s", flush=True)
    while True:
        time.sleep(120)
        s, r = call("GET", f"/pods/{pod}")
        if s == 404 or (isinstance(r, dict) and r.get("status") in ("TERMINATED", "EXITED", "DELETED")):
            print(f"[watch] pod gone (HTTP {s}) — done", flush=True)
            break
        if time.time() - t0 > limit:
            # keep looping: the next pass confirms the pod is gone, or tries again
            print(f"[watch] hard timeout — terminating: {call('DELETE', f'/pods/{pod}')}", flush=True)
            continue
        print(f"[watch] {int(time.time() - t0)}s status={isinstance(r, dict) and r.get('status')}", flush=True)
elif a.launch:
    hf = os.environ["HF_TOKEN"]
    cfg = {
        "name": a.launch,
        "image": IMAGE,
        "gpu": {"id": a.gpu, "count": 1, "minCudaVersion": a.min_cuda},
        "cloud": "SECURE",
        "disk": a.disk,
        "ports": ["22/tcp"],
        "startSsh": True,
        "env": {"HF_TOKEN": hf, "HUGGING_FACE_HUB_TOKEN": hf},
    }
    print(json.dumps({**cfg, "env": {k: "<set>" for k in cfg["env"]}}, indent=2))
    if a.dry_run:
        sys.exit("[dry-run] not launching")
    s, r = call("POST", "/pods", cfg)
    print(f"HTTP {s}")
    print(pod_line(r) if isinstance(r, dict) and r.get("id") else r)
else:
    ap.print_help()
