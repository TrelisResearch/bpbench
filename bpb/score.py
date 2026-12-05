"""Exact BPB scoring via Fireworks completions echo+logprobs.

For each (model, slice) pair: chunk documents, teacher-force each chunk
through /v1/completions with echo=true + logprobs, sum cross-entropy bits
over prompt tokens (skipping position 0, which has no conditional logprob),
divide by UTF-8 bytes of the scored tokens.

Usage:
    uv run bpb/score.py                      # all slices, all models
    uv run bpb/score.py --models gpt-oss-20b --slices data/slices/code_2026-07.jsonl
"""

import argparse
import glob
import http.client
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DEFAULT_API_URL = "https://api.fireworks.ai/inference/v1/completions"
MODELS = [
    "deepseek-v4-pro",
    "glm-5p2",
    "kimi-k2p6",
    "qwen3p7-plus",
    "gpt-oss-120b",
    "gpt-oss-20b",
]
CHUNK_CHARS = 12_000  # ~3k tokens, comfortably under every model's context
MAX_WORKERS = 8
MAX_RETRIES = 5
RESULTS_DIR = Path("results/raw")


def chunk_document(text: str, size: int = CHUNK_CHARS) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)]


def score_chunk(model: str, chunk: str, api_url: str = DEFAULT_API_URL,
                key_env: str = "FIREWORKS_API_KEY", provider: str = "fireworks") -> dict:
    """Return {'bits': float, 'bytes': int, 'tokens': int} for one chunk."""
    body = json.dumps(
        {
            "model": f"accounts/fireworks/models/{model}" if provider == "fireworks" else model,
            "prompt": chunk,
            "max_tokens": 1,
            "echo": True,
            "logprobs": 1,
            "temperature": 0,
            "context_length_exceeded_behavior": "error",
        }
    ).encode()
    last_err = None
    for attempt in range(MAX_RETRIES):
        req = urllib.request.Request(
            api_url,
            data=body,
            headers={
                # --key-env NONE: local unauthenticated endpoint (vLLM via SSH tunnel)
                **({} if key_env == "NONE" else {"Authorization": f"Bearer {os.environ[key_env]}"}),
                "Content-Type": "application/json",
                "User-Agent": "pretrain-bpb/0.1",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                out = json.load(r)
            lp = out["choices"][0]["logprobs"]
            # Drop the single generated token at the end; skip prompt position 0
            # (its "logprob" is unconditioned and reported as 0.0).
            if lp.get("content"):  # chat-style echo (newer Fireworks deployments)
                entries = lp["content"][1:-1]
                scored = [(e["token"], e["logprob"]) for e in entries
                          if e.get("logprob") is not None]
            else:  # legacy completions format
                tokens = lp["tokens"][1:-1]
                logprobs = lp["token_logprobs"][1:-1]
                scored = [(t, l) for t, l in zip(tokens, logprobs) if l is not None]
            # Providers fail silently in two ways, both of which would report a
            # false near-zero BPB: no prompt logprobs at all (only the generated
            # token comes back), or placeholder 0.0 values for most prompt tokens.
            if not scored:
                raise RuntimeError(f"{model}: provider returned no prompt logprobs")
            if sum(value == 0.0 for _, value in scored) > 0.5 * len(scored):
                raise RuntimeError(
                    f"{model}: provider returned placeholder 0.0 prompt logprobs; "
                    "refusing to report false BPB=0"
                )
            bits = -sum(l for _, l in scored) / math.log(2)
            # Byte denominator from the raw text, NOT summed token strings: vLLM
            # surfaces the SentencePiece marker (3 bytes) for a space on some
            # tokenizers, inflating summed-token bytes ~1.35x. len(chunk) covers
            # the scored span minus token 0 (negligible, and tokenizer-agnostic).
            n_bytes = len(chunk.encode("utf-8"))
            return {"bits": bits, "bytes": n_bytes, "tokens": len(scored)}
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError,
                http.client.HTTPException, json.JSONDecodeError) as e:
            code = getattr(e, "code", None)
            if code is not None and code not in (429, 500, 502, 503, 504):
                detail = e.read().decode()[:200] if hasattr(e, "read") else str(e)
                raise RuntimeError(f"{model}: HTTP {code} {detail}") from e
            last_err = e
            time.sleep(min(2**attempt * 2, 30))
    raise RuntimeError(f"{model}: exhausted retries: {last_err}")


def score_slice(model: str, slice_path: Path, api_url: str = DEFAULT_API_URL,
                key_env: str = "FIREWORKS_API_KEY", provider: str = "fireworks",
                label: str | None = None) -> dict:
    slice_name = slice_path.stem
    out_path = RESULTS_DIR / f"{(label or model).replace('/', '--')}__{slice_name}.json"
    if out_path.exists():
        cached = json.loads(out_path.read_text())
        print(f"  cached: {model} x {slice_name} (BPB {cached['bpb']:.4f})")
        return cached

    docs = [json.loads(line) for line in slice_path.open()]
    chunks = [(di, c) for di, d in enumerate(docs) for c in chunk_document(d["text"])]
    print(f"  {model} x {slice_name}: {len(docs)} docs, {len(chunks)} chunks")

    # Accumulate per document so a CI can be bootstrapped over documents
    # (the independent sampling unit), not just a slice-level point estimate.
    per_doc: dict[int, dict] = {}
    failures = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(score_chunk, model, c, api_url, key_env, provider): di
                   for di, c in chunks}
        for n, fut in enumerate(as_completed(futures), 1):
            di = futures[fut]
            try:
                r = fut.result()
                acc = per_doc.setdefault(di, {"bits": 0.0, "bytes": 0, "tokens": 0})
                acc["bits"] += r["bits"]; acc["bytes"] += r["bytes"]; acc["tokens"] += r["tokens"]
            except RuntimeError as e:
                failures += 1
                print(f"    chunk failed: {e}", file=sys.stderr)
            if n % 50 == 0:
                print(f"    {n}/{len(chunks)} chunks")

    doc_list = [per_doc[i] for i in sorted(per_doc)]
    total_bits = sum(v["bits"] for v in doc_list)
    total_bytes = sum(v["bytes"] for v in doc_list)
    summary = {
        "model": label or model,
        "slice": slice_name,
        "bpb": total_bits / total_bytes,
        "total_bits": total_bits,
        "total_bytes": total_bytes,
        "total_tokens": sum(v["tokens"] for v in doc_list),
        "n_docs": len(doc_list),
        "per_doc": [{"bits": v["bits"], "bytes": v["bytes"]} for v in doc_list],
        "chunks_scored": len(chunks) - failures,
        "chunks_failed": failures,
        "provider": provider,
        "scored_at": time.strftime("%Y-%m-%d"),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"  done: {model} x {slice_name} BPB={summary['bpb']:.4f} "
          f"({failures} failed chunks)")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--slices", nargs="*", default=sorted(glob.glob("data/slices/*.jsonl")))
    ap.add_argument("--base-url", default=DEFAULT_API_URL,
                    help="OpenAI-compatible completions URL (e.g. an HF endpoint /v1/completions)")
    ap.add_argument("--key-env", default="FIREWORKS_API_KEY")
    ap.add_argument("--provider", default="fireworks",
                    help="'fireworks' prefixes model slugs; anything else passes model through")
    ap.add_argument("--label", default=None,
                    help="results label override (defaults to model name)")
    args = ap.parse_args()
    if not args.slices:
        sys.exit("no slice files found under data/slices/")

    summaries = []
    for slice_path in map(Path, args.slices):
        for model in args.models:
            summaries.append(score_slice(model, slice_path, args.base_url,
                                         args.key_env, args.provider, args.label))

    print(f"\n{'model':<18} {'slice':<26} {'BPB':>8} {'tokens':>10}")
    for s in sorted(summaries, key=lambda s: (s["slice"], s["bpb"])):
        print(f"{s['model']:<18} {s['slice']:<26} {s['bpb']:>8.4f} {s['total_tokens']:>10}")
    Path("results/bpb_summary.json").write_text(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
