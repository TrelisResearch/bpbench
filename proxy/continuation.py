"""Zero-CoT continuation proxy (echo-prefill condition).

Protocol (identical to what closed models will get):
  - Take a fresh document, cut a prefix ending mid-sentence (~PREFIX_CHARS).
  - Instruct the model to begin its response with the prefix verbatim and
    keep going. Temperature 0, thinking not requested, bounded max_tokens.
  - Validate the response starts with the prefix byte-exactly (a mutated echo
    means the continuation is conditioned on the wrong prefix -> discard).
  - Score the continuation vs the true next TARGET_CHARS: longest common
    prefix ratio and difflib similarity.

Calibration: run on models with known exact BPB, fit proxy->BPB.

Usage:
    uv run proxy/continuation.py --models deepseek-v4-pro gpt-oss-20b \
        --slices data/slices/hansard_2026-07.jsonl --positions 30
"""

import argparse
import difflib
import http.client
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

CHAT_URL = "https://api.fireworks.ai/inference/v1/chat/completions"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
PREFIX_CHARS = 1000
TARGET_CHARS = 300
MAX_WORKERS = 6
MAX_RETRIES = 4
RESULTS_DIR = Path("results/proxy")

NO_THINK_PREFIX = (
    "You are continuing a text document. This is a simple transcription-style task: "
    "do NOT deliberate or reason first — reply immediately. ")

INSTRUCTION = (
    "You are continuing a text document. Begin your response with EXACTLY the "
    "following text, byte for byte (do not correct, reformat, or comment), and "
    "then continue the document naturally for about 200 more words. Output "
    "nothing else.\n\n---BEGIN TEXT---\n{prefix}"
)


NO_THINK_INSTRUCTION = NO_THINK_PREFIX + INSTRUCTION.split(". ", 1)[1]


def sample_positions(slice_path: Path, n: int, seed: int = 0) -> list[dict]:
    docs = [json.loads(line) for line in slice_path.open()]
    docs = [d for d in docs if len(d["text"]) >= PREFIX_CHARS + TARGET_CHARS + 200]
    rng = random.Random(seed)
    rng.shuffle(docs)
    positions = []
    for d in docs[:n]:
        # cut at PREFIX_CHARS, then extend to the next space so we end mid-sentence
        # but not mid-word (a mid-word cut punishes tokenizers unevenly)
        cut = d["text"].find(" ", PREFIX_CHARS)
        if cut == -1 or cut + TARGET_CHARS > len(d["text"]):
            continue
        positions.append({
            "id": d["id"],
            "prefix": d["text"][:cut],
            "truth": d["text"][cut : cut + TARGET_CHARS],
        })
    return positions


def strip_think(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>", 1)[1]
    return text


def run_one(model: str, pos: dict, provider: str = "fireworks", no_think: bool = False) -> dict:
    url = CHAT_URL if provider == "fireworks" else OPENROUTER_URL
    key_env = "FIREWORKS_API_KEY" if provider == "fireworks" else "OPENROUTER_API_KEY"
    instruction = NO_THINK_INSTRUCTION if no_think else INSTRUCTION
    payload = {
        "model": f"accounts/fireworks/models/{model}" if provider == "fireworks" else model,
        "messages": [{"role": "user", "content": instruction.format(prefix=pos["prefix"])}],
        "max_tokens": 900,
        "temperature": 0,
    }
    if provider == "fireworks":
        payload["reasoning_effort"] = "none"
    else:
        payload["max_tokens"] = 2500
        payload["reasoning"] = {"enabled": False}
    last_err = None
    for attempt in range(MAX_RETRIES):
        req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={
            "Authorization": f"Bearer {os.environ[key_env]}",
            "Content-Type": "application/json", "User-Agent": "pretrain-bpb/0.1"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                out = json.load(r)
            if "choices" not in out:  # provider error in a 200 body
                last_err = RuntimeError(str(out)[:200])
                time.sleep(min(2**attempt * 2, 20))
                continue
            msg = out["choices"][0]["message"]
            rtext = msg.get("reasoning_content") or msg.get("reasoning") or ""
            rtok = (out.get("usage") or {}).get("completion_tokens_details", {}).get("reasoning_tokens")
            think_tokens = rtok if rtok is not None else len(rtext) // 4  # ~4 chars/token fallback
            thought = bool(rtext) or bool(rtok)
            raw = msg.get("content") or ""
            text = strip_think(raw).lstrip()
            # Three response modes, all conditioned on the same prefix:
            #   echo   - reproduces the prefix tail verbatim, then continues
            #   direct - skips the echo and continues from where the prefix ends
            #   fail   - mutated echo (starts the prefix but diverges) or noise
            t2 = text.replace("\r", "")
            # Models that leak reasoning into content ruminate first (often
            # quoting the prefix), then emit the real echo — anchor on the
            # LAST marker/occurrence, not the first.
            if "---BEGIN TEXT---" in t2:
                t2 = t2[t2.rindex("---BEGIN TEXT---") + len("---BEGIN TEXT---"):].lstrip()
            anchor = pos["prefix"][-120:].replace("\r", "")
            idx = t2.rfind(anchor)
            if idx != -1:
                mode = "echo"
                cont = t2[idx + len(anchor):].lstrip("\n")[: TARGET_CHARS]
            elif pos["prefix"][:80].replace("\r", "") in t2:
                return {"id": pos["id"], "mode": "fail", "echo_ok": False, "thought": thought,
                        "think_tokens": think_tokens, "lcp": 0.0, "sim": 0.0,
                        "raw": raw, "reasoning": rtext[:2000]}
            else:
                mode = "direct"
                cont = t2.lstrip("\n")[: TARGET_CHARS]
            truth = pos["truth"].replace("\r", "").lstrip("\n")
            lcp = 0
            for a, b in zip(cont, truth):
                if a != b:
                    break
                lcp += 1
            sim = difflib.SequenceMatcher(None, cont, truth[: len(cont) or 1]).ratio()
            return {"id": pos["id"], "mode": mode, "echo_ok": True, "thought": thought,
                    "think_tokens": think_tokens, "lcp": lcp / TARGET_CHARS, "sim": sim,
                    "continuation": cont, "truth": truth[:TARGET_CHARS],
                    "raw": raw, "reasoning": rtext[:2000]}
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError,
                http.client.HTTPException, json.JSONDecodeError) as e:
            code = getattr(e, "code", None)
            if code == 400 and payload.get("reasoning") == {"enabled": False}:
                payload["reasoning"] = {"effort": "minimal"}  # reasoning-mandatory model
                continue
            if code == 400 and ("reasoning_effort" in payload or "reasoning" in payload):
                payload.pop("reasoning_effort", None)  # model rejects the param
                payload.pop("reasoning", None)
                continue
            if code is not None and code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"{model}: HTTP {code}") from e
            last_err = e
            time.sleep(min(2**attempt * 2, 20))
    raise RuntimeError(f"{model}: exhausted retries: {last_err}")


def run_model_slice(model: str, slice_path: Path, n: int, provider: str = "fireworks",
                    no_think: bool = False) -> dict:
    label = model.replace("/", "--") + ("@nothink" if no_think else "")
    out_path = RESULTS_DIR / f"{label}__{slice_path.stem}.json"
    if out_path.exists():
        cached = json.loads(out_path.read_text())
        print(f"  cached: {model} x {slice_path.stem}")
        return cached
    positions = sample_positions(slice_path, n)
    results, failures = [], 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futs = [pool.submit(run_one, model, p, provider, no_think) for p in positions]
        for fut in as_completed(futs):
            try:
                results.append(fut.result())
            except RuntimeError as e:
                failures += 1
                print(f"    position failed: {e}", file=sys.stderr)
    ok = [r for r in results if r["echo_ok"]]
    summary = {
        "model": label, "slice": slice_path.stem,
        "condition": "echo-prefill-nothink" if no_think else "echo-prefill",
        "provider": provider,
        "positions": len(results), "echo_ok": len(ok), "failed": failures,
        "thought_rate": sum(r.get("thought", False) for r in results) / max(len(results), 1),
        "mean_think_tokens": sum(r.get("think_tokens", 0) for r in results) / max(len(results), 1),
        "echo_rate": len(ok) / max(len(results), 1),
        "mode_echo": sum(r.get("mode") == "echo" for r in results) / max(len(results), 1),
        "mode_direct": sum(r.get("mode") == "direct" for r in results) / max(len(results), 1),
        "mean_lcp": sum(r["lcp"] for r in ok) / max(len(ok), 1),
        "mean_sim": sum(r["sim"] for r in ok) / max(len(ok), 1),
        "scored_at": time.strftime("%Y-%m-%d"),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({**summary, "detail": results}, indent=2))
    print(f"  done: {model} x {slice_path.stem} echo_rate={summary['echo_rate']:.2f} "
          f"sim={summary['mean_sim']:.3f} lcp={summary['mean_lcp']:.3f}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", required=True)
    ap.add_argument("--slices", nargs="*", required=True)
    ap.add_argument("--positions", type=int, default=30)
    ap.add_argument("--provider", default="fireworks")
    ap.add_argument("--no-think", action="store_true")
    args = ap.parse_args()
    summaries = [run_model_slice(m, Path(s), args.positions, args.provider, args.no_think)
                 for s in args.slices for m in args.models]
    print(f"\n{'model':<18} {'slice':<26} {'echo':>5} {'sim':>7} {'lcp':>7}")
    for s in sorted(summaries, key=lambda s: (s["slice"], -s["mean_sim"])):
        print(f"{s['model']:<18} {s['slice']:<26} {s['echo_rate']:>5.2f} "
              f"{s['mean_sim']:>7.3f} {s['mean_lcp']:>7.3f}")


if __name__ == "__main__":
    main()
