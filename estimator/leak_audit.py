"""Reasoning-leak audit: for each model/channel, sample RAW outputs at ~40 spread positions
and measure how often content starts with thinking/meta text instead of a continuation.
Leak markers are crude but effective: refusal/meta/CoT openers. Saves raw samples for eyeballing.

Covers Fireworks open models (comp+chat) and OpenRouter models (chat). Inkling: use the pilot
mode of estimator/tinker_inkling_estimate.py (prints raw samples) — same idea.

Usage: uv run estimator/leak_audit.py            # fireworks open set
       uv run estimator/leak_audit.py closed     # openrouter closed set (small cost)
Saves results/leak_audit/<model>__<channel>.json (rate + flagged + 40 raw samples)."""
import json, os, math, re, sys, random, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
load_dotenv()
OUT = "results/leak_audit"; os.makedirs(OUT, exist_ok=True)
SLICES = ["hansard_2026-07", "congressional_2026-07"]
import os as _os
if _os.environ.get("EXTRA_SLICE"):          # optionally add your own third slice
    SLICES.append(_os.environ["EXTRA_SLICE"])
SYS = "Continue the text. Output only the continuation itself — no preamble, no quotes, nothing else."
N_POS, N_SAMP = 40, 4   # 40 positions x 4 samples = 160 raw outputs per model/channel
R = random.Random(7)

LEAK = re.compile(r"^\s*(okay|ok,|alright|the user|we need|i need|let me|let's see|first,|hmm|"
                  r"looking at|the task|my task|i('| a)m asked|as an ai|i cannot|i can't|sure[,!]|"
                  r"here('s| is)|certainly|of course|<think|<\|)", re.I)

FW = ("https://api.fireworks.ai/inference/v1", os.environ["FIREWORKS_API_KEY"])
OR = ("https://openrouter.ai/api/v1", os.environ.get("OPENROUTER_API_KEY", ""))
if len(sys.argv) > 1 and sys.argv[1] == "closed":
    # PRODUCTION knobs, verified clean by knob_probe: enabled:false only where accepted;
    # effort:minimal for gemini/fable (their only clean knob — enabled:false 400s there,
    # and a silent fallback would run DEFAULT thinking).
    JOBS = [("openai/gpt-5.6-sol", "chat", OR, {"reasoning": {"enabled": False}}),
            ("google/gemini-3.6-flash", "chat", OR, {"reasoning": {"effort": "minimal"}}),
            ("anthropic/claude-fable-5", "chat", OR, {"reasoning": {"effort": "minimal"}}),
            ("poolside/laguna-s-2.1", "chat", OR, {"reasoning": {"enabled": False}}),
            ("poolside/laguna-xs-2.1", "chat", OR, {"reasoning": {"enabled": False}})]
else:
    OPEN = ["deepseek-v4-pro", "kimi-k2p6", "deepseek-v4-flash", "glm-5p2", "glm-5p1",
            "kimi-k2p7-code", "qwen3p7-plus"]
    JOBS = [(f"accounts/fireworks/models/{m}", ch, FW, ({"reasoning_effort": "none"} if ch == "chat" else {}))
            for m in OPEN for ch in ("comp", "chat")]


def post(base, key, path, body):
    for a in range(4):
        try:
            req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={
                "Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "x"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(2 ** a); continue
            for k in ("usage", "reasoning_effort", "reasoning"):
                if k in body:
                    body.pop(k); break
            else:
                return None
        except Exception:
            time.sleep(2 ** a); continue
    return None


def positions():
    out = []
    for slc in SLICES:
        docs = [json.loads(l) for l in open(f"data/slices/{slc}.jsonl")]
        for di, d in enumerate(docs):
            parts = [p for p in d["text"].split(" ") if p != ""]
            if len(parts) >= 50:
                i = max(15, int(len(parts) * 0.55))
                out.append((" ".join(parts[:i]) + " ", parts[i]))
    R.shuffle(out)
    return out[:N_POS]


PB = positions()
for mid, channel, (base, key), extra in JOBS:
    label = mid.split("/")[-1]
    fp = f"{OUT}/{label}__{channel}.json"
    if os.path.exists(fp):
        print(f"cached {label} {channel}"); continue

    def work(pw):
        prefix, word = pw
        if channel == "comp":
            o = post(base, key, "/completions", {"model": mid, "prompt": prefix, "max_tokens": 12,
                                                 "n": N_SAMP, "temperature": 1, **extra})
            texts = [c.get("text") or "" for c in (o or {}).get("choices", [])]
            return texts, 0, 0, (o or {}).get("usage", {})
        body = {"model": mid, "temperature": 1, "n": N_SAMP, "max_tokens": 12,
                "messages": [{"role": "system", "content": SYS},
                             {"role": "user", "content": prefix}], **extra}
        if "openrouter" in base:
            body["usage"] = {"include": True}
        o = post(base, key, "/chat/completions", body)
        chs = (o or {}).get("choices", [])
        texts = [c["message"].get("content") or "" for c in chs]
        # reasoning accounting: separate-field chars + usage reasoning_tokens
        rchars = sum(len(c["message"].get("reasoning") or c["message"].get("reasoning_content") or "")
                     for c in chs)
        u = (o or {}).get("usage", {}) or {}
        rtok = ((u.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0
        return texts, rchars, rtok, u

    calls = reason_calls = 0; rtok_total = rchar_total = ctok_total = 0
    allout = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for texts, rchars, rtok, u in pool.map(work, PB):
            if not texts:
                continue
            calls += 1
            allout += [t for t in texts if t.strip()]
            rchar_total += rchars; rtok_total += rtok
            ctok_total += (u or {}).get("completion_tokens", 0) or 0
            if rchars > 0 or rtok > 0:
                reason_calls += 1
    if not allout:
        print(f"{label:22s} {channel}: NO OUTPUT"); continue
    flagged = [t for t in allout if LEAK.match(t)]
    rate = len(flagged) / len(allout)
    json.dump({"model": label, "channel": channel, "n": len(allout), "leak_rate": rate,
               "calls": calls, "calls_with_reasoning": reason_calls,
               "reasoning_tokens_total": rtok_total, "reasoning_chars_total": rchar_total,
               "completion_tokens_total": ctok_total,
               "flagged": flagged[:20], "raw_sample": allout[:40]}, open(fp, "w"))
    print(f"{label:22s} {channel:4s}: leak_rate={rate:.1%}  reasoning: {reason_calls}/{calls} calls, "
          f"{rtok_total} rtok, {rchar_total} rchars  ctok={ctok_total}"
          + ("  <-- INSPECT" if (rate > 0.05 or reason_calls > 0) else ""), flush=True)
print("done — eyeball any model >5%, and skim raw_sample in results/leak_audit/*.json")
