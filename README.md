# pretrain-bpb (public)

How we estimate the **pretraining quality of frontier models** on
contamination-free, post-cutoff **prose** — exact bits-per-byte (BPB) for
open-weight models, and a logprob-free proxy for closed ones — plus the builders
for the public data slices. (A code axis was attempted and **parked** — clean
fresh code is Western-systems-biased; see [DATASETS.md](DATASETS.md).)

Results and writeup: **https://research.trelis.com/fresh-bpb**

This repo is the method + public data builders only. It does not include the
private held-out slices or per-run result dumps.

## Why BPB, not perplexity

Perplexity is per-token, so it's confounded by tokenizer choice. **Bits-per-byte**
normalizes by UTF-8 byte length, making models with different tokenizers comparable:

```
BPB = (sum of token cross-entropies in bits) / (UTF-8 bytes of text)
```

Precedent: *Compression Represents Intelligence Linearly* (Huang et al., 2024) —
BPB on fresh data tracks downstream benchmark performance roughly linearly.

BPB is a **loose** proxy: it scores the *deployed checkpoint*, and post-training
shifts it (e.g. Llama-3-8B base 0.624 → instruct 0.712 on fresh Hansard, +0.09 —
larger than the whole frontier spread). So we report **tiers, not fine rankings**.

## Two tiers

- **Open weights** — exact BPB via a completions endpoint with `echo=true` +
  `logprobs` (teacher-forcing through the API; input-token pricing only). Use one
  provider per study and record it — served quantization shifts BPB. `bpb/score.py`.
- **Closed API** (no prompt logprobs — Anthropic exposes none, OpenAI only for
  generated tokens, reasoning models block them) — a logprob-free **verbprob**
  proxy: give the model fresh text that stops mid-sentence and **ask it for its own
  probability distribution over the next word** (blind — it never sees the true
  word — with reasoning allowed). Score the probability it assigns to the word the
  human actually wrote → verbalized surprisal. Calibrated against exact BPB on the
  open models where we hold both, this tracks BPB at **Spearman ≈ +0.91** (clean
  like-scale set). `proxy/verbprob_calibrate.py` (open calibration),
  `proxy/verbprob_place.py` (place closed models), `proxy/verbprob_plot.py`.

  Notes: exclude **small models** (they under-report confidence, inflating
  surprisal) and heavily-**synthetic** models like GPT-OSS (they sit off the line)
  from the fit; compare on a like scale. The proxy is a **tier** placement, not a
  fine ranking. The earlier continuation-similarity proxy (`proxy/continuation.py`)
  is kept for reference but superseded (verbprob tracks BPB far better).

## Contamination-free data

Two problems: *leakage* (seen in training — solved by post-cutoff windows) and
*synthetic pollution* (fresh text that was itself AI-written). We address both by
**provenance, not detection** — sources whose generating process is human by
construction. Headline prose slices: US Congressional Record and UK Hansard. A
Gentoo-commits code slice (`code_commits.py`) is included for reproducibility but
**parked** from the headline analysis (selection bias). Details: [DATASETS.md](DATASETS.md).

## Layout

```
data/       congressional.py · hansard.py · code_commits.py · make_manifest.py
bpb/        score.py               — exact BPB via echo+logprobs (open weights)
proxy/      verbprob_calibrate.py   — ask-the-model next-word probs, calibrate vs BPB
            verbprob_place.py       — place closed models on the calibration
            verbprob_plot.py        — calibration plot with CIs
            continuation.py         — legacy continuation-similarity proxy (superseded)
```

Built slices go to `data/slices/`; run outputs are git-ignored.

## Reproducing

```bash
uv sync   # includes: pip install tinker  (optional, for logprob-exposing APIs)

# build public slices
uv run data/congressional.py && uv run data/hansard.py && uv run data/make_manifest.py

# exact BPB (open models) — needs FIREWORKS_API_KEY in .env
uv run bpb/score.py

# verbprob calibration on open weights (needs FIREWORKS_API_KEY + OPENROUTER_API_KEY)
uv run proxy/verbprob_calibrate.py
uv run proxy/verbprob_plot.py

# place closed models on the calibration (OPENROUTER_API_KEY)
uv run proxy/verbprob_place.py hansard_2026-07
```

API keys are read from a local `.env`; none are committed.
