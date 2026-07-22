# BPBench (public)

**BPBench** measures the **pretraining quality of LLMs** by how well they compress
**fresh, provably human-written, post-cutoff text** — exact **bits-per-byte (BPB)**.
An LLM is a compressor: the better it models language, the fewer bits it needs to
encode text it has never seen. This repo holds the method (the BPB scorer) and the
builders for the public data slices.

Leaderboard and writeup: **https://research.trelis.com/fresh-bpb**

Method + public data builders only — no private held-out slices, no per-run result dumps.

## Why BPB, not perplexity

Perplexity is per-token, so it's confounded by tokenizer choice. **Bits-per-byte**
normalizes by UTF-8 byte length, making models with different tokenizers comparable:

```
BPB = (sum of token cross-entropies in bits) / (UTF-8 bytes of text)
```

Precedent: *Compression Represents Intelligence Linearly* (Huang et al., 2024) —
BPB on fresh data tracks downstream benchmark performance roughly linearly.

BPB is a **loose** measure: it scores the *deployed checkpoint*, and post-training
shifts it (e.g. Llama-3-8B base 0.624 → instruct 0.712 on fresh Hansard, +0.09 —
larger than the whole frontier spread). So we report **tiers, not fine rankings**.

## What BPBench can (and can't) measure

- **Open weights + logprob-exposing APIs** — **exact** BPB via a completions endpoint
  with `echo=true` + `logprobs` (teacher-forcing through the API; input-token pricing
  only). Use one provider per study and record it — served quantization shifts BPB.
  `bpb/score.py`.
- **Closed models** (Anthropic exposes no logprobs, OpenAI only for generated tokens,
  reasoning models block them) — **out of scope, and that's a finding.** Exact BPB
  needs the per-token probabilities they don't return. We explored logprob-free
  estimators (sampling the model; asking it for its own next-word distribution) and
  found they **fall short**: what you observe is the API's sampling distribution, not
  the model's true one — biased high by a model-dependent amount that no single setting
  corrects. Written up as a negative result; the estimator code is not shipped here.

## Contamination-free data

Two problems: *leakage* (seen in training — solved by post-cutoff windows) and
*synthetic pollution* (fresh text that was itself AI-written). We address both by
**provenance, not detection** — sources whose generating process is human by
construction. Headline prose slices: US Congressional Record and UK Hansard. A
Gentoo-commits code slice (`code_commits.py`) is included for reproducibility but
**parked** from the headline analysis (selection bias). Details: [DATASETS.md](DATASETS.md).

## Layout

```
data/   congressional.py · hansard.py · code_commits.py · make_manifest.py
bpb/    score.py   — exact BPB via echo+logprobs (open weights + logprob-exposing APIs)
```

Built slices go to `data/slices/`; run outputs are git-ignored.

## Reproducing

```bash
uv sync

# build public slices
uv run data/congressional.py && uv run data/hansard.py && uv run data/make_manifest.py

# exact BPB — needs FIREWORKS_API_KEY in .env
uv run bpb/score.py
```

API keys are read from a local `.env`; none are committed.
