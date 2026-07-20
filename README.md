# pretrain-bpb (public)

How we estimate the **pretraining quality of frontier models** with zero-CoT
tests — bits-per-byte (BPB) on contamination-free, post-cutoff **prose** —
plus the builders for the public data slices. (A code axis was attempted and
**parked** — clean fresh code is Western-systems-biased; see [DATASETS.md](DATASETS.md).)

Results and writeup: **https://research.trelis.com/fresh-bpb**

This repo is the method + public data builders only. It does not include
the private held-out slices or per-run result dumps.

## Why BPB, not perplexity

Perplexity is per-token, so it's confounded by tokenizer choice. **Bits-per-byte**
normalizes by UTF-8 byte length, making models with different tokenizers
comparable:

```
BPB = (sum of token cross-entropies in bits) / (UTF-8 bytes of text)
```

Precedent: *Compression Represents Intelligence Linearly* (Huang et al., 2024) —
BPB on fresh data tracks downstream benchmark performance roughly linearly.

## Two tiers

- **Open weights** — exact BPB via a completions endpoint with `echo=true` +
  `logprobs` (teacher-forcing through the API; input-token pricing only). Use
  one provider per study and record it — served quantization shifts BPB.
  `bpb/score.py`.
- **Closed API** (no prompt logprobs) — a zero-CoT **proxy**: echo-prefill
  greedy continuation at temperature 0, scored against the true continuation by
  longest-common-prefix / similarity, with thinking disabled and residual CoT +
  empty-response shares measured per run. `proxy/continuation.py`. Calibrated
  to exact BPB on the open models, where we have both. `analysis/calibrate.py`.

## Contamination-free data

Two problems: *leakage* (seen in training — solved by post-cutoff windows) and
*synthetic pollution* (fresh text that was itself AI-written). We address both
by **provenance, not detection** — sources whose generating process is human by
construction. Headline prose slices: US Congressional Record and UK Hansard. A
Gentoo-commits code slice (`code_commits.py`) is included for reproducibility but
**parked** from the headline analysis (selection bias). Details:
[DATASETS.md](DATASETS.md).

## Layout

```
data/       congressional.py · hansard.py · code_commits.py · make_manifest.py
bpb/        score.py    — exact BPB via echo+logprobs
proxy/      continuation.py — zero-CoT continuation proxy
analysis/   calibrate.py — fit proxy -> BPB, place closed models
```

Built slices go to `data/slices/`; run outputs to `results/` — both git-ignored.

## Reproducing

```bash
uv sync

# build public slices
uv run data/congressional.py
uv run data/hansard.py
uv run data/code_commits.py
uv run data/make_manifest.py

# exact BPB (open models) — needs FIREWORKS_API_KEY in .env
uv run bpb/score.py

# zero-CoT proxy (open models to calibrate + any closed models)
uv run proxy/continuation.py --models deepseek-v4-pro gpt-oss-20b \
    --slices data/slices/hansard_2026-07.jsonl --positions 300

# fit proxy -> BPB and place closed models
uv run analysis/calibrate.py
```

API keys are read from a local `.env`; none are committed.
