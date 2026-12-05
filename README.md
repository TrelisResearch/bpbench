# BPBench

**BPBench** measures how well LLMs compress **fresh, provably human-written text** published
after each model's training cutoff — exact **bits-per-byte (BPB)**. A pre-trained LLM is a
compressor: the better it models language, the fewer bits it needs to encode text it has never
seen. The test text post-dates the models, so it cannot have been memorized.

Leaderboard and writeup: **https://research.trelis.com/bpbench**

**First published 24 July 2026 · Last updated 5 December 2026** ([changelog](#changelog))

This repo contains what is needed to replicate: the public slice builders, the exact-BPB
scorer, all three sampling estimators, the audit tooling, and (since 5 December 2026) our
November 2026 scores and charts. Some test slices are private/held-out to catch future
benchmark gaming; their scores are published under neutral labels (`private_prose`,
`private_code`) and their sources and builders are not.

## Update, 5 December 2026: can outsiders verify the labs' pretraining-loss curves?

OpenAI (22 Nov 2026) and Anthropic (4 Dec 2026) each published the trend in pretraining loss
for their own models, measured on their own held-out data. We scored open models on text
written in November 2026 to see what an outsider can check. Full write-up:
https://research.trelis.com/bpbench/#dec2026

![Same-size Qwen base models, Jan 2024 to Feb 2026, bits per byte by corpus](results/charts_2026-11/qwen_chain_by_corpus_no_gentoo.png)

| Finding | Numbers (measured 5 Dec 2026) |
|---|---|
| Progress depends on the corpus | Qwen 7–9B **base** models, Jan 2024 → Feb 2026: loss fell 4–9% on four prose corpora and 15–24% on six code corpora. No gain on parliamentary speech since Qwen2 (Jun 2024). |
| The served model is not the pretrained model | Instruct vs base of the same generation: +1% to +59% bits per byte, depending on generation and corpus. One base-model generation step moves prose loss by −1% to +7%. |
| The lead between current models depends on the corpus | Kimi K3 vs GLM-5.2: 12–15% lower on prose, 15–23% on code. Qwen4-Max vs GLM-5.2: 7–15% and 12–22%. |

![Lead over GLM-5.2 by corpus](results/charts_2026-11/lead_by_corpus_no_gentoo.png)

Caveats: one open model family; "same size" drifts from 7.6B to 9.7B parameters; the public
code repositories contain AI-assisted commits (under 1% to 92% carry an AI-assistance tag, a
lower bound); newer models have seen a more recent snapshot of these well-known repositories. Gentoo
package recipes were scored too and are left out of the headline figures because most of those
commits are one-line changes or near-copies of an earlier file (gains there are larger still);
the with-Gentoo charts are in `results/charts_2026-11/` alongside the others.

### Reproducing the November 2026 results

```bash
uv sync
W="--start 2026-11-10 --end 2026-12-03 --tag 2026-11"

# build the public corpora (prose: Hansard, Congress, arXiv; code: five repositories + Gentoo)
uv run data/hansard.py $W && uv run data/congressional.py $W && uv run data/prose_mixed.py $W
uv run data/code_repos.py $W && uv run data/code_commits.py $W

# score: provider APIs that return prompt logprobs (FIREWORKS_API_KEY / TOGETHER_API_KEY in .env) ...
uv run bpb/score.py --models <model> --slices data/slices/<corpus>_2026-11.jsonl
# ... or open weights served one at a time with vLLM on a rented GPU
uv run runpod/pod_v2.py --launch bpb-chain --gpu "NVIDIA A40"
uv run runpod/run_chain.py <ssh_host> <ssh_port>

# analysis and charts (these run as-is on the published results/)
uv run analysis/qwen_chain.py        # same-size chain, base vs instruct, size controls
uv run analysis/lead_by_corpus.py    # lead over an anchor model on every corpus
uv run analysis/make_charts_nov.py --exclude code_gentoo --suffix _no_gentoo
```

`results/raw/` holds one file per model × corpus (bits, bytes, per-document scores; per-document
data is withheld for the private corpora). `results/bpb_2026-11.json` is the same as one table.
The November slices themselves follow on the usual one-cycle delay. Rebuilding gives the scored
documents for every public corpus except VS Code, which was sampled before a builder fix
(exclusion of shallow-clone boundary commits) and so rebuilds to a different random sample of
the same window; `index` lines in a few diffs can differ by one character of hash abbreviation.

## Why BPB, not perplexity

Perplexity is per-token, so it's confounded by tokenizer choice. **Bits-per-byte** normalizes
by UTF-8 byte length, making models with different tokenizers comparable:

```
BPB = (sum of token cross-entropies in bits) / (UTF-8 bytes of the raw text)
```

Count bytes from the **raw text**, never from decoded token strings (SentencePiece markers
inflate them). Precedent: *Compression Represents Intelligence Linearly* (Huang et al., 2024).

BPB scores the *deployed checkpoint*; post-training tends to raise it. Read **tiers, not fine
rankings**.

## Layout

```
data/       congressional.py · hansard.py · make_manifest.py   (public prose builders, human by provenance)
            code_commits.py   — Gentoo commits (AI contributions banned by policy)
            code_repos.py     — mixed-authorship code: Linux, CPython, Rust, Transformers, VS Code
            prose_mixed.py    — mixed-authorship prose: arXiv abstracts
bpb/        score.py          — exact BPB via echo+logprobs (open weights / logprob APIs)
runpod/     pod_v2.py · run_chain.py — rent a GPU, serve open weights with vLLM, score through a tunnel
estimator/  sample_open.py    — completions + plain-chat sampled estimates (n=32, 3 pos/doc)
            sample_echo.py    — echo-chat estimate (explicit-quote protocol, min-16 rule)
            sample_closed.py  — chat estimate via OpenRouter w/ reasoning telemetry + cost cap
            leak_audit.py     — reasoning-rate + in-content leak audit per model/channel
            hf_score.py       — transformers teacher-forcing scorer (BOS-explicit; for models
                                vLLM mis-serves)
            tinker_inkling.py / tinker_inkling_estimate.py — Inkling via Tinker (see PROVIDERS.md)
analysis/   plot_channels.py · plot_echo_scatter.py · plot_outliers.py   (July 2026 estimator study)
            qwen_chain.py · lead_by_corpus.py · ai_trailer_split.py · anpi_vs_exact.py ·
            make_charts_nov.py                                          (December 2026 update)
results/    raw/ — exact scores per model × corpus, November 2026 text
            bpb_2026-11.json · qwen_chain_2026-11.json · lead_by_corpus_2026-11.json ·
            ai_trailer_share_2026-11.json · charts_2026-11/
PROVIDERS.md — the full method + QA rules (adherence bands, floor rule, telemetry, gotchas)
```

## The estimators, in one paragraph each

- **Completions**: resample the next token (n=32) on the raw string, no chat template; the
  match rate estimates the probability. Tracks true BPB on frontier models. Hard limit: a
  **6-bit floor** (an unseen word can only be scored as ~1/64), so the hard-word tail is
  invisible and weak models read better than they are.
- **Plain chat**: text in the user turn, ask for the next word. Doesn't work: the first
  assistant token carries reply-starting probability mass (+~2.7 bits/word measured
  token-exactly), and the bias is model-dependent (an RLHF fingerprint).
- **Echo chat**: append `Begin exactly with: "<last 8 words>"` and extract the word after the
  echo. Wording matters: quoting the exact string gets 92–100% compliance vs ~2% without.
  Restores the conditional (verified in logprobs); bias becomes near-uniform but the method
  remains noisy — we did not consider it reliable enough to place closed models.

Reasoning must be off AND verified (API telemetry); echo adherence measured per model; a
position counts only if ≥16/32 samples adhere. Full rules in `PROVIDERS.md`.

## Reproducing

```bash
uv sync

# build the public slices
uv run data/congressional.py && uv run data/hansard.py && uv run data/make_manifest.py

# exact BPB (needs FIREWORKS_API_KEY in .env)
uv run bpb/score.py

# sampled estimators (FIREWORKS_API_KEY / OPENROUTER_API_KEY)
uv run estimator/sample_open.py
uv run estimator/sample_echo.py
uv run estimator/sample_closed.py
```

API keys load from a local `.env`; none are committed.

## Changelog

- **5 December 2026** — December update: November 2026 corpora (builders for arXiv and five
  code repositories, date-window arguments on the existing builders), same-size Qwen
  base/instruct chain, lead-by-corpus analysis, scores and charts published under `results/`.
  Scorer now refuses to report a result when a provider returns no prompt logprobs or
  placeholder zeros (both previously produced a false BPB of 0), counts bytes from the raw
  text, and keeps per-document scores for bootstrap intervals. Removed the claim "Nothing
  memorized, nothing gamed". The July estimator outputs referred to in earlier versions of
  this README were never committed (`results/` was git-ignored); that line has been corrected.
- **5 December 2026, later the same day** — Review fixes. Corrected the stated range of
  AI-tagged commits (under 1% to 92%, was "4% to 92%"; the per-repository figures were already
  right). The AI-tag rule now matches tool identities rather than substrings; counts are
  unchanged. Builders refuse a new date window without `--tag`, the pod watchdog survives
  network errors, and the chain runner no longer reads a failed GPU query as a free GPU.
- **24 July 2026** — BPBench v1: leaderboard, estimator study, public slice builders.
