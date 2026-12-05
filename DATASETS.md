# Data sources

**Principle: prove human authorship by provenance, not detection.** AI-text
detectors are unreliable, and for BPB they are statistically poisonous —
detectors score text by likelihood under a language model, so filtering to
"detector says human" selects text models find surprising, mechanically
inflating BPB unevenly across models. We choose sources whose *generating
process* is human by construction.

Freshness: each slice is a dated window and is only valid for models whose
training cutoff predates the window start. The collection date is recorded on
every document. Public slices are released on a one-cycle delay, so results
reproduce without the eval set becoming a live target.

## Public slices (builders in this repo)

| Label | Source | Access / license | Why clean | Builder |
|---|---|---|---|---|
| `congressional` | US Congressional Record | GovInfo bulk (public domain) | Verbatim transcription of live human speech | `data/congressional.py` |
| `hansard` | UK Hansard | Open Parliament Licence v3 | Same | `data/hansard.py` |
| `code_gentoo` | Gentoo commits | GitHub (repo licensing) | Full AI-contribution ban (council 6-0, Apr 2024), in force | `data/code_commits.py` |

Speech is the register most resistant to human prose drifting toward LLM style;
note that transcripts get light human copy-editing.

**Code is currently parked (experimental).** Proving code is human-written needs
provenance — post-hoc AI-code detection does not generalize (ICSE 2025) — but the
only projects with enforceable AI-contribution bans are Western systems repos
(Gentoo, NetBSD; QEMU relaxed its ban mid-2026). That is a selection bias we
cannot filter away (clean fresh code is disproportionately Western systems C), and
the available fresh diffs skew to trivial edits (version bumps, one-line fixes)
that compress formulaically. We keep the `code_gentoo` builder and dataset for
reproducibility but do **not** report code in the headline analysis until a
cleaner, less biased source exists.

## November 2026 corpora (added 5 December 2026)

For the December 2026 update every corpus was rebuilt on a new window, 10 November to
3 December 2026 (tag `2026-11`), after the release of every model scored. The three builders
above take `--start/--end/--tag`. Hansard's November slice ends on 19 November because the
API rate-limited the builder after that date.

Five further public corpora were added to test how much a model-vs-model gap depends on the
text. They are **not** human by provenance and are never used for the leaderboard:

| Label | Source | Sampling | Builder |
|---|---|---|---|
| `arxiv` | arXiv abstracts, first versions, 12 categories | all in window, shuffled, 1 MB | `data/prose_mixed.py` |
| `code_linux` | torvalds/linux | random non-merge, non-bot commits in window, 1 MB | `data/code_repos.py` |
| `code_cpython` | python/cpython | same | same |
| `code_rust` | rust-lang/rust | same | same |
| `code_transformers` | huggingface/transformers | same | same |
| `code_vscode` | microsoft/vscode | same | same |

Each code document is a commit message plus its diff, with the same filters as the Gentoo
builder. `ai_trailer` on each document records whether the commit message carries an explicit
AI-assistance tag (Assisted-by, or Co-authored-by an AI tool). In the November slices that
share is 4% (Linux), under 1% (Rust), 14% (CPython), 26% (Transformers) and 92% (VS Code).
It is a lower bound: no tag does not mean human-written.

Gentoo (`code_gentoo`) was scored on the November window as well but is excluded from the
headline figures: of 451 sampled commits, 190 are one-line "stabilize" keyword changes and
most of the rest add a new version of an existing package recipe, a near-copy of a file the
models have already seen.

## Private slices

Alongside the public slices, the study scores a small number of **private**
slices from other human-by-construction sources. Their scores may be reported,
but the sources are not named and their builders are not in this repo. They
guard against benchmark gaming: a model whose gap between the public and
private slices widens across releases is a signal the public sources are being
gamed.

## Positioning

No existing freshness benchmark handles AI-generation contamination of the
*source pool* — LiveBench / LiveCodeBench / FreshQA only address training-data
leakage, and the compression-intelligence work (arXiv:2404.09937) doesn't
discuss it. That is the gap this project fills.
