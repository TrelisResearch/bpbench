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
note that transcripts get light human copy-editing. The code slice skews toward
ebuild/shell/systems code and is smaller in volume than the text slices.

For code, provenance means an explicit AI-contribution ban — post-hoc detection
of AI code does not generalize (ICSE 2025). Gentoo's ban is our public anchor.

## Held-out canary slices

Alongside the public slices, the study scores a small number of **undisclosed**
held-out slices from other human-by-construction sources. Their scores may be
reported, but the sources are not named and their builders are not in this
repo. They act as canaries: a model whose gap between disclosed and undisclosed
domains widens across releases is flagging domain gaming of the public sources.
We advertise that canaries exist; we never name them.

## Positioning

No existing freshness benchmark handles AI-generation contamination of the
*source pool* — LiveBench / LiveCodeBench / FreshQA only address training-data
leakage, and the compression-intelligence work (arXiv:2404.09937) doesn't
discuss it. That is the gap this project fills.
