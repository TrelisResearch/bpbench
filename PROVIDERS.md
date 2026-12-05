# Provider paths — how we measure each model

BPBench needs, per model, either **true BPB** (exact, from token logprobs) or a **sampled-BPB
estimate** (when logprobs aren't available). Which path a model takes depends purely on what its
host exposes. This file documents each path and which script runs it. All scripts read keys from
`.env` and follow the repo conventions (`uv run …`).

## The estimator design (uniform across all providers)

When we can't get exact BPB we *estimate* it by sampling continuations and scoring how often the
model reproduces the true next word (`p̂ = match-fraction`, `bits = -log2 p̂`). The design is the
same everywhere so open and closed are comparable:

- **Corpuses:** the 3 prose slices (Hansard + Congress + private), **all documents**.
- **Positions:** **K = 3** per doc, evenly spaced (fracs 0.30/0.55/0.80).
- **Samples:** **n = 32** per position, temperature 1, no reasoning.
- **Aggregate:** per-slice ratio Σbits/Σbytes, then **macro-average** the 3 slices (matches the
  leaderboard) → directly comparable to true BPB.
- **CI:** bootstrap over **documents** (same unit as the true-BPB CI).

Three channels, NOT interchangeable — report which one produced any estimate:
- **completions** (raw prefix): tracks true BPB on frontier models (±0.03); floor-clips weak
  models (saturates above ~0.75 true).
- **plain chat**: model-dependent bias −0.01…−0.19 (RLHF fingerprint) — unusable for placement;
  kept only as a finding.
- **echo chat** (full context + `Begin exactly with: "<last 8 words>"`, extract the word after
  the anchor): the placement channel. Near-uniform offset ≈ −0.15 within the frontier cluster;
  compressed slope (~0.4) toward the weak end. Tier placement, never within-cluster ranking.

### QA rules (each traces to a measured failure; do not relax silently)
1. **Reasoning off + telemetry on.** Verify the knob per model (some 400 on `enabled:false` —
   use their lowest accepted effort; never silently drop the param: the fallback runs DEFAULT
   thinking). Log reasoning tokens/chars per run; >0 ⇒ fix, annotate, or drop (Fable: ~27%
   residual at minimal ⇒ asterisk).
2. **Locked prompts.** The SYS strings in the estimator scripts are frozen; changing a word
   forks comparability with every prior run.
3. **Sampling floor discipline.** p̂ floor = 1/(2n) depends on n ⇒ **n=32 everywhere**, and a
   position only counts if ≥16 adherent samples (else its floor differs → mechanical bias; this
   was worth 0.185 bits/byte on GLM-5.1 before the rule).
4. **Anchor tokenization.** Normalize anchor and output with the SAME whitespace-split
   (`anchor_str.split()`), never `prefix.split(" ")` — hard-wrapped docs (Congress) otherwise
   never match and get silently dropped.
5. **Adherence three-band policy** (threshold derived from measured selection bias ≈ 0.15
   bits/byte per unit non-adherence — GLM-5.1 calibration — against our ±0.03–0.05 placement CI):
   **≥90% clean** · **75–90% marginal** — keep, square marker, add one-sided upward error
   0.15×(1−adh) (non-adherence selects away easy positions → biases the estimate up) ·
   **<75% excluded** from the fit, greyed. Always report adherence + coverage per model.
6. **No concurrent samplers on one provider** (rate-limit 429s return empty → positions score
   as zero-adherent → silent corruption). One Fireworks job, one OpenRouter job at a time;
   bracket-guard queue greps (`pgrep -f "[x]script"`), or the wrapper matches itself.
7. **Caches are only valid if written by current code** — after any scorer fix, delete that
   scorer's outputs and check no old process is still writing (a queued wrapper holds pre-fix
   code in memory).
8. **Position sampling**: all docs, K=3 evenly-spaced fracs (.30/.55/.80) — full-corpus
   representativeness; never a doc subsample (5-doc pilots overstated noise and skewed hard).

## Adding a new model — the order of operations

1. **OpenRouter adherence canary FIRST** (cheap gatekeeper, ~cents): echo protocol on ~25
   positions × 4 samples with reasoning telemetry (`tmp/midmodel_canary.py` pattern). Below
   ~75% adherence → model is out; nothing else is spent. (Killed qwen3.6-35b-a3b at 34% and
   gemma-4-26b at 73% for ~50¢ before any infra.)
2. Pass → **chat-side estimator via OpenRouter** (echo channel; plain-chat optional).
3. **Check Fireworks serverless** (one free call: completions + echo + logprobs). If served,
   true BPB + completions estimator are pure API — no pod.
4. **Pod only as last resort**, and only for the completions-side (true BPB + completions
   estimate), following §2's procedure.

## 1. Fireworks — the workhorse (works in-repo)

Open-weight frontier models served with a `/v1/completions` endpoint.
- **True BPB:** `echo=true` + `logprobs` teacher-forces every prompt token in one pass.
  `bpb/score.py` (leaderboard) — full docs, all 3 slices.
- **Sampled estimate:** `estimator/sample_open.py` — chat **and** completions sampling for the
  open models, the design above. (`n` chunked to ≤16 per call; some models cap `n` at 16.)
- Models: DeepSeek-V4-Pro/Flash, Kimi-K2.6/K2.7-Code, GLM-5.1/5.2, Qwen3.7-Plus, MiniMax-M2.7,
  Nemotron (NVFP4). One provider per measurement; record served precision.

## 2. RunPod + vLLM — open weights NOT on serverless — SINGLE SOURCE OF TRUTH for RunPod

For open models no serverless host exposes with logprobs (e.g. Poolside Laguna, Gemma variants).
One pod serves **both endpoints**: `/v1/completions` (true BPB via echo+logprobs; completions-
channel sampling) and `/v1/chat/completions` (chat-channel sampling, model's own template).

> **Update 5 December 2026.** RunPod's REST API moved: `rest.runpod.io/v1` no longer resolves;
> use `https://api.runpod.io/v2` (different schema; see `runpod/pod_v2.py`, which also replaces
> the manual host-driver check below with `minCudaVersion`). `runpod/run_chain.py` now automates
> steps 3–9 for a list of models. New gotchas it handles: set `VLLM_USE_FLASHINFER_SAMPLER=0`
> (the sampler's JIT build fails on the stock pytorch image); a vLLM started in the background
> ignores SIGINT, so fall back to SIGTERM after a full load; Hugging Face keeps weights in a
> shared `hub/blobs` store, so removing one `models--<id>` directory frees nothing — clear the
> whole hub directory between models or the disk fills.

**Working procedure** (each step burned us once — don't improvise):
0. **Check the host driver FIRST**: `nvidia-smi | grep "CUDA Version"` right after SSH works.
   Modern vLLM pulls torch built for CUDA 13.0 — a 12.8-driver host dies with "NVIDIA driver
   too old" before downloading anything (hit 2026-07-23). If the driver is old, terminate and
   relaunch to draw a newer host — cheaper than fighting the torch/CUDA wheel matrix.
1. **Launch idle** via REST (`tmp/launch_laguna.py` is the template: 4×H100 SECURE, 600 GB disk,
   `ports: ["22/tcp"]`, **no `dockerStartCmd`** — overriding it kills sshd). ~$12/hr.
2. **Arm the teardown backstop immediately**: `uv run tmp/monitor_laguna.py <pod_id> 14400 &`
   (terminates on pod-gone or hard timeout). On-pod self-terminate can 403 — never rely on it.
3. Get IP/port from `--details <pod_id>` (`publicIp`, `portMappings["22"]`).
   SSH: `ssh -o BatchMode=yes -o StrictHostKeyChecking=no root@<ip> -p <port>` (no `-tt`).
4. **scp secrets before serving**: generate `pod_secrets.sh` from `.env` (HF_TOKEN +
   `HF_HUB_ENABLE_HF_TRANSFER=1`) — launch-env vars don't reach SSH shells. Unauthenticated HF
   downloads stall/regress on big models.
5. `pip install "vllm>=0.21.0" hf_transfer` — fine **once step 0 passed** (torch cu130 needs a
   13.0 driver). Too-old vLLM mis-serves new arches (gemma-4 gave BPB ~2.0), so don't pin
   ancient either; Laguna needs >=0.21.
6. Serve detached, sourcing secrets in the SAME shell:
   `setsid bash -c 'source /root/pod_secrets.sh; vllm serve <hf_id> --served-model-name <name>
   --port 8000 --tensor-parallel-size 4 --max-model-len 8192 --gpu-memory-utilization 0.90
   --enforce-eager > /root/vllm.log 2>&1' &`
   — `--enforce-eager` avoids the cudagraph illegal-memory crash on new arches (hit with Laguna).
7. **NEVER interrupt vLLM mid-download**: workers wedge in unkillable D-state holding all GPUs
   (SIGINT/TERM/KILL all fail; `[Not Found]` holders) → only fix is terminate + relaunch the pod.
   Poll `/health` (200 = ready); check download progress via `du -sh /root/.cache/huggingface`.
8. Score **locally through an SSH tunnel** so private-slice text stays on this machine:
   `ssh -N -L 8000:localhost:8000 root@<ip> -p <port> &` then
   `uv run estimator/score_vllm_endpoint.py <served_name> <label>` (true BPB) and the estimator
   scripts pointed at `http://localhost:8000/v1`.
9. Model swap on a live pod: `pkill -INT -f '[v]llm'` (SIGINT only, and only after it fully
   loaded), confirm `nvidia-smi` shows 0 MiB, serve the next model.
10. **Terminate + verify**: kill via API, then `--status` must show no fresh-bpb pod RUNNING.

More background/history: `runpod/README.md`. Sizing: ~33B → 1–2×H100; ~118B MoE bf16 → 4×H100.
Byte denominator: count from **raw text**, never decoded token strings (SentencePiece ▁ inflates).

**State**: Laguna S/XS **true BPB done here** (all 3 slices, per-doc saved). Laguna
**completions-channel estimator NOT done** — needs a pod session (OpenRouter's Laguna
"completions" is fake-raw: injects a chat template + reasoning). Chat estimator done via
OpenRouter; a pod session should also cross-check chat pod-vs-OpenRouter on the same positions
(validates host-independence of the chat channel).

## 3. OpenRouter — closed models (and open chat)

Closed models (GPT-5.6, Claude, Gemini, Kimi-K3, Qwen-Max) expose **no logprobs** → **estimate
only**, chat channel.
- `estimator/sample_closed.py` — chat sampling, reasoning disabled, n=32. Models ignore `n`, so
  it's N separate calls/position; OpenRouter returns `usage.cost` so the script tracks a live
  cost cap. Also used for Laguna's chat estimate.
- There is **no true BPB** for these — placement is a biased, channel-dependent *estimate*
  (see the writeup's closed-models section).
- **Verified reasoning knobs** (leak_audit, 40 calls each): gpt-5.6-sol `{"enabled": false}` →
  0 reasoning; gemini-3.6-flash `{"effort": "minimal"}` → 0 (`enabled:false` 400s — and a silent
  fallback then runs DEFAULT thinking: never silently drop the reasoning param). **claude-fable-5
  cannot be fully zeroed**: at `minimal` (its lowest) ~27% of calls still emit ~25 thinking
  tokens → its estimate reads slightly optimistic. DECISION (2026-07-23): keep Fable, ASTERISK
  it on charts/captions rather than swap.

## 4. Tinker — Inkling (Thinking Machines) — SINGLE SOURCE OF TRUTH for Tinker

Inkling exposes logprobs via the Tinker SDK → it gets **true BPB** *and* both estimator channels
(the only non-Fireworks model where we hold all three). Everything Tinker lives here.

**Scripts** (`TINKER_API_KEY` in `.env`; run Bash with the **sandbox disabled** for network):
- `estimator/tinker_inkling.py` — `smoke` (2-token check) / `bpb` (true BPB, raw full docs).
- `estimator/tinker_inkling_estimate.py` — `pilot` (prints raw decoded samples — eyeball before
  trusting) / `run` (full estimator, both channels, all docs, K=3, n=32).

**Design facts:**
- Tinker's API is **token-in/token-out** (`sample`/`compute_logprobs` on `ModelInput` token ids).
  There is no text endpoint and no chat/completions distinction — it's an SFT-style primitive;
  *you* own prompt formatting. **completions channel** = raw text tokens, no template (this is
  also how true BPB is computed — consistent with Fireworks `/v1/completions` everywhere).
  **chat channel** = wrap in Inkling's chat template (it IS a chat model).

**Gotchas + fixes (do not re-discover):**
1. **Transport hang (agent shells):** Tinker 0.23.2 fetches config over httpx then switches to
   **pyqwest**, which stalls at JWT exchange in managed shells → client creation hangs. Fix
   (both scripts have it): `tinker._base_client._default_pyqwest_transport = lambda:
   httpx.AsyncHTTPTransport(http2=True)`. Verified in-agent ("Tinker/Inkling OK"). (Found by Codex.)
2. **Tokenizer:** `client.get_tokenizer()` imports the **private, unpublished `tml_tokenizers`**
   → ModuleNotFoundError. Bypass: the identical tokenizer is public on HF —
   `AutoTokenizer.from_pretrained("thinkingmachines/Inkling")` (needs `jinja2` for the template).
   Verified: clean encode/decode roundtrip.
3. **Chat template knob:** the template auto-injects `Thinking effort level: 0.9` (high reasoning)
   by default. Pass `reasoning_effort="none"` to `apply_chat_template` → effort 0, matching the
   closed models' reasoning-disabled chat runs. Template map: none 0 / minimal .1 / low .2 /
   medium .7 / high .9 / max .99.
4. `apply_chat_template(tokenize=True)` returns a **BatchEncoding**, not a list — take
   `["input_ids"]` before `ModelInput.from_ints(...)`.
5. Chat formatting note: `tml_renderers` (PyPI) is TML's official renderer layer but imports
   torch; the HF chat template is equivalent and lighter — we use that.

## Plotting

- `analysis/make_charts.py` → leaderboard + per-domain (true BPB).
- `estimator/plot_channels.py` → chat vs completions vs true (the sampling-channel finding).
- `estimator/plot_scatter.py` → chat-est vs true, with closed models as horizontal lines + a
  delicate free-intercept open-weight fit.
