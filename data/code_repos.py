#!/usr/bin/env python3
"""
Build MIXED-AUTHORSHIP code slices from ordinary, widely used repositories.

Unlike data/code_commits.py (Gentoo: human by policy), these repos have
no AI-contribution ban, so the slices are NOT provenance-human. They exist to
test how much a model-vs-model BPB gap depends on *which codebase* is scored
(analysis/h1_preregistration.md follow-up), not for the headline leaderboard.

One slice per repo: data/slices/code_<name>_<tag>.jsonl, ~1 MB each. Document =
commit message + unified diff, same filtering/truncation as code_commits.py.
Commits are sampled uniformly at random (seed 0) from the non-merge commits
authored in the window, so the slice is not concentrated on the last few days.

Each doc records `ai_trailer`: True if the commit message carries an explicit
AI-assistance trailer (Assisted-by / Co-authored-by an AI tool / "Generated
with"). Absence of a trailer does NOT mean human-written.

Clones are blobless and checkout-free (blobs are fetched on demand per commit).

Usage:
    uv run data/code_repos.py --start 2026-11-10 --end 2026-12-03 --tag 2026-11
    uv run data/code_repos.py ... --repos linux cpython
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
from datetime import date, datetime, timedelta
from pathlib import Path

import code_commits as cc

REPOS = {
    "linux": "https://github.com/torvalds/linux",
    "cpython": "https://github.com/python/cpython",
    "vscode": "https://github.com/microsoft/vscode",
    "transformers": "https://github.com/huggingface/transformers",
    "rust": "https://github.com/rust-lang/rust",
}
BYTE_BUDGET = 1024 * 1024
MAX_SCANNED = 2500  # safety cap on commits fetched per repo
AI_TRAILER = re.compile(
    r"^(assisted-by|generated-by|co-authored-by):.*|generated with \[?(claude|codex|copilot|cursor)"
    r"|co-authored-by:.*(claude|copilot|codex|cursor|gemini|devin|\bai\b)",
    re.IGNORECASE | re.MULTILINE,
)
# A Co-authored-by line counts only if the NAME is a tool (not "Claude Dupont") or
# the address is a known bot address (not any ".ai" domain).
AI_NAME = re.compile(r"^\s*(claude (opus|sonnet|haiku|fable|code)|copilot|codex|cursor|gemini|devin|chatgpt|"
                     r"opencode|aider)\b", re.IGNORECASE)
AI_EMAIL = re.compile(r"noreply@anthropic\.com|copilot@users\.noreply\.github\.com|\[bot\]|@localhost|"
                      r"cursoragent@", re.IGNORECASE)


def has_ai_trailer(message: str) -> bool:
    for m in AI_TRAILER.finditer(message):
        line = m.group(0)
        if line.lower().startswith("co-authored-by:"):
            name, _, email = line.split(":", 1)[1].partition("<")
            if not (AI_NAME.search(name) or AI_EMAIL.search(email)):
                continue  # ordinary human co-author
        return True
    return False


def prefilter(raw: str) -> str:
    """Drop per-file diffs with no authored content before the shared filters run:
    vendored or build-output paths (external/..., .../dist/...) and entries with no
    hunks (pure renames, mode changes, empty files)."""
    message, diff = cc.split_message_and_diff(raw)
    kept = []
    for chunk in cc.split_file_chunks(diff):
        path = cc.chunk_path(chunk)
        if path and (path.startswith("external/") or re.search(r"(^|/)dist/", path)):
            continue
        if "@@ " not in chunk:
            continue
        kept.append(chunk)
    return message + "\n\n" + "".join(kept)


def ensure_clone(name: str, url: str, clone_dir: Path, since: str) -> None:
    if (clone_dir / ".git").exists():
        print(f"[{name}] clone present at {clone_dir}")
        return
    clone_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"[{name}] cloning {url} (blobless, no checkout, since {since}) ...", flush=True)
    subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", "--single-branch",
                    f"--shallow-since={since}", url, str(clone_dir)], check=True)


def commits_in_window(clone_dir: Path, start: date, end: date) -> list[dict]:
    out = cc.run_git(["log", "--no-merges", "--format=%H%x1f%an%x1f%ae%x1f%aI"], cwd=clone_dir)
    # Shallow-boundary commits have their parents cut, so git shows them as root
    # commits whose "diff" is the entire tree (1.7 GB for Linux) and --no-merges
    # cannot filter them. Exclude them explicitly.
    shallow_file = clone_dir / ".git" / "shallow"
    boundary = set(shallow_file.read_text().split()) if shallow_file.exists() else set()
    rows = []
    for line in out.splitlines():
        if not line.strip():
            continue
        h, an, ae, ai = line.split("\x1f")
        if h in boundary:
            continue
        meta = {"sha": h, "author_name": an, "author_email": ae, "author_date": ai}
        try:
            d = datetime.fromisoformat(ai).date()
        except ValueError:
            continue
        if start <= d <= end and not cc.is_bot(meta):
            rows.append(meta)
    return rows


def build(name: str, url: str, start: date, end: date, tag: str) -> None:
    clone_dir = cc.TMP_DIR / f"repo_{name}_{tag}"
    ensure_clone(name, url, clone_dir, (start - timedelta(days=6)).isoformat())
    metas = commits_in_window(clone_dir, start, end)
    random.Random(0).shuffle(metas)
    print(f"[{name}] {len(metas)} non-merge, non-bot commits in window", flush=True)

    stats = cc.ExclusionStats()
    docs, used = [], 0
    for meta in metas[:MAX_SCANNED]:
        stats.total_seen += 1
        try:
            raw = cc.get_patch_text(clone_dir, meta["sha"])
        except RuntimeError as e:
            print(f"[{name}] skip {meta['sha'][:10]}: {str(e)[:100]}")
            continue
        text = cc.build_filtered_patch(prefilter(raw), stats)
        if text is None:
            continue
        text = cc.truncate_at_hunk_boundary(text, cc.MAX_DOC_CHARS)
        message, _ = cc.split_message_and_diff(raw)
        doc = {
            "id": f"{name}:{meta['sha']}",
            "source": name,
            "date": datetime.fromisoformat(meta["author_date"]).date().isoformat(),
            "url": f"{url}/commit/{meta['sha']}",
            "ai_trailer": has_ai_trailer(message),
            "text": text,
        }
        docs.append(doc)
        used += len(text.encode("utf-8"))
        if used >= BYTE_BUDGET:
            break

    out = cc.OUT_DIR / f"code_{name}_{tag}.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    n_ai = sum(d["ai_trailer"] for d in docs)
    dates = sorted(d["date"] for d in docs)
    print(f"[{name}] wrote {len(docs)} docs, {used} text bytes -> {out.name}; scanned {stats.total_seen}; "
          f"ai_trailer {n_ai}/{len(docs)}; dates {dates[0] if dates else '-'}..{dates[-1] if dates else '-'}; "
          f"dropped: deletions {stats.mostly_deletions}, empty {stats.empty_after_filter}, "
          f"trivial {stats.trivial_after_filter}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--repos", nargs="*", default=list(REPOS))
    a = ap.parse_args()
    for name in a.repos:
        build(name, REPOS[name], date.fromisoformat(a.start), date.fromisoformat(a.end), a.tag)


if __name__ == "__main__":
    main()
