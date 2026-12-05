#!/usr/bin/env python3
"""
Build a human-written CODE slice for BPB eval from a project with an explicit
AI-contribution ban: Gentoo (council 6-0, Apr 2024 — full ban, in force).

Provenance, not detection: post-hoc detection of AI-generated code does not
work (ICSE 2025: detectors "perform poorly and lack generalizability"), so we
draw only from projects whose contribution *policy* forbids AI-authored code.

Usage:
    uv run data/code_commits.py                      # July 2026 window
    uv run data/code_commits.py --start 2026-11-10 --end 2026-12-03 --tag 2026-11

Clones (shallow, blob-filtered) into tmp/gentoo if not already present, walks
commits authored in the window 2026-07-01..2026-07-18, and for each surviving
commit strips known-noise per-file diffs before emitting a document
(commit message + unified diff) to data/slices/code_gentoo_2026-07.jsonl.

Whole-commit exclusions:
  - merge commits (excluded at `git log --no-merges` level)
  - bot-authored commits (name/email matching bot|ci|automated|renovate|dependabot)
  - commits authored outside the window
  - commit messages matching /\\bregen\\b/i (auto-regenerated file churn)
  - commits whose diff, after per-file stripping below, is >90% deletions,
    empty, or too short to be a meaningful code sample (<=300 chars)

Per-file diff stripping (commit is kept if something non-trivial remains):
  - any path ending in /Manifest (Gentoo BLAKE2B/SHA512 hash noise)
  - files whose diff contains "generated from" / "do not edit" markers
  - binary file diffs
"""

from __future__ import annotations

import json
import random
import re
import subprocess
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TMP_DIR = REPO_ROOT / "tmp"
OUT_DIR = REPO_ROOT / "data" / "slices"
OUT_PATH = OUT_DIR / "code_gentoo_2026-07.jsonl"

WINDOW_START = date(2026, 7, 1)
WINDOW_END = date(2026, 7, 18)  # inclusive
SHALLOW_SINCE = "2026-06-25"  # a few days before window start, safety margin

MAX_DOC_CHARS = 20_000
MIN_DIFF_CHARS = 300  # drop commit if remaining diff (after stripping) is this small or smaller
TARGET_TOTAL_BYTES = 2 * 1024 * 1024  # ~2 MB

BOT_PATTERN = re.compile(r"bot|ci|automated|renovate|dependabot", re.IGNORECASE)
REGEN_MESSAGE_PATTERN = re.compile(r"\bregen\b", re.IGNORECASE)
GENERATED_MARKER_PATTERN = re.compile(r"generated from|do not edit", re.IGNORECASE)

SOURCES = {
    "gentoo": {
        "url": "https://github.com/gentoo/gentoo",
        "clone_dir": TMP_DIR / "gentoo",
        "commit_url_fmt": "https://github.com/gentoo/gentoo/commit/{sha}",
    },
}


@dataclass
class ExclusionStats:
    total_seen: int = 0
    out_of_window: int = 0
    bot_author: int = 0
    regen_message: int = 0
    mostly_deletions: int = 0
    empty_after_filter: int = 0
    trivial_after_filter: int = 0
    kept: int = 0
    # per-file-diff strip counters (informational, not commit-level exclusions)
    manifest_chunks_stripped: int = 0
    generated_chunks_stripped: int = 0
    binary_chunks_stripped: int = 0


def run_git(args: list[str], cwd: Path) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        errors="replace",
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr[:500]}")
    return result.stdout


def ensure_clone(name: str, cfg: dict) -> None:
    clone_dir: Path = cfg["clone_dir"]
    if clone_dir.exists() and (clone_dir / ".git").exists():
        print(f"[{name}] clone already present at {clone_dir}")
        return
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[{name}] cloning {cfg['url']} -> {clone_dir} ...")
    subprocess.run(
        [
            "git",
            "clone",
            "--filter=blob:none",
            f"--shallow-since={SHALLOW_SINCE}",
            "--single-branch",
            cfg["url"],
            str(clone_dir),
        ],
        check=True,
    )


def list_commits(clone_dir: Path) -> list[str]:
    """Return all commit SHAs (no-merges) reachable from HEAD, newest first."""
    out = run_git(
        ["log", "--no-merges", "--pretty=format:%H"],
        cwd=clone_dir,
    )
    return [line for line in out.splitlines() if line.strip()]


def get_commit_meta(clone_dir: Path, sha: str) -> dict:
    # %H sha, %an author name, %ae author email, %aI author date iso strict
    out = run_git(
        ["show", "-s", "--format=%H%x1f%an%x1f%ae%x1f%aI", sha],
        cwd=clone_dir,
    )
    h, an, ae, aI = out.strip().split("\x1f")
    return {"sha": h, "author_name": an, "author_email": ae, "author_date": aI}


def is_bot(meta: dict) -> bool:
    return bool(BOT_PATTERN.search(meta["author_name"])) or bool(
        BOT_PATTERN.search(meta["author_email"])
    )


def in_window(meta: dict) -> bool:
    try:
        d = datetime.fromisoformat(meta["author_date"]).date()
    except ValueError:
        return False
    return WINDOW_START <= d <= WINDOW_END


def get_patch_text(clone_dir: Path, sha: str) -> str:
    return run_git(
        ["show", "--no-color", "--unified=3", "--format=%s%n%n%b", sha],
        cwd=clone_dir,
    )


def split_message_and_diff(raw: str) -> tuple[str, str]:
    m = re.search(r"^diff --git ", raw, re.MULTILINE)
    if not m:
        return raw.rstrip("\n"), ""
    return raw[: m.start()].rstrip("\n"), raw[m.start():]


def split_file_chunks(diff_text: str) -> list[str]:
    if not diff_text:
        return []
    parts = re.split(r"(?=^diff --git )", diff_text, flags=re.MULTILINE)
    return [p for p in parts if p.strip()]


def chunk_path(chunk: str) -> str:
    first_line = chunk.split("\n", 1)[0]
    m = re.match(r"^diff --git a/(.+?) b/(.+)$", first_line)
    if not m:
        return ""
    a_path, b_path = m.group(1), m.group(2)
    return a_path if b_path == "/dev/null" else b_path


def chunk_is_binary(chunk: str) -> bool:
    return "Binary files " in chunk or "GIT binary patch" in chunk


def chunk_is_manifest(path: str) -> bool:
    return bool(path) and path.rsplit("/", 1)[-1] == "Manifest"


def diff_line_stats(diff_text: str) -> tuple[int, int]:
    added = deleted = 0
    for line in diff_text.splitlines():
        if line.startswith("+++") or line.startswith("---"):
            continue
        if line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            deleted += 1
    return added, deleted


def build_filtered_patch(raw_patch: str, stats: ExclusionStats) -> str | None:
    """Return the filtered (message + diff) document text, or None to drop
    the commit entirely."""
    message, diff_text = split_message_and_diff(raw_patch)

    if REGEN_MESSAGE_PATTERN.search(message):
        stats.regen_message += 1
        return None

    kept_chunks = []
    for chunk in split_file_chunks(diff_text):
        path = chunk_path(chunk)

        if chunk_is_manifest(path):
            stats.manifest_chunks_stripped += 1
            continue
        if GENERATED_MARKER_PATTERN.search(chunk):
            stats.generated_chunks_stripped += 1
            continue
        if chunk_is_binary(chunk):
            stats.binary_chunks_stripped += 1
            continue

        kept_chunks.append(chunk)

    final_diff = "".join(kept_chunks)

    if not final_diff.strip():
        stats.empty_after_filter += 1
        return None

    added, deleted = diff_line_stats(final_diff)
    total = added + deleted
    if total > 0 and deleted / total > 0.90:
        stats.mostly_deletions += 1
        return None

    if len(final_diff.strip()) <= MIN_DIFF_CHARS:
        stats.trivial_after_filter += 1
        return None

    return (message + "\n\n" + final_diff).strip("\n") + "\n"


def truncate_at_hunk_boundary(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars]
    # Find the last hunk header ("@@ ") boundary at or before max_chars and
    # cut there, so we never emit a half-hunk.
    last_hunk_idx = truncated.rfind("\n@@ ")
    if last_hunk_idx == -1:
        # No hunk boundary found; fall back to a hard cut.
        return truncated
    return truncated[:last_hunk_idx].rstrip("\n") + "\n"


def build_slice_for_repo(name: str, cfg: dict, stats: ExclusionStats, byte_budget: int) -> list[dict]:
    clone_dir: Path = cfg["clone_dir"]
    shas = list_commits(clone_dir)
    print(f"[{name}] {len(shas)} non-merge commits in shallow history")

    docs: list[dict] = []
    bytes_used = 0

    for sha in shas:
        stats.total_seen += 1
        meta = get_commit_meta(clone_dir, sha)

        if not in_window(meta):
            stats.out_of_window += 1
            continue
        if is_bot(meta):
            stats.bot_author += 1
            continue

        raw_patch = get_patch_text(clone_dir, sha)
        doc_text = build_filtered_patch(raw_patch, stats)
        if doc_text is None:
            continue

        doc_text = truncate_at_hunk_boundary(doc_text, MAX_DOC_CHARS)

        author_date = datetime.fromisoformat(meta["author_date"]).date().isoformat()
        doc = {
            "id": f"{name}:{sha}",
            "source": name,
            "date": author_date,
            "url": cfg["commit_url_fmt"].format(sha=sha),
            "text": doc_text,
        }
        doc_bytes = len(json.dumps(doc, ensure_ascii=False).encode("utf-8"))

        docs.append(doc)
        bytes_used += doc_bytes
        stats.kept += 1

        if bytes_used >= byte_budget:
            print(f"[{name}] reached byte budget ({bytes_used} bytes), stopping scan")
            break

    print(f"[{name}] scanned {stats.total_seen}/{len(shas)} commits, kept {len(docs)} docs, ~{bytes_used} bytes")
    return docs


def _apply_window() -> None:
    """--start/--end/--tag override the July 2026 defaults; a new window uses its
    own shallow clone so the July clone stays untouched."""
    import argparse
    global WINDOW_START, WINDOW_END, SHALLOW_SINCE, OUT_PATH
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--tag", default="2026-07")
    a = ap.parse_args()
    if (a.start or a.end) and a.tag == "2026-07":
        ap.error("--start/--end need an explicit --tag, or the July 2026 slice would be overwritten")
    if a.start:
        WINDOW_START = date.fromisoformat(a.start)
        SHALLOW_SINCE = (WINDOW_START - timedelta(days=6)).isoformat()
    if a.end:
        WINDOW_END = date.fromisoformat(a.end)
    if a.tag != "2026-07":
        for cfg in SOURCES.values():
            cfg["clone_dir"] = Path(f"{cfg['clone_dir']}_{a.tag}")
    OUT_PATH = OUT_DIR / f"code_gentoo_{a.tag}.jsonl"


def main() -> None:
    _apply_window()
    for name, cfg in SOURCES.items():
        ensure_clone(name, cfg)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_docs: list[dict] = []
    all_stats: dict[str, ExclusionStats] = {}

    for name, cfg in SOURCES.items():
        stats = ExclusionStats()
        docs = build_slice_for_repo(name, cfg, stats, TARGET_TOTAL_BYTES)
        all_docs.extend(docs)
        all_stats[name] = stats

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for doc in all_docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    total_bytes = OUT_PATH.stat().st_size
    print("\n=== SUMMARY ===")
    print(f"Output: {OUT_PATH}")
    print(f"Total docs: {len(all_docs)}")
    print(f"Total bytes: {total_bytes} ({total_bytes / 1024 / 1024:.2f} MB)")

    for name, stats in all_stats.items():
        n = sum(1 for d in all_docs if d["source"] == name)
        b = sum(len(json.dumps(d, ensure_ascii=False).encode("utf-8")) for d in all_docs if d["source"] == name)
        print(f"\n--- {name} ---")
        print(f"  kept: {n} docs, {b} bytes ({b/1024/1024:.2f} MB)")
        print(f"  total_seen: {stats.total_seen}")
        print(f"  out_of_window: {stats.out_of_window}")
        print(f"  bot_author: {stats.bot_author}")
        print(f"  regen_message (whole commit dropped): {stats.regen_message}")
        print(f"  mostly_deletions (after filtering): {stats.mostly_deletions}")
        print(f"  empty_after_filter: {stats.empty_after_filter}")
        print(f"  trivial_after_filter (<= {MIN_DIFF_CHARS} chars remaining): {stats.trivial_after_filter}")
        print(f"  -- per-file-diff strips (informational) --")
        print(f"  manifest_chunks_stripped: {stats.manifest_chunks_stripped}")
        print(f"  generated_chunks_stripped: {stats.generated_chunks_stripped}")
        print(f"  binary_chunks_stripped: {stats.binary_chunks_stripped}")

    # Per-date distribution
    date_counts: dict[str, int] = {}
    for d in all_docs:
        date_counts[d["date"]] = date_counts.get(d["date"], 0) + 1
    print("\n--- per-date distribution ---")
    for d in sorted(date_counts):
        print(f"  {d}: {date_counts[d]}")

    # Quality check: print 3 random full documents
    print("\n=== QUALITY CHECK: 3 random full documents ===")
    sample = random.sample(all_docs, min(3, len(all_docs)))
    for doc in sample:
        print("\n" + "=" * 80)
        print(f"id={doc['id']} source={doc['source']} date={doc['date']} url={doc['url']}")
        print(f"text length: {len(doc['text'])} chars")
        print("-" * 80)
        print(doc["text"])


if __name__ == "__main__":
    main()
