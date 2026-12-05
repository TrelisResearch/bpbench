"""
Build a UK Hansard BPB eval slice: spoken parliamentary contributions only.

Source: hansard-api.parliament.uk (swagger at /swagger/docs/v1). We pull, for
each sitting day in the window, the top-level debate sections that carry live
spoken debate for each house:

  - Commons: "Debate" (Commons Chamber, incl. Oral Questions) and "WestHall"
    (Westminster Hall debates)
  - Lords:   "Debate" (Lords Chamber) and "GrandCommittee"

We deliberately EXCLUDE other top-level sections seen in the window (WMS =
Written Ministerial Statements, GEN = General/Delegated Legislation
Committees, Petitions, Correction, PBC) because they are written text,
procedural, or not floor debate.

Within a debate section, /debates/debate/{extId}.json returns a tree
(Overview + Items + ChildDebates). Each Item has ItemType in
{"Contribution", "Division", "Timestamp"}. Only "Contribution" items with a
non-empty AttributedTo are actual spoken member speech (HRSTag "hs_Para" or
"Question"); "Division" items are vote/division records and everything else
(dates, chair announcements, clause/amendment text, column numbers, headings)
has AttributedTo == None. We keep only attributed Contribution items, strip
embedded HTML/XML tags from the Value field, and concatenate "Speaker: text"
lines within a debate leaf into documents of 2,000-20,000 characters (merging
short adjacent leaves forward, splitting oversized leaves).

Output: data/slices/hansard_2026-07.jsonl
  {"id": str, "source": "hansard", "date": "YYYY-MM-DD", "url": str, "text": str}

Run: uv run data/hansard.py
"""

from __future__ import annotations

import json
import random
import re
import time
from dataclasses import dataclass, field
from datetime import date as Date, timedelta
from pathlib import Path

import requests

API = "https://hansard-api.parliament.uk"
OUT_DIR = Path(__file__).resolve().parent / "slices"

START_DATE = Date(2026, 7, 1)
END_DATE = Date(2026, 7, 18)  # inclusive

# Top-level section names (from /overview/sectionsforday) that contain actual
# spoken floor debate, per house. Everything else observed in this window
# (WMS, GEN, Petitions, Correction, PBC) is written/procedural and excluded.
INCLUDE_SECTIONS = {
    "Commons": {"Debate", "WestHall"},
    "Lords": {"Debate", "GrandCommittee"},
}

MIN_DOC_CHARS = 2_000
MAX_DOC_CHARS = 20_000
TARGET_BYTES = 2_000_000  # ~2 MB target for the final slice (raw pull is larger; subsample)

HEADERS = {
    "User-Agent": "pretrain-bpb-research-slice/1.0",
    "Accept": "application/json",
}

session = requests.Session()
session.headers.update(HEADERS)

TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"[ \t]+")


def get_json(path: str, params: dict | None = None, tries: int = 3):
    for attempt in range(tries):
        try:
            resp = session.get(f"{API}{path}", params=params, timeout=30)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            if not resp.text.strip():
                return None
            return resp.json()
        except (requests.RequestException, ValueError) as e:
            if attempt == tries - 1:
                print(f"  WARN: giving up on {path} {params}: {e}")
                return None
            time.sleep(1.5 * (attempt + 1))
    return None


def daterange(start: Date, end: Date):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def strip_tags(value: str) -> str:
    """Strip embedded HTML/XML markup from a contribution Value, decode entities."""
    if not value:
        return ""
    text = TAG_RE.sub(" ", value)
    text = (
        text.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", '"')
        .replace("&#39;", "'")
    )
    text = WS_RE.sub(" ", text)
    return text.strip()


@dataclass
class Leaf:
    """The directly-attributed spoken contributions belonging to one debate node."""

    title: str
    ext_id: str
    lines: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(self.lines)


def collect_leaves(node: dict, house: str, out: list[Leaf]) -> None:
    """Pre-order walk of a Debate JSON tree, collecting attributed speech per node."""
    overview = node.get("Overview") or {}
    title = overview.get("Title") or ""
    ext_id = overview.get("ExtId") or ""

    lines = []
    for item in node.get("Items", []):
        if item.get("ItemType") != "Contribution":
            continue
        speaker = item.get("AttributedTo")
        if not speaker:
            continue
        text = strip_tags(item.get("Value", ""))
        if not text:
            continue
        lines.append(f"{speaker}: {text}")

    if lines:
        out.append(Leaf(title=title, ext_id=ext_id, lines=lines))

    for child in node.get("ChildDebates", []):
        collect_leaves(child, house, out)


def leaves_to_docs(leaves: list[Leaf], date_str: str, house: str, section: str) -> list[dict]:
    """Merge/split leaf texts into documents of MIN_DOC_CHARS..MAX_DOC_CHARS."""
    docs = []
    buf_lines: list[str] = []
    buf_title = None
    buf_ext_id = None
    buf_len = 0
    idx = 0

    def flush():
        nonlocal buf_lines, buf_title, buf_ext_id, buf_len, idx
        if not buf_lines:
            return
        idx += 1
        text = "\n\n".join(buf_lines)
        docs.append(
            {
                "id": f"hansard-{date_str}-{house}-{section}-{idx}",
                "source": "hansard",
                "date": date_str,
                "url": f"{API}/debates/debate/{buf_ext_id}.json",
                "text": text,
            }
        )
        buf_lines = []
        buf_title = None
        buf_ext_id = None
        buf_len = 0

    for leaf in leaves:
        leaf_text = leaf.text
        if buf_title is None:
            buf_title = leaf.title
            buf_ext_id = leaf.ext_id

        # Oversized single leaf: flush whatever is buffered, then split the
        # leaf itself into MAX_DOC_CHARS-sized chunks along line boundaries.
        if len(leaf_text) > MAX_DOC_CHARS:
            flush()
            chunk_lines: list[str] = []
            chunk_len = 0
            for line in leaf.lines:
                if chunk_len + len(line) > MAX_DOC_CHARS and chunk_lines:
                    idx += 1
                    docs.append(
                        {
                            "id": f"hansard-{date_str}-{house}-{section}-{idx}",
                            "source": "hansard",
                            "date": date_str,
                            "url": f"{API}/debates/debate/{leaf.ext_id}.json",
                            "text": "\n\n".join(chunk_lines),
                        }
                    )
                    chunk_lines = []
                    chunk_len = 0
                chunk_lines.append(line)
                chunk_len += len(line)
            if chunk_lines:
                idx += 1
                docs.append(
                    {
                        "id": f"hansard-{date_str}-{house}-{section}-{idx}",
                        "source": "hansard",
                        "date": date_str,
                        "url": f"{API}/debates/debate/{leaf.ext_id}.json",
                        "text": "\n\n".join(chunk_lines),
                    }
                )
            continue

        # Would this leaf push the current buffer over the max? Flush first
        # (even if under MIN_DOC_CHARS -- the hard cap always wins).
        if buf_lines and buf_len + len(leaf_text) > MAX_DOC_CHARS:
            flush()
            buf_title = leaf.title
            buf_ext_id = leaf.ext_id

        buf_lines.extend(leaf.lines)
        buf_len += len(leaf_text)

        if buf_len >= MIN_DOC_CHARS:
            flush()

    flush()  # trailing partial doc (may be < MIN_DOC_CHARS if day/section ends)
    return docs


def fetch_day_house(d: Date, house: str) -> list[dict]:
    date_str = d.isoformat()
    sections = get_json("/overview/sectionsforday.json", {"date": date_str, "house": house})
    if not sections:
        return []

    wanted = INCLUDE_SECTIONS[house] & set(sections)
    if not wanted:
        return []

    docs = []
    for section in sorted(wanted):
        tree = get_json(
            "/overview/sectiontrees.json",
            {"section": section, "date": date_str, "house": house},
        )
        if not tree:
            continue
        for top in tree:
            items = top.get("SectionTreeItems") or []
            root = next((i for i in items if i.get("ParentId") is None), None)
            if root is None:
                continue
            ext_id = root.get("ExternalId")
            if not ext_id:
                continue
            debate = get_json(f"/debates/debate/{ext_id}.json")
            if not debate:
                continue
            leaves: list[Leaf] = []
            collect_leaves(debate, house, leaves)
            docs.extend(leaves_to_docs(leaves, date_str, house, section))
            time.sleep(0.1)
        time.sleep(0.1)
    return docs


def subsample_to_target(docs: list[dict], target_bytes: int) -> list[dict]:
    """Randomly shuffle (fixed seed) and take a prefix totalling ~target_bytes,
    spread across the full date/house range rather than the raw pull's full ~10MB."""
    shuffled = docs[:]
    random.shuffle(shuffled)
    kept = []
    total = 0
    for d in shuffled:
        size = len(d["text"].encode("utf-8"))
        if total >= target_bytes:
            break
        kept.append(d)
        total += size
    return kept


def build_slice() -> list[dict]:
    all_docs = []
    per_date_house: dict[str, int] = {}
    for d in daterange(START_DATE, END_DATE):
        for house in ("Commons", "Lords"):
            docs = fetch_day_house(d, house)
            key = f"{d.isoformat()} {house}"
            per_date_house[key] = len(docs)
            if docs:
                print(f"  {key}: {len(docs)} docs, {sum(len(x['text']) for x in docs)} chars")
            all_docs.extend(docs)
    print("\nPer date/house doc counts:")
    for k, v in per_date_house.items():
        print(f"  {k}: {v}")
    return all_docs


def write_jsonl(docs: list[dict], out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    with out_path.open("w", encoding="utf-8") as f:
        for d in docs:
            line = json.dumps(d, ensure_ascii=False)
            f.write(line + "\n")
            total_bytes += len(line.encode("utf-8")) + 1
    return total_bytes


def quality_check(docs: list[dict], total_bytes: int) -> None:
    print("\n=== QUALITY CHECK ===")
    print(f"Doc count: {len(docs)}")
    print(f"Total bytes: {total_bytes} ({total_bytes / 1024 / 1024:.2f} MB)")

    by_date: dict[str, int] = {}
    for d in docs:
        by_date[d["date"]] = by_date.get(d["date"], 0) + 1
    print("\nPer-date doc counts:")
    for k in sorted(by_date):
        print(f"  {k}: {by_date[k]}")

    lens = [len(d["text"]) for d in docs]
    if lens:
        print(f"\nDoc length: min={min(lens)} max={max(lens)} mean={sum(lens)/len(lens):.0f}")
        under = sum(1 for x in lens if x < MIN_DOC_CHARS)
        over = sum(1 for x in lens if x > MAX_DOC_CHARS)
        print(f"Docs under {MIN_DOC_CHARS} chars: {under} (allowed only for trailing/end-of-day partials)")
        print(f"Docs over {MAX_DOC_CHARS} chars: {over} (should be 0)")

    print("\n--- 3 full random documents ---")
    sample = random.sample(docs, min(3, len(docs)))
    for d in sample:
        print(f"\n===== DOC {d['id']} | {d['url']} | {d['date']} | len={len(d['text'])} =====")
        print(d["text"])

    # Sanity: no leftover HTML/XML tags or vote-table artifacts.
    tag_hits = [d["id"] for d in docs if TAG_RE.search(d["text"])]
    print(f"\nDocs with leftover angle-bracket markup: {len(tag_hits)} {tag_hits[:5]}")
    division_hits = [d["id"] for d in docs if "Ayes" in d["text"] and "Noes" in d["text"]]
    print(f"Docs mentioning both 'Ayes' and 'Noes' (possible division text): {len(division_hits)} {division_hits[:5]}")



def _parse_window():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=None, help="YYYY-MM-DD (default: July 2026 window)")
    ap.add_argument("--end", default=None, help="YYYY-MM-DD inclusive")
    ap.add_argument("--tag", default="2026-07", help="slice filename suffix")
    a = ap.parse_args()
    if (a.start or a.end) and a.tag == "2026-07":
        ap.error("--start/--end need an explicit --tag, or the July 2026 slice would be overwritten")
    return (Date.fromisoformat(a.start) if a.start else None,
            Date.fromisoformat(a.end) if a.end else None, a.tag)

def main():
    global START_DATE, END_DATE
    start, end, tag = _parse_window()
    START_DATE, END_DATE = start or START_DATE, end or END_DATE
    random.seed(0)
    print(f"Building Hansard slice for {START_DATE} .. {END_DATE}")
    docs = build_slice()
    raw_bytes = sum(len(d["text"].encode("utf-8")) for d in docs)
    print(f"\nRaw pull: {len(docs)} docs, {raw_bytes} bytes ({raw_bytes/1024/1024:.2f} MB)")
    docs = subsample_to_target(docs, TARGET_BYTES)
    print(f"Subsampled to {len(docs)} docs (~{TARGET_BYTES/1024/1024:.1f} MB target)")

    out_path = OUT_DIR / f"hansard_{tag}.jsonl"
    total_bytes = write_jsonl(docs, out_path)
    print(f"\nWrote {len(docs)} docs, {total_bytes} bytes ({total_bytes/1024/1024:.2f} MB) to {out_path}")
    quality_check(docs, total_bytes)


if __name__ == "__main__":
    main()
