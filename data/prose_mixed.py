#!/usr/bin/env python3
"""
Build a MIXED-AUTHORSHIP prose slice: arXiv abstracts. Not provenance-human — used
only to test how a model-vs-model BPB gap varies across corpora, never for the
leaderboard.

  arxiv: title + abstract of papers first submitted in the window
         (export.arxiv.org API), spread across cs / math / physics / q-bio / econ.

Usage:
    uv run data/prose_mixed.py --start 2026-11-10 --end 2026-12-03 --tag 2026-11
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

import requests

OUT_DIR = Path(__file__).resolve().parent / "slices"
BYTE_BUDGET = 1024 * 1024
S = requests.Session()
S.headers.update({"User-Agent": "pretrain-bpb-research-slice/1.0"})
ATOM = {"a": "http://www.w3.org/2005/Atom"}
ARXIV_CATS = ["cs.LG", "cs.CL", "cs.SE", "math.CO", "math.AP", "astro-ph.GA", "cond-mat.mtrl-sci",
              "hep-th", "quant-ph", "q-bio.NC", "econ.GN", "stat.ME"]


def get(url: str, params: dict, tries: int = 8) -> requests.Response:
    for a in range(tries):
        r = S.get(url, params=params, timeout=60)
        if r.status_code == 200:
            return r
        retry_after = r.headers.get("Retry-After", "")
        time.sleep(min(int(retry_after) if retry_after.isdigit() else 5 * 2 ** a, 120))
    r.raise_for_status()
    return r


def write(docs: list[dict], name: str, tag: str) -> None:
    random.Random(0).shuffle(docs)
    kept, used = [], 0
    for d in docs:
        kept.append(d)
        used += len(d["text"].encode("utf-8"))
        if used >= BYTE_BUDGET:
            break
    out = OUT_DIR / f"{name}_{tag}.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for d in kept:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    dates = sorted(d["date"] for d in kept)
    print(f"[{name}] wrote {len(kept)} docs ({used} bytes) of {len(docs)} candidates -> {out.name}; "
          f"dates {dates[0]}..{dates[-1]}", flush=True)


def build_arxiv(start: date, end: date, tag: str) -> None:
    lo, hi = start.strftime("%Y%m%d0000"), end.strftime("%Y%m%d2359")
    docs, seen = [], set()
    for cat in ARXIV_CATS:
        r = get("https://export.arxiv.org/api/query", {
            "search_query": f"cat:{cat} AND submittedDate:[{lo} TO {hi}]",
            "sortBy": "submittedDate", "sortOrder": "descending", "start": 0, "max_results": 150})
        entries = ET.fromstring(r.text).findall("a:entry", ATOM)
        n = 0
        for e in entries:
            aid = e.findtext("a:id", "", ATOM)
            pub = e.findtext("a:published", "", ATOM)[:10]
            if not aid or aid in seen or not aid.endswith("v1"):  # first versions only
                continue
            if not (start.isoformat() <= pub <= end.isoformat()):
                continue
            title = re.sub(r"\s+", " ", e.findtext("a:title", "", ATOM)).strip()
            abstract = re.sub(r"\s+", " ", e.findtext("a:summary", "", ATOM)).strip()
            if len(abstract) < 400:
                continue
            seen.add(aid)
            docs.append({"id": f"arxiv:{aid.rsplit('/', 1)[-1]}", "source": "arxiv", "category": cat,
                         "date": pub, "url": aid, "text": f"{title}\n\n{abstract}"})
            n += 1
        print(f"[arxiv] {cat}: {n} abstracts", flush=True)
        time.sleep(3.1)  # arXiv API etiquette: one request per 3 s
    write(docs, "arxiv", tag)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    s, e = date.fromisoformat(a.start), date.fromisoformat(a.end)
    build_arxiv(s, e, a.tag)
