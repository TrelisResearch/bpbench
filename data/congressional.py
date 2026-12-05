"""
Build a Congressional Record BPB eval slice: spoken House/Senate floor
proceedings only.

Source: GovInfo bulk data for the Congressional Record (no API key needed).
For each date we pull:

  - Package metadata: https://www.govinfo.gov/metadata/pkg/CREC-{date}/mods.xml
    A MODS document whose top-level <relatedItem type="constituent"> entries
    are the day's "granules" (page-anchored sections). Each carries a
    <titleInfo><partName> of "House", "Senate", "Extensions of Remarks", or
    "Daily Digest", plus a <relatedItem type="otherFormat"> link to the
    granule's plain-text .htm rendition.
  - Granule text: https://www.govinfo.gov/content/pkg/CREC-{date}/html/{id}.htm
    A <pre> block: bracketed header lines (volume/issue, chamber, page
    number, gpo.gov credit line), "[[Page ...]]" mid-document page-break
    markers, dashed/underscore rule lines, then the actual proceedings text.

We EXCLUDE outright:
  - partName "Extensions of Remarks" (written submissions, not spoken) and
    "Daily Digest" (a procedural summary table, not speech).
  - House/Senate granules whose title matches a hard-exclude list of
    procedural boilerplate: prayer, pledge of allegiance, journal approval,
    designation of the presiding officer, recess/adjournment, roll-call and
    recorded-vote listings, committee/executive communications, bill
    introductions, memorials, constitutional authority statements, messages
    from the President, oaths/appointments, etc. These are real section
    headers in CREC but contain no floor speech.

For every remaining candidate granule we still apply a content heuristic
before keeping it (rule-consideration and bill-debate granules can be mixed
speech + inserted procedural text): count paragraphs opening with a speaker
attribution ("Mr. SMITH.", "The SPEAKER pro tempore.", "The PRESIDING
OFFICER.", "Mr./Madam President/Speaker" forms, etc.), require that
attributed speech starts early and dominates the cleaned text, and reject
granules that look like a roll-call/name-column table.

Kept granule texts are concatenated in document order per (date, chamber)
and split into contiguous 2,000-20,000 character documents at paragraph
(speaker-turn) boundaries -- never mid-paragraph.

Output: data/slices/congressional_2026-07.jsonl
  {"id": str, "source": "congressional_record", "date": "YYYY-MM-DD", "url": str, "text": str}

Run: uv run data/congressional.py
"""

from __future__ import annotations

import json
import random
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date as Date, timedelta
from pathlib import Path

import requests

BASE = "https://www.govinfo.gov"
OUT_DIR = Path(__file__).resolve().parent / "slices"

START_DATE = Date(2026, 7, 1)
END_DATE = Date(2026, 7, 18)  # inclusive

MODS_NS = {"m": "http://www.loc.gov/mods/v3", "xlink": "http://www.w3.org/1999/xlink"}

INCLUDE_PARTS = {"House", "Senate"}

MIN_DOC_CHARS = 2_000
MAX_DOC_CHARS = 20_000
TARGET_CHUNK_CHARS = 8_000
TARGET_BYTES = 2_000_000  # ~2 MB target for the final slice

HEADERS = {
    "User-Agent": "pretrain-bpb-research-slice/1.0",
}

session = requests.Session()
session.headers.update(HEADERS)

# --- Title-based hard exclusions (procedural boilerplate, not floor speech) ---
TITLE_EXCLUDE_RE = re.compile(
    r"""
    ^front\s*matter |
    ^designation\ of\ (the\ )?speaker\ pro\ tempore$ |
    ^prayer$ |
    ^the\ journal$ |
    ^pledge\ of\ allegiance$ |
    ^recess$ |
    ^after\ recess$ |
    ^adjournment$ |
    ^announcement\ (by|on)\ the\ (speaker|chair) |
    ^executive\ communications |
    ^reports\ of\ committees |
    ^public\ bills\ and\ resolutions |
    ^memorials$ |
    ^constitutional\ authority\ statement |
    ^messages\ from\ the\ president |
    ^communication\ from |
    ^moment\ of\ silence |
    ^hour\ of\ meeting |
    ^appointment\ of |
    ^removal\ of\ name |
    ^oath\ of\ office |
    ^resignation |
    ^enrolled\ bill |
    ^quorum\ call$ |
    ^call\ of\ the\ house$ |
    roll\ call\ vote |
    recorded\ vote |
    yeas?\ and\ nays |
    ^submission\ of\ concurrent\ and\ senate\ resolutions |
    ^additional\ statements$ |
    ^statements\ on\ introduced\ bills |
    ^text\ of\ amendments$ |
    ^amendments\ submitted |
    ^senate\ resolutions? |
    ^bills\ and\ joint\ resolutions\ introduced |
    ^measures\ (referred|placed|read) |
    ^executive\ (session|reports|and\ other\ communications) |
    ^privilege\ of\ the\ floor |
    ^order\ for\ adjournment |
    ^program$ |
    ^schedule$ |
    ^notice$
    """,
    re.IGNORECASE | re.VERBOSE,
)

# --- Cleaning header/footer boilerplate lines from the .htm <pre> body ---
BRACKET_LINE_RE = re.compile(r"^\s*\[[^\[\]]*\]\s*$")
PAGE_MARK_RE = re.compile(r"^\s*\[\[Page [^\]]+\]\]\s*$")
CREDIT_LINE_RE = re.compile(r"^\s*From the Congressional Record Online.*$", re.IGNORECASE)
RULE_LINE_RE = re.compile(r"^\s*[-_]{10,}\s*$")
TAG_RE = re.compile(r"<[^>]+>")

# --- Speech heuristics ---
SPEAKER_RE = re.compile(
    r"^\s{0,4}("
    r"(Mr|Mrs|Ms|Miss)\.\s+[A-Z][A-Za-z'\-]+(\s+of\s+[A-Za-z.\- ]+?)?\.\s|"
    r"The (SPEAKER|PRESIDING OFFICER|CHAIR|ACTING PRESIDENT pro tempore|"
    r"VICE PRESIDENT|CHIEF JUSTICE|ACTING CHAIR)[^\n]{0,60}?\.\s"
    r")",
    re.MULTILINE,
)
TABLE_LINE_RE = re.compile(r"^(?:\s*[A-Z][a-zA-Z'\-]+\s{2,}){3,}\S*\s*$")

# --- Single-column roll-call vote listing detector (Member surnames, one per
# line, e.g. the "AYES--215" / "NOES--211" tallies under a Recorded Vote).
# TABLE_LINE_RE above only catches the multi-column-on-one-line layout; a
# one-name-per-line listing needs a separate check applied per paragraph. ---
VOTE_HEADER_RE = re.compile(
    r"^\s*(AYES|NOES|YEAS|NAYS|NOT\s+VOTING|PRESENT)\s*--\s*\d+\s*$", re.IGNORECASE
)
SINGLE_NAME_LINE_RE = re.compile(
    r"^\s*[A-Z][A-Za-z'.\-]+(,\s*[A-Z][A-Za-z.\-]*)?(\s*\([A-Za-z]{2,4}\))?\s*$"
)

# --- Statutory / bill-text detector (written legislative drafting read into
# the record verbatim, e.g. amendment or bill text quoted in full -- not
# spoken floor debate even though it can appear inside an otherwise
# speech-dominated granule/chunk). ---
STATUTORY_LINE_RE = re.compile(
    r"""
    ^\s*SEC\.\s*\d+\b |                       # "  SEC. 613. OVERSIGHT..."
    ^\s*SECTION\s+\d+\b |                     # "SECTION 1. ..." (spelled-out variant)
    \bshall\ be\ deemed\b |
    ^\s+\(\s*(?:[a-z]|\d+)\s*\)\s+[A-Z][A-Za-z\ ]+\.-- | # "  (a) Designation.--"
    ^\s*``?\(\s*(?:[a-z]|[ivxlcdm]+|\d+)\s*\) | # "  ``(a) In General.--" / "  (1) Requirement.--"
    \bis\ amended\b |
    \bby\ striking\b |
    \bby\ inserting\b |
    \bstriking\ out\b |
    \d+\s*U\.S\.C\.\b |
    ^\s*``  |                                  # opening double-backtick quote (amendment text)
    \bProvided,?\s+[Tt]hat\b |                 # appropriations-bill proviso boilerplate
    \bfor\ necessary\ expenses\b |
    \bshall\ remain\ available\b |
    ^\s*TITLE\s+[IVXLCDM]+\s*$ |               # "TITLE VII" bill part headers
    ^\s*Public\ Law\ \d+-\d+\b |
    \bshall\ take\ effect\b |                  # bill effective-date boilerplate
    \bexcept\ as\ otherwise\ provided\ in\ this\ Act\b |
    ^\s*Be\ it\ enacted\b
    """,
    re.IGNORECASE | re.VERBOSE | re.MULTILINE,
)

STATUTORY_HARD_FRACTION = 0.15
STATUTORY_TIEBREAKER_LOW = 0.05
STATUTORY_PARA_FRACTION = 0.25  # per-paragraph threshold used to locate the leak
MIN_ATTRIBUTION_PER_5000 = 1.0


def statutory_fraction(text: str) -> float:
    """Fraction of non-blank lines that look like statutory/amendment drafting."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return 0.0
    hits = sum(1 for ln in lines if STATUTORY_LINE_RE.search(ln))
    return hits / len(lines)


def attribution_density_per_5000(text: str) -> float:
    if not text:
        return 0.0
    n = len(list(SPEAKER_RE.finditer(text)))
    return n / (len(text) / 5000.0)


def filter_statutory_leakage(text: str) -> str | None:
    """Apply the statutory-text detector to a final (post-chunking) document.

    A concentrated block of inserted bill/amendment text can sit anywhere in
    a chunk (leading, trailing, or in the middle) and can be diluted below
    the whole-document threshold by a much longer legitimate debate
    elsewhere in the same chunk. So: split into paragraphs, flag any
    paragraph whose own line-fraction of statutory markers is high, and keep
    only the longest contiguous run of non-flagged paragraphs.

    - If nothing is flagged: fall back to a whole-document check -- fraction
      > 15% drops the document; 5-15% uses speaker-attribution density as a
      tiebreaker (a sustained monologue after one early attribution is fine;
      sparse attribution alongside a meaningful statutory fraction means the
      whole thing is inserted text).
    - If something is flagged: keep the longest clean run if it is still
      >= MIN_DOC_CHARS and itself passes the whole-document check; otherwise
      drop the document entirely.
    """
    paras = [p for p in text.split("\n\n") if p.strip()]
    if not paras:
        return None

    def is_statutory_paragraph(p: str) -> bool:
        lines = [ln for ln in p.splitlines() if ln.strip()]
        if not lines:
            return False
        hits = sum(1 for ln in lines if STATUTORY_LINE_RE.search(ln))
        if hits == 0:
            return False
        # A paragraph that itself opens with (or contains) a speaker
        # attribution is trusted as speech even if it quotes a citation.
        # But a paragraph with NO attribution at all and >=1 statutory
        # marker is virtually always a continuation line of quoted bill/
        # amendment text -- unlike ordinary debate continuation
        # paragraphs, which don't carry "SEC. N", lettered/numbered
        # subsection markers, "is amended", "striking"/"inserting", or a
        # bare U.S.C. citation. Long multi-line statutory blocks (e.g.
        # appropriations text) often have no blank-line breaks between
        # subsections, so requiring a high per-line *fraction* let whole
        # sections slip through diluted by their own continuation lines;
        # requiring just one hit in an unattributed paragraph is the more
        # reliable signal.
        if SPEAKER_RE.search(p):
            return (hits / len(lines)) > STATUTORY_PARA_FRACTION
        return True

    def is_vote_table_paragraph(p: str) -> bool:
        """Flag a paragraph that is a roll-call vote listing: either a bare
        tally header ("AYES--215") or a block dominated by one Member
        surname per line (the single-column layout TABLE_LINE_RE, which
        only matches multi-column-on-one-line tables, misses entirely)."""
        lines = [ln for ln in p.splitlines() if ln.strip()]
        if not lines:
            return False
        if len(lines) <= 2 and any(VOTE_HEADER_RE.match(ln) for ln in lines):
            return True
        if len(lines) < 4:
            return False
        name_hits = sum(1 for ln in lines if SINGLE_NAME_LINE_RE.match(ln))
        return (name_hits / len(lines)) > 0.6

    def passes_final_check(candidate: str) -> bool:
        """Whole-candidate check applied to whatever text we're about to
        keep (the full doc if nothing was cut, or the kept run otherwise).

        A document with *zero* speaker attributions anywhere is not floor
        speech, full stop -- this catches drafting conventions (e.g.
        appropriations "Provided, That..." boilerplate, dollar-figure
        schedules, bare title headers) that don't trip our specific
        statutory-phrase patterns at all. On top of that: hard fraction cap,
        plus an attribution-density tiebreaker in the 5-15% band -- a cut
        run that's still statutory-dense-ish but has no speaker attribution
        at all (e.g. one long unbroken paragraph of amendment text whose
        continuation lines don't individually match the per-line marker
        regex) must not survive just because its *line* fraction happens to
        land under the hard cap.
        """
        if not SPEAKER_RE.search(candidate):
            return False
        frac = statutory_fraction(candidate)
        if frac > STATUTORY_HARD_FRACTION:
            return False
        if STATUTORY_TIEBREAKER_LOW <= frac <= STATUTORY_HARD_FRACTION:
            if attribution_density_per_5000(candidate) < MIN_ATTRIBUTION_PER_5000:
                return False
        return True

    flags = [is_statutory_paragraph(p) or is_vote_table_paragraph(p) for p in paras]

    if not any(flags):
        return text if passes_final_check(text) else None

    # Find the longest contiguous run of non-flagged paragraphs.
    runs = []
    start = None
    for i, bad in enumerate(flags + [True]):  # sentinel to close a trailing run
        if not bad:
            if start is None:
                start = i
        else:
            if start is not None:
                runs.append((start, i))
                start = None
    if not runs:
        return None

    best_start, best_end = max(runs, key=lambda r: sum(len(paras[i]) for i in range(*r)))
    kept_text = "\n\n".join(paras[best_start:best_end]).strip()

    if len(kept_text) < MIN_DOC_CHARS:
        return None
    if not passes_final_check(kept_text):
        return None
    return kept_text


def get_text(url: str, tries: int = 3, expect_xml: bool = False) -> str | None:
    for attempt in range(tries):
        try:
            resp = session.get(url, timeout=30, allow_redirects=False)
            if resp.status_code in (404, 302):
                return None
            resp.raise_for_status()
            if not resp.text.strip():
                return None
            if expect_xml and "<!DOCTYPE html" in resp.text[:200]:
                # GovInfo redirected internally to an HTML "not found" page
                # for a date with no package -- treat as missing.
                return None
            return resp.text
        except requests.RequestException as e:
            if attempt == tries - 1:
                print(f"  WARN: giving up on {url}: {e}")
                return None
            time.sleep(1.5 * (attempt + 1))
    return None


def daterange(start: Date, end: Date):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


@dataclass
class Granule:
    gid: str
    title: str
    part: str
    htm_url: str


def fetch_day_granules(date_str: str) -> list[Granule]:
    xml_text = get_text(f"{BASE}/metadata/pkg/CREC-{date_str}/mods.xml", expect_xml=True)
    if not xml_text:
        return []
    root = ET.fromstring(xml_text)
    granules = []
    for ri in root.findall("m:relatedItem", MODS_NS):
        if ri.get("type") != "constituent":
            continue
        gid = ri.get("ID") or ""
        part = ri.findtext("m:titleInfo/m:partName", default="", namespaces=MODS_NS)
        if part not in INCLUDE_PARTS:
            continue
        title = ri.findtext("m:titleInfo/m:title", default="", namespaces=MODS_NS)
        htm_url = None
        for sub in ri.findall("m:relatedItem", MODS_NS):
            if sub.get("type") == "otherFormat":
                href = sub.get("{http://www.w3.org/1999/xlink}href")
                if href and href.endswith(".htm"):
                    htm_url = href
        if not htm_url:
            continue
        granules.append(Granule(gid=gid, title=title.strip(), part=part, htm_url=htm_url))
    return granules


def clean_granule_text(raw_html: str) -> str:
    """Extract and clean the <pre> body: strip bracketed headers, page-break
    markers, the gpo.gov credit line, rule lines, and residual HTML tags."""
    m = re.search(r"<pre>(.*?)</pre>", raw_html, re.S | re.IGNORECASE)
    body = m.group(1) if m else raw_html
    body = TAG_RE.sub("", body)
    body = (
        body.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", '"')
        .replace("&#39;", "'")
    )
    lines = []
    for line in body.splitlines():
        if BRACKET_LINE_RE.match(line):
            continue
        if PAGE_MARK_RE.match(line):
            continue
        if CREDIT_LINE_RE.match(line):
            continue
        if RULE_LINE_RE.match(line):
            continue
        lines.append(line.rstrip())
    text = "\n".join(lines)
    # collapse 3+ blank lines to 1, trim
    text = re.sub(r"\n{3,}", "\n\n", text).strip("\n")
    return text


def is_speech(text: str) -> bool:
    """Content heuristic: does this cleaned granule text read as dominated
    by speaker-attributed floor speech (rather than a table/procedural stub)?"""
    if len(text) < 300:
        return False

    table_lines = sum(1 for line in text.splitlines() if TABLE_LINE_RE.match(line))
    total_lines = max(1, text.count("\n") + 1)
    if table_lines / total_lines > 0.2:
        return False

    matches = list(SPEAKER_RE.finditer(text))
    if not matches:
        return False

    # Preamble before the first speaker turn should be a small fraction of
    # the granule (i.e. speech dominates, it isn't buried under other text).
    # A single sustained speech (one attribution, rest is that member's own
    # remarks) is normal CREC style and must not be rejected here.
    first_start = matches[0].start()
    if first_start > max(500, 0.3 * len(text)):
        return False

    return True


def leaves_to_docs(
    leaves: list[tuple[str, str]], date_str: str, chamber: str
) -> list[dict]:
    """leaves: list of (text, source_url) in document order. Merge/split into
    MIN_DOC_CHARS..MAX_DOC_CHARS documents, breaking only at paragraph
    (speaker-turn) boundaries."""
    docs: list[dict] = []
    idx = 0
    buf_paras: list[str] = []
    buf_len = 0
    buf_url = None

    def flush():
        nonlocal buf_paras, buf_len, buf_url, idx
        if not buf_paras:
            return
        idx += 1
        docs.append(
            {
                "id": f"congressional-{date_str}-{chamber}-{idx}",
                "source": "congressional_record",
                "date": date_str,
                "url": buf_url,
                "text": "\n\n".join(buf_paras).strip(),
            }
        )
        buf_paras = []
        buf_len = 0
        buf_url = None

    for text, url in leaves:
        paras = [p for p in text.split("\n\n") if p.strip()]
        for para in paras:
            if buf_url is None:
                buf_url = url
            if buf_len + len(para) > MAX_DOC_CHARS and buf_len >= MIN_DOC_CHARS:
                flush()
                buf_url = url
            buf_paras.append(para)
            buf_len += len(para) + 2
            if buf_len >= TARGET_CHUNK_CHARS:
                flush()

    # Trailing partial: merge into the previous doc if that keeps us under
    # the hard cap, otherwise keep as its own (possibly short) final doc.
    if buf_paras:
        trailing_text = "\n\n".join(buf_paras)
        if docs and len(docs[-1]["text"]) + len(trailing_text) <= MAX_DOC_CHARS:
            docs[-1]["text"] = docs[-1]["text"] + "\n\n" + trailing_text
        else:
            flush()

    # Post-chunk statutory/bill-text leakage filter: a chunk can land entirely
    # inside inserted bill/amendment text even though the source granule
    # opened with a legitimate speaker attribution (the attribution ends up
    # in an earlier chunk). Cut or drop as needed; docs whose text changed
    # get a "-cut" suffix so leakage cuts are visible in the id.
    filtered_docs = []
    for d in docs:
        new_text = filter_statutory_leakage(d["text"])
        if new_text is None:
            continue
        if new_text != d["text"]:
            d["text"] = new_text
            d["id"] = d["id"] + "-cut"
        filtered_docs.append(d)

    return filtered_docs


def fetch_day(date_str: str) -> list[dict]:
    granules = fetch_day_granules(date_str)
    if not granules:
        return []

    by_chamber: dict[str, list[tuple[str, str]]] = {"house": [], "senate": []}
    for g in granules:
        if TITLE_EXCLUDE_RE.search(g.title):
            continue
        raw_html = get_text(g.htm_url)
        if not raw_html:
            continue
        cleaned = clean_granule_text(raw_html)
        if not is_speech(cleaned):
            continue
        chamber = "house" if g.part == "House" else "senate"
        by_chamber[chamber].append((cleaned, g.htm_url))
        time.sleep(0.05)

    docs = []
    for chamber, leaves in by_chamber.items():
        docs.extend(leaves_to_docs(leaves, date_str, chamber))
    return docs


def build_slice_over_dates(
    dates: list[Date], total_so_far: int, target_bytes: int, stop_at_target: bool
) -> tuple[list[dict], dict[str, int], int]:
    all_docs: list[dict] = []
    per_date: dict[str, int] = {}
    total = total_so_far
    for d in dates:
        date_str = d.isoformat()
        docs = fetch_day(date_str)
        per_date[date_str] = len(docs)
        day_bytes = sum(len(x["text"].encode("utf-8")) for x in docs)
        print(f"  {date_str}: {len(docs)} docs, {day_bytes} bytes")
        all_docs.extend(docs)
        total += day_bytes
        if stop_at_target and total >= target_bytes:
            print(f"  reached target of {target_bytes} bytes, stopping collection")
            break
    return all_docs, per_date, total


def write_jsonl(docs: list[dict], out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    with out_path.open("w", encoding="utf-8") as f:
        for d in docs:
            line = json.dumps(d, ensure_ascii=False)
            f.write(line + "\n")
            total_bytes += len(line.encode("utf-8")) + 1
    return total_bytes


def quality_check(docs: list[dict], total_bytes: int, per_date: dict[str, int]) -> None:
    print("\n=== QUALITY CHECK ===")
    print(f"Doc count: {len(docs)}")
    print(f"Total bytes: {total_bytes} ({total_bytes / 1024 / 1024:.2f} MB)")

    print("\nPer-date doc counts:")
    for k in sorted(per_date):
        print(f"  {k}: {per_date[k]}")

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

    tag_hits = [d["id"] for d in docs if TAG_RE.search(d["text"])]
    print(f"\nDocs with leftover angle-bracket markup: {len(tag_hits)} {tag_hits[:5]}")
    bracket_hits = [d["id"] for d in docs if re.search(r"^\s*\[Page ", d["text"], re.MULTILINE)]
    print(f"Docs with leftover page-header artifacts: {len(bracket_hits)} {bracket_hits[:5]}")

    print("\n--- Top 5 documents by residual statutory-marker fraction (post-filter) ---")
    ranked = sorted(docs, key=lambda d: statutory_fraction(d["text"]), reverse=True)[:5]
    for d in ranked:
        frac = statutory_fraction(d["text"])
        print(f"\n{d['id']} | statutory_fraction={frac:.3f} | len={len(d['text'])}")
        print(d["text"][:300])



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
    print(f"Building Congressional Record slice for {START_DATE} .. {END_DATE}")
    # Process the full primary window without an early stop: the post-chunk
    # statutory-leakage filter can shrink or drop documents unpredictably,
    # so we can't tell if we've hit the byte target until the whole window
    # (all available session days) has been processed.
    docs, per_date, total = build_slice_over_dates(
        list(daterange(START_DATE, END_DATE)), 0, TARGET_BYTES, stop_at_target=False
    )

    if total < TARGET_BYTES:
        print(
            f"\nPrimary window ({START_DATE}..{END_DATE}) yielded only "
            f"{total} bytes after leakage filtering (<{TARGET_BYTES}); "
            f"extending window backward up to 30 days."
        )
        extend_end = START_DATE - timedelta(days=1)
        extend_start = Date(2026, 6, 1) if tag == "2026-07" else START_DATE - timedelta(days=30)
        extend_dates = list(daterange(extend_start, extend_end))
        extend_dates.reverse()  # walk backward from just before the primary window
        extra_docs, extra_per_date, total = build_slice_over_dates(
            extend_dates, total, TARGET_BYTES, stop_at_target=True
        )
        docs.extend(extra_docs)
        per_date.update(extra_per_date)
        print(f"Window extended to include {extend_start}..{extend_end} (partial, as needed).")

    raw_bytes = sum(len(d["text"].encode("utf-8")) for d in docs)
    print(f"\nCollected: {len(docs)} docs, {raw_bytes} bytes ({raw_bytes/1024/1024:.2f} MB)")

    out_path = OUT_DIR / f"congressional_{tag}.jsonl"
    total_bytes = write_jsonl(docs, out_path)
    print(f"\nWrote {len(docs)} docs, {total_bytes} bytes ({total_bytes/1024/1024:.2f} MB) to {out_path}")
    quality_check(docs, total_bytes, per_date)


if __name__ == "__main__":
    main()
