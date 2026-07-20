"""Generate/update data/slices/MANIFEST.json — versioned record of every slice.

Each slice entry: version (bumped when content hash changes), sha256, doc
count, bytes, date window (from the data itself), builder script, created_at.
Run after building or modifying any slice.
"""
import hashlib
import json
import time
from pathlib import Path

SLICES = Path("data/slices")
MANIFEST = SLICES / "MANIFEST.json"

BUILDERS = {
    "congressional": "data/congressional.py",
    "hansard": "data/hansard.py",
    "code_gentoo": "data/code_commits.py",
}

manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {"slices": {}}

for path in sorted(SLICES.glob("*.jsonl")):
    docs = [json.loads(line) for line in path.open()]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    dates = sorted(d["date"] for d in docs)
    stem = path.stem
    builder = next((b for k, b in BUILDERS.items() if stem.startswith(k)), None)
    entry = manifest["slices"].get(stem)
    if entry and entry["sha256"] == digest:
        continue  # unchanged
    version = (entry["version"] + 1) if entry else 1
    manifest["slices"][stem] = {
        "version": version,
        "sha256": digest,
        "docs": len(docs),
        "bytes": sum(len(d["text"].encode()) for d in docs),
        "window": [dates[0], dates[-1]],
        "builder": builder,
        "updated_at": time.strftime("%Y-%m-%d"),
    }
    print(f"{stem}: v{version} ({len(docs)} docs, {digest[:12]})")

MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
print(f"wrote {MANIFEST}")
