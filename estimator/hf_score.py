"""Teacher-forced BPB via HF transformers (for models vLLM mis-serves, e.g. gemma-4).
RUNS ON THE POD. Full docs, chunked; bits = -sum(log2 p) over tokens after the first;
bytes from RAW text. Saves per_doc so CIs match the pipeline schema.

Usage (on pod): python hf_score.py google/gemma-4-31B-it gemma-4-31b-it
Slices are scp'd to /root/slices/. Output: /root/out/<label>__<slice>.json"""
import json, math, os, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HF_ID, LABEL = sys.argv[1], sys.argv[2]
SLICES = ["hansard_2026-07", "congressional_2026-07"]
import os as _os
if _os.environ.get("EXTRA_SLICE"):          # optionally add your own third slice
    SLICES.append(_os.environ["EXTRA_SLICE"])
CTX = 8192
os.makedirs("/root/out", exist_ok=True)

tok = AutoTokenizer.from_pretrained(HF_ID)
model = AutoModelForCausalLM.from_pretrained(HF_ID, torch_dtype=torch.bfloat16, device_map="auto")
model.eval()
print("model loaded", flush=True)


BOS = tok.bos_token_id
assert BOS is not None, "model has no BOS id — review before scoring"


@torch.no_grad()
def doc_bits(text, debug=False):
    ids = tok.encode(text, add_special_tokens=False)   # we manage BOS explicitly
    total = 0.0
    step = CTX - 1
    for s0 in range(0, len(ids) - 1, step):
        window = [BOS] + ids[s0:s0 + step]             # EVERY window gets BOS (gemma explodes without)
        if len(window) < 2:
            break
        x = torch.tensor([window], device=model.device)
        logits = model(x).logits[0, :-1]
        lsm = torch.log_softmax(logits.float(), dim=-1)
        tgt = torch.tensor(window[1:], device=lsm.device)
        lp = lsm.gather(1, tgt.unsqueeze(1)).squeeze(1)
        w_bits = (-lp.sum().item()) / math.log(2)
        total += w_bits
        if debug:
            print(f"    window@{s0}: {w_bits/max(len(window)-1,1):.3f} bits/token", flush=True)
    return total


for slc in SLICES:
    path = f"/root/slices/{slc}.jsonl"
    if not os.path.exists(path):
        print(f"missing {path}, skip"); continue
    docs = [json.loads(l)["text"] for l in open(path)]
    per_doc = []
    for i, t in enumerate(docs):
        b = doc_bits(t, debug=(i == 0))
        per_doc.append({"bits": b, "bytes": len(t.encode("utf-8"))})
        if (i + 1) % 25 == 0:
            print(f"  {slc}: {i+1}/{len(docs)}", flush=True)
    bpb = sum(d["bits"] for d in per_doc) / sum(d["bytes"] for d in per_doc)
    json.dump({"model": LABEL, "slice": slc, "per_doc": per_doc, "bpb": bpb,
               "n": len(per_doc), "scorer": "hf_transformers_bf16"},
              open(f"/root/out/{LABEL}__{slc}.json", "w"))
    print(f"{slc}: BPB={bpb:.3f} n={len(per_doc)}", flush=True)
print("done")
