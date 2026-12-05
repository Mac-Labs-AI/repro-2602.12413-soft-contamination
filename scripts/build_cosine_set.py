"""Turn the cosine-nearest Dolci-Instruct-SFT conversations (modal_app.py::find_neighbors) into the
cosine-neighbor SFT set, data/train_cosine.jsonl, and upload it to the Modal volume (train_sets/cosine.jsonl).
Each example is the conversation's first user turn and first assistant turn (as finetune_musr_only.py
extracts them). The corpus responses are kept as-is (no teacher traces): this is "train on the nearest
non-duplicate corpus items", as in Table 4's cos-similarity rows.
"""
import json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
res = json.loads((ROOT / "data/cosine_neighbors_dolci_sft.json").read_text())
rows = []
for c in res["chosen"]:
    msgs = c["messages"]
    u = next((m for m in msgs if m["role"] == "user" and m.get("content")), None)
    a = next((m for m in msgs if m["role"] == "assistant" and m.get("content")), None)
    if not u or not a:
        continue
    rows.append({"id": f"dolci-{c['id']}", "user": u["content"], "assistant": a["content"], "cos": c["cos"],
                 "query_idx": c["query_idx"], "source": c["source"]})
out = ROOT / "data/train_cosine.jsonl"
with out.open("w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(f"{len(rows)} cosine-neighbor examples; top-1 cos mean {res['top1_cos_mean']:.3f}, max {res['top1_cos_max']:.3f}")
if "--no-upload" not in sys.argv:
    subprocess.run(["modal", "volume", "put", "--force", "softcontam-repro", str(out), "train_sets/cosine.jsonl"], check=True)
