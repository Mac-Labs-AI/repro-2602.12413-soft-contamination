"""Compact per-generation table from the raw eval files (no model text): results/generations.csv.gz."""
import csv, gzip, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
d = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results/raw/evals")
with gzip.open(ROOT / "results/generations.csv.gz", "wt", newline="") as f:
    w = csv.writer(f)
    w.writerow(["condition", "seed", "split", "musr_idx", "sample", "gold", "parsed", "parsed_ok", "correct", "n_tokens"])
    for p in sorted(d.glob("*.json")):
        if p.stem.startswith("smoke"):
            continue
        if p.stem.startswith("base"):
            cond, seed = p.stem, 0
        else:
            cond, seed = p.stem.rsplit("_s", 1)[0], int(p.stem.rsplit("_s", 1)[1])
            cond = cond[:-3] if cond.endswith("_e6") else cond + "_3ep"
        for split, recs in json.loads(p.read_text())["raw"].items():
            for r in recs:
                for k in range(len(r["correct"])):
                    w.writerow([cond, seed, split, r["idx"], k, r["gold"], r["parsed"][k], int(r["parsed_ok"][k]),
                                int(r["correct"][k]), r["n_tokens"][k]])
print("wrote results/generations.csv.gz")
