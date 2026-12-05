"""Show the problem with the Table 4 reading in one screen.

The paper reads the MuSR unseen-half gain from training on semantic duplicates of the seen half as
shallow generalization caused by (soft) contamination. If a matched-size set of brand-new MuSR-style murder
mysteries (no duplicate of any MuSR item), with the same teacher and recipe, gives a similar unseen gain,
the gain does not need duplicates: it is learning the task format and answer style.

Reads results/generations.csv.gz (one row per sampled generation) and prints:
  1. unseen / seen accuracy per condition (mean of seeds) and the gain over the untuned model;
  2. how much of each gain comes from simply finishing with a parsable "ANSWER: n" inside the 1,024-token
     budget (the authors' parser guesses at random when it finds no answer line);
  3. accuracy restricted to generations that did produce an answer.
"""
import csv, gzip
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader(gzip.open(ROOT / "results/generations.csv.gz", "rt")))
agg = defaultdict(lambda: defaultdict(list))
for r in rows:
    k = (r["condition"], r["split"])
    agg[k]["correct"].append(int(r["correct"]))
    agg[k]["parsed"].append(int(r["parsed_ok"]))
    agg[k]["ntok"].append(int(r["n_tokens"]))
    if int(r["parsed_ok"]):
        agg[k]["correct_parsed"].append(int(r["correct"]))

LABEL = {"base": "No finetuning", "base_maxtok2048": "No finetuning, 2,048-token budget",
         "regen_3ep": "  (3-epoch, seed 0) semantic dupes", "control_3ep": "  (3-epoch, seed 0) fresh control",
         "regenok": "Semantic dupes, correct traces only (N=201)", "controlok": "Fresh control, correct traces only (N=201)",
         "regen": "Semantic duplicates of seen half (regen)", "control": "Fresh non-duplicate MuSR-style cases",
         "cosine": "Cosine-nearest Dolci-SFT items"}
mean = lambda x: 100 * sum(x) / len(x) if x else float("nan")
for split in ("unseen", "seen"):
    base = mean(agg[("base", split)]["correct"])
    print(f"\n== MuSR {split} half (125 items x 8 samples, T=0.7; finetuned rows: 3 seeds for regen/control, seed 0 for others) ==")
    print(f"{'condition':44s} {'acc':>6s} {'gain':>6s} {'answered':>9s} {'acc|answered':>13s} {'mean tokens':>12s}")
    for c in ("base", "base_maxtok2048", "regen", "control", "cosine", "regenok", "controlok", "regen_3ep", "control_3ep"):
        a = agg.get((c, split))
        if not a:
            continue
        acc = mean(a["correct"])
        print(f"{LABEL[c]:44s} {acc:6.1f} {acc-base:+6.1f} {mean(a['parsed']):8.1f}% {mean(a['correct_parsed']):13.1f} "
              f"{sum(a['ntok'])/len(a['ntok']):12.0f}")
print("\nRead: if 'Fresh non-duplicate' gains about as much as 'Semantic duplicates', the unseen gain is not evidence of")
print("contamination-driven shallow generalization; much of it is the model learning to finish a short, well-formed answer.")
