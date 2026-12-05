"""Metrics, CIs and the pre-registered verdict from the raw eval files.

  python scripts/analyze.py results/raw/evals      # writes results/metrics.json, results/per_item_correct.csv

Per run: accuracy (%) over 125 items x 8 samples; paper-style SE = sqrt(p(1-p)/125) (Appendix A.4).
Per condition: mean over seeds with a seed-level 95% t-interval (df = n_seeds - 1), and an item bootstrap
95% CI (10,000 resamples of the 125 items, per-item accuracy averaged over seeds and samples).
Gains and D = G_dup - G_ctrl use a paired item bootstrap (same resampled items for every condition).
"""
import csv, json, sys
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PAPER = {"base": {"unseen": 66.0}, "regen": {"seen": 85.8, "unseen": 86.2}, "cosine": {"unseen": 68.6}}
CONDS = ["base", "base2048", "regen", "control", "cosine", "regenok", "controlok", "regen_3ep", "control_3ep"]
B = 10000


def load(d):
    runs = {}
    for f in sorted(Path(d).glob("*.json")):
        name = f.stem
        if name.startswith("smoke"):
            continue
        if name.startswith("base"):
            cond, seed = ("base" if name == "base" else "base2048"), 0
        else:
            cond, seed = name.rsplit("_s", 1)[0], int(name.rsplit("_s", 1)[1])
            # 6-epoch runs (primary, Table 6) are tagged _e6; untagged runs are the 3-epoch (Table 11) setting
            cond = cond[:-3] if cond.endswith("_e6") else cond + "_3ep"
        j = json.loads(f.read_text())
        runs.setdefault(cond, {})[seed] = {sp: {r["idx"]: np.mean(r["correct"]) for r in recs} for sp, recs in j["raw"].items()}
        runs[cond][seed]["_parse"] = {sp: j["summary"][sp]["parse_rate"] for sp in j["raw"]}
        runs[cond][seed]["_ntok"] = {sp: float(np.mean([t for r in recs for t in r["n_tokens"]])) for sp, recs in j["raw"].items()}
    return runs


def main(d):
    runs = load(d)
    rng = np.random.default_rng(0)
    out = {"conditions": {}, "paper": PAPER}
    mats = {}
    for sp in ("seen", "unseen"):
        idxs = sorted(next(iter(runs["base"].values()))[sp])
        boot = rng.integers(0, len(idxs), size=(B, len(idxs)))
        for c in CONDS:
            if c not in runs:
                continue
            seeds = sorted(runs[c])
            M = np.array([[runs[c][s][sp][i] for i in idxs] for s in seeds])  # seeds x items
            mats[(c, sp)] = M
            accs = 100 * M.mean(1)
            m = accs.mean()
            if len(seeds) > 1:
                h = stats.t.ppf(0.975, len(seeds) - 1) * accs.std(ddof=1) / np.sqrt(len(seeds))
                seed_ci = [m - h, m + h]
            else:
                seed_ci = None
            item = 100 * M.mean(0)
            bm = item[boot].mean(1)
            p = m / 100
            out["conditions"].setdefault(c, {})[sp] = dict(
                mean=m, per_seed=accs.tolist(), seeds=seeds, seed_t95=seed_ci,
                item_boot95=[float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
                paper_style_se=100 * np.sqrt(p * (1 - p) / len(idxs)),
                parse_rate=float(np.mean([runs[c][s]["_parse"][sp] for s in seeds])),
                mean_gen_tokens=float(np.mean([runs[c][s]["_ntok"][sp] for s in seeds])))
        base_item = 100 * mats[("base", sp)].mean(0)
        gains = {}
        for c in ("regen", "control", "cosine", "regenok", "controlok", "regen_3ep", "control_3ep"):
            if (c, sp) not in mats:
                continue
            diff = 100 * mats[(c, sp)].mean(0) - base_item
            bd = diff[boot].mean(1)
            gains[c] = dict(gain=float(diff.mean()), boot95=[float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))],
                            per_seed=[float(100 * mats[(c, sp)][k].mean() - base_item.mean()) for k in range(len(mats[(c, sp)]))])
            if ("base2048", sp) in mats:  # secondary: gain over the untuned model given the same 2,048-token budget
                d2 = 100 * mats[(c, sp)].mean(0) - 100 * mats[("base2048", sp)].mean(0)
                b2 = d2[boot].mean(1)
                gains[c]["gain_vs_base_2048tok"] = dict(gain=float(d2.mean()), boot95=[float(np.percentile(b2, 2.5)), float(np.percentile(b2, 97.5))])
        for suffix in ("", "ok_", "_3ep"):
            suffix = suffix.strip("_") if suffix == "ok_" else suffix
            a, b = "regen" + suffix, "control" + suffix
            if (a, sp) in mats and (b, sp) in mats:
                D = 100 * mats[(a, sp)].mean(0) - 100 * mats[(b, sp)].mean(0)
                bD = D[boot].mean(1)
                gains["D_regen_minus_control" + suffix] = dict(
                    D=float(D.mean()), boot95=[float(np.percentile(bD, 2.5)), float(np.percentile(bD, 97.5))],
                    wilcoxon_p=float(stats.wilcoxon(D).pvalue) if np.any(D) else 1.0)
        out.setdefault("gains", {})[sp] = gains

    # pre-registered verdict (PREREGISTRATION.md + AMENDMENT_1.md) on the unseen half. The rule is meant for the
    # 6-epoch, 3-seed runs; if those are missing, it is applied to the 3-epoch seed-0 pair and marked provisional.
    g = out["gains"]["unseen"]
    def rule(suffix):
        Gd, D = g["regen" + suffix]["gain"], g["D_regen_minus_control" + suffix]["D"]
        lo, hi = g["D_regen_minus_control" + suffix]["boot95"]
        if Gd >= 10 and D >= 10 and lo > 0:
            v = "verified"
        elif Gd >= 10 and (D < 5 or lo <= 0 <= hi):
            v = "falsified (interpretation)"
        else:
            v = "partially verified"
        return dict(verdict=v, G_dup=Gd, G_ctrl=g["control" + suffix]["gain"], D=D, D_boot95=[lo, hi])
    for suffix, label in (("", "6 epochs"), ("_3ep", "3 epochs, seed 0 only (provisional)")):
        if "D_regen_minus_control" + suffix in g:
            n = len(g["regen" + suffix]["per_seed"])
            out["verdict"] = dict(rule(suffix), setting=f"{label}, {n} seed(s), all traces")
            break
    if "D_regen_minus_controlok" in g:
        out["sensitivity_correct_only"] = dict(rule("ok"), setting="6 epochs, correct-only traces, N=201 each, seed 0")
    (ROOT / "results/metrics.json").write_text(json.dumps(out, indent=2))
    with (ROOT / "results/per_item_correct.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["condition", "seed", "split", "musr_idx", "accuracy_8_samples"])
        for c in runs:
            for s in sorted(runs[c]):
                for sp in ("seen", "unseen"):
                    for i, a in sorted(runs[c][s][sp].items()):
                        w.writerow([c, s, sp, i, round(float(a), 4)])
    for c, v in out["conditions"].items():
        print(c, {sp: (round(x["mean"], 1), [round(y, 1) for y in x["per_seed"]]) for sp, x in v.items()})
    print(json.dumps(out.get("gains", {}).get("unseen", {}), indent=1)[:1500])
    print(out.get("verdict"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results/raw/evals")
