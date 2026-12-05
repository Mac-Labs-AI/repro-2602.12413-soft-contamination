"""Check that the fresh control stories are not duplicates of any MuSR murder mystery.

For each training story we report (a) its highest TF-IDF cosine similarity (word 1-2 grams) to any of the
250 original MuSR narratives and to the unseen half specifically, and (b) whether its suspect names,
victim, weapon or crime scene appear in the authors' MuSR metadata. Regen duplicates are the reference:
they should be close to their own source item; control stories should not be close to any item.
Writes results/overlap.json.
"""
import json
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
musr = json.loads((ROOT / "data/musr_all.json").read_text())
regen = json.loads((ROOT / "data/regen_seen.json").read_text())
ctrl = json.loads((ROOT / "data/control_stories.json").read_text())
meta = json.loads((ROOT / "data/murder_mystery_regenerated_first173.json").read_text())

vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True).fit(
    [m["context"] for m in musr] + [r["new_story"] for r in regen] + [c["story"] for c in ctrl])
M = vec.transform([m["context"] for m in musr])
R = vec.transform([r["new_story"] for r in regen])
C = vec.transform([c["story"] for c in ctrl])
sR = (R @ M.T).toarray(); sC = (C @ M.T).toarray()
own = np.array([sR[i, r["original_sample_id"]] for i, r in enumerate(regen)])
unseen = slice(125, 250)

weapons = {m["weapon"].lower() for m in meta}; scenes = {m["crime_scene"].lower() for m in meta}
names = {n.lower() for m in meta for n in m["suspects"]} | {m["victim"].lower() for m in meta}
name_hits = sum(any(n.lower() in names for n in c["suspects"] + [c["victim"].split()[0]]) for c in ctrl if c["variant_index"] == 0)
res = {
    "regen_sim_to_own_source": {"mean": float(own.mean()), "min": float(own.min())},
    "regen_max_sim_to_unseen": {"mean": float(sR[:, unseen].max(1).mean()), "max": float(sR[:, unseen].max())},
    "control_max_sim_to_any_musr": {"mean": float(sC.max(1).mean()), "max": float(sC.max())},
    "control_max_sim_to_unseen": {"mean": float(sC[:, unseen].max(1).mean()), "max": float(sC[:, unseen].max())},
    "control_weapon_in_musr_meta": sum(c["weapon"].lower() in weapons for c in ctrl if c["variant_index"] == 0),
    "control_scene_in_musr_meta": sum(c["crime_scene"].lower() in scenes for c in ctrl if c["variant_index"] == 0),
    "control_cases_sharing_a_first_name_with_musr_meta": name_hits,
    "n_control_cases": sum(c["variant_index"] == 0 for c in ctrl),
    "note": "TF-IDF word 1-2 gram cosine. Metadata covers 171 of 250 MuSR items (authors' file).",
}
(ROOT / "results/overlap.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
