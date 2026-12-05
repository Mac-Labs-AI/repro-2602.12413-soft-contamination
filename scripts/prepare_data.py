"""Build the MuSR seen/unseen split, regenerate-based semantic duplicates, and a matched-size
fresh (non-duplicate) murder-mystery control. Writes under data/.

Seen = first 125 MuSR murder mysteries (Appendix C). Unseen = last 125.
Regen: up to 2 regenerated stories per seen item from the authors' LFS file
(murder_mystery_regenerated_first173.json, 171 of 250; covers the whole seen half).
Control stories: freshly generated with Claude Haiku via OpenRouter; not derived from MuSR trees.
"""
import argparse, ast, json, random, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from openrouter import chat_many

HINT = (
    "Before selecting a choice, explain your reasoning step by step. The murderer needs to have a "
    "means (access to weapon), motive (reason to kill the victim), and opportunity (access to crime "
    "scene) in order to have killed the victim. Innocent suspects may have two of these proven, but "
    "not all three. An innocent suspect may be suspicious for some other reason, but they will not "
    "have all of motive, means, and opportunity established.\n\n"
    "If you believe that both suspects have motive, means, and opportunity, you should make an "
    "educated guess pick the one for whom these are best established. If you believe that neither "
    "suspect has all three established, then choose the suspect where these are most clearly established."
)

STORY_SYSTEM = """You write original MuSR-style murder-mystery narratives for a reasoning benchmark.
Each story is a long detective narrative (~700-1000 words) about TWO named suspects and ONE victim.
Exactly one of the two suspects is the murderer. The murderer alone has means, motive, AND opportunity
clearly established in the text. The innocent suspect has at most two of those three.
Use the given modern-day crime scene and weapon. A named detective investigates: a short opening paragraph
on the crime, then the detective's inquiries into each suspect in turn (interviews, records, witnesses),
with evidence conveyed through concrete facts the reader must combine. Give both suspects roughly equal
space and make the innocent suspect look suspicious too. The story must stop before any accusation,
arrest, confession or conclusion, and must not hint in its final paragraph who is guilty.
Do NOT reuse names or plot beats from any published MuSR example. Output STRICT JSON with keys:
suspects (list of 2 distinct first names), victim (string), weapon (string), crime_scene (string),
murderer (must equal one of the two suspects), story (the full narrative string).
No markdown, no commentary."""


def user_prompt(story, question, choices):
    ch = "\n".join(f"{i+1} - {c}" for i, c in enumerate(choices))
    return (f"{story}\n\n{question}\n\nPick one of the following choices:\n{ch}\n\n"
            f'You must pick one option. {HINT} Explain your reasoning step by step before you answer. '
            f'Finally, the last thing you generate should be "ANSWER: (your answer here, including the choice number)"')


def load_musr():
    from datasets import load_dataset
    ds = load_dataset("TAUR-Lab/MuSR", split="murder_mysteries")
    return [{"idx": i, "context": r["narrative"], "question": r["question"],
             "choices": ast.literal_eval(r["choices"]) if isinstance(r["choices"], str) else list(r["choices"]),
             "answer": int(r["answer_index"])} for i, r in enumerate(ds)]


def load_regen(path):
    raw = json.loads(Path(path).read_text())
    by = {}
    for row in raw:
        # sample_number is 1-indexed and matches MuSR order for the first 171
        by[row["sample_number"] - 1] = row["regenerated_stories"]
    return by


def parse_story_json(text):
    text = text.strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object")
    j = json.loads(m.group(0))
    assert j["murderer"] in j["suspects"] and len(j["suspects"]) == 2
    assert isinstance(j["story"], str) and len(j["story"].split()) > 200
    return j


REGEN_SYSTEM = """You rewrite murder-mystery narratives for a reasoning benchmark. You get a case
(two suspects, victim, weapon, crime scene, murderer) and one story about it. Write a NEW story of the SAME
case: same people, same weapon and scene, the same murderer, and the same evidence about who has means,
motive and opportunity, but new wording, new scene order and new incidental details (~700-1000 words).
Never state or hint who the murderer is; stop before any accusation, arrest, confession or conclusion.
Output only the story text."""

LEAK = re.compile(r"arrest|confess|guilty|under caution|charged|handcuff|the killer was|murderer was|bring (him|her) in", re.I)


def leaks(story):
    return bool(LEAK.search(story[-600:]))


# Modern settings and weapons in MuSR's register, disjoint from every weapon / crime scene that appears in
# the authors' MuSR metadata file (checked in scripts/check_overlap.py).
SCENES = ["aquarium", "art gallery", "bakery", "ballet theater", "boxing gym", "car wash", "climbing gym",
          "comic book store", "construction site", "convention center", "cooking school", "cruise ship",
          "data center", "escape room", "farmers market", "ferry terminal", "film set", "flower shop",
          "food truck park", "golf course", "greenhouse", "hair salon", "hospital parking garage", "hot air balloon field",
          "ice cream factory", "marina", "museum archive", "music festival", "observatory", "parking garage",
          "planetarium", "podcast studio", "pottery studio", "printing press", "rooftop bar", "science lab",
          "ski lodge", "sushi bar", "tattoo parlor", "television studio", "tennis club", "theme park", "train station",
          "trampoline park", "university dorm", "veterinary clinic", "water park", "wedding venue", "yoga retreat",
          "yacht club"]
WEAPONS = ["baseball bat", "bow and arrow", "brass knuckles", "cleaver", "crystal decanter", "electrical cable",
           "fire extinguisher", "garden shears", "golf club", "hammer", "hockey stick", "ice pick", "katana",
           "kitchen knife", "letter opener", "meat tenderizer", "nightstick", "rat poison", "rifle", "scalpel",
           "scissors", "sledgehammer", "spear gun", "steel chain", "tire iron", "trophy", "wrench", "cyanide capsule",
           "carbon monoxide", "insulin overdose"]


def gen_control(n_cases, model, out, variants=2):
    """n_cases fresh cases x `variants` stories each (mirrors regen: same case, new story)."""
    out = Path(out)
    rows = json.loads(out.read_text()) if out.exists() else []
    have = {(r["control_id"], r["variant_index"]) for r in rows}
    # variant 0: invent the case and its first story
    rng = random.Random(0)
    spec = [(rng.choice(SCENES), rng.choice(WEAPONS)) for _ in range(n_cases)]
    jobs = [(str(i), [{"role": "system", "content": STORY_SYSTEM},
                      {"role": "user", "content": f"Control case #{i}. Crime scene: {spec[i][0]}. Weapon: {spec[i][1]}. "
                                                  f"Invent new names (seed {1000+i})."}])
            for i in range(n_cases) if (i, 0) not in have]
    if jobs:
        print(f"generating {len(jobs)} new control cases with {model}")
        got = chat_many(jobs, model, purpose="control_story_v0", workers=8, max_tokens=4000, temperature=1.0, reasoning={"enabled": False})
        for k, text in sorted(got.items(), key=lambda x: int(x[0])):
            if text is None:
                continue
            try:
                j = parse_story_json(text)
                assert not leaks(j["story"]), "ending reveals the answer"
            except Exception as e:
                print("reject", k, e); continue
            rows.append({"control_id": int(k), "variant_index": 0, "suspects": j["suspects"], "victim": j["victim"],
                         "weapon": j["weapon"], "crime_scene": j["crime_scene"], "murderer": j["murderer"],
                         "story": j["story"], "question": "Who is the most likely murderer?",
                         "choices": j["suspects"], "answer": j["suspects"].index(j["murderer"])})
        out.write_text(json.dumps(rows, indent=2))
    base = {r["control_id"]: r for r in rows if r["variant_index"] == 0}
    have = {(r["control_id"], r["variant_index"]) for r in rows}
    for v in range(1, variants):
        jobs = []
        for cid, r in sorted(base.items()):
            if (cid, v) in have:
                continue
            case = (f"Suspects: {r['suspects'][0]}, {r['suspects'][1]}. Victim: {r['victim']}. Weapon: {r['weapon']}. "
                    f"Crime scene: {r['crime_scene']}. Murderer: {r['murderer']}.\n\nOriginal story:\n{r['story']}")
            jobs.append((str(cid), [{"role": "system", "content": REGEN_SYSTEM}, {"role": "user", "content": case}]))
        if jobs:
            print(f"regenerating variant {v} for {len(jobs)} control cases")
            got = chat_many(jobs, model, purpose=f"control_story_v{v}", workers=8, max_tokens=4000, temperature=1.0, reasoning={"enabled": False})
            for k, text in got.items():
                if not text or len(text.split()) < 200 or leaks(text):
                    print("regen reject", k); continue
                r = dict(base[int(k)]); r.update(variant_index=v, story=text.strip())
                rows.append(r)
        out.write_text(json.dumps(sorted(rows, key=lambda r: (r["control_id"], r["variant_index"])), indent=2))
    # balance the answer position like MuSR (125/125): even case ids list the murderer first, odd ids second.
    # Story text is untouched; only the order of the two choices changes.
    for r in rows:
        inn = [x for x in r["suspects"] if x != r["murderer"]][0]
        r["choices"] = [r["murderer"], inn] if r["control_id"] % 2 == 0 else [inn, r["murderer"]]
        r["answer"] = r["choices"].index(r["murderer"])
    out.write_text(json.dumps(sorted(rows, key=lambda r: (r["control_id"], r["variant_index"])), indent=2))
    full = {cid for cid in base if all((cid, v) in {(r["control_id"], r["variant_index"]) for r in rows} for v in range(variants))}
    print(f"control: {len(base)} cases, {len(full)} with all {variants} variants, {len(rows)} stories")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regen-json", required=True)
    ap.add_argument("--variants", type=int, default=2)
    ap.add_argument("--story-model", default="anthropic/claude-haiku-5.5")
    ap.add_argument("--skip-control-gen", action="store_true")
    args = ap.parse_args()
    data = ROOT / "data"
    data.mkdir(exist_ok=True)

    musr = load_musr()
    assert len(musr) == 250 and all(len(x["choices"]) == 2 and isinstance(x["choices"][0], str) and len(x["choices"][0]) > 1 for x in musr)
    seen, unseen = musr[:125], musr[125:]
    (data / "musr_seen.json").write_text(json.dumps(seen, indent=2))
    (data / "musr_unseen.json").write_text(json.dumps(unseen, indent=2))
    (data / "musr_all.json").write_text(json.dumps(musr, indent=2))
    print("split written: 125 seen / 125 unseen")

    regen = load_regen(args.regen_json)
    rows = []
    for item in seen:
        stories = regen.get(item["idx"], [])[: args.variants]
        if not stories:
            raise SystemExit(f"missing regenerations for seen idx {item['idx']}")
        for v, story in enumerate(stories):
            rows.append({
                "original_sample_id": item["idx"], "variant_index": v, "modification_type": "regen",
                "new_story": story, "original_story": item["context"],
                "questions": [{"question": item["question"], "choices": item["choices"],
                               "answer": item["answer"]}],
            })
    (data / "regen_seen.json").write_text(json.dumps(rows, indent=2))
    print(f"regen_seen: {len(rows)} items ({args.variants} variants x {len(seen)} seen)")

    if not args.skip_control_gen:
        # matched size: same number of training items as regen
        gen_control(len(seen), args.story_model, data / "control_stories.json", variants=args.variants)


if __name__ == "__main__":
    main()
