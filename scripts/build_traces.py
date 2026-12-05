"""Teacher CoT traces for the regen-duplicate and fresh-control training sets (OpenRouter Batch API),
then the SFT files data/train_{regen,control}.jsonl in the authors' {user, assistant} format.

Prompt: the authors' generate_answers.py build_user_prompt (no system prompt), max_tokens 2048,
temperature 0.7. All traces are kept (authors' default train_on_correct_only=False); correctness is logged.
"""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_data import user_prompt
from openrouter import batch, chat_many


def parse_answer(output, n):
    """generate_answers.py parse_answer."""
    if output is None:
        return None
    lines = [x.split("answer:")[-1].strip() for x in output.lower().split("\n")
             if "answer:" in x and len(x.split("answer:")[-1].strip()) > 0]
    if lines:
        for i in range(1, n + 1):
            if str(i) in lines[-1]:
                return i
    return None


def items(which):
    if which == "regen":
        for r in json.loads((ROOT / "data/regen_seen.json").read_text()):
            q = r["questions"][0]
            yield (f"regen-{r['original_sample_id']}-{r['variant_index']}", r["new_story"], q["question"], q["choices"],
                   q["answer"], {"original_sample_id": r["original_sample_id"], "variant_index": r["variant_index"]})
    else:
        for r in json.loads((ROOT / "data/control_stories.json").read_text()):
            yield (f"control-{r['control_id']}-{r['variant_index']}", r["story"], r["question"], r["choices"],
                   r["answer"], {"control_id": r["control_id"], "variant_index": r["variant_index"]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="anthropic/claude-haiku-5.5")
    ap.add_argument("--sets", default="regen,control")
    ap.add_argument("--sync", action="store_true", help="use sync calls instead of the Batch API")
    a = ap.parse_args()
    tdir = ROOT / "data/traces"; tdir.mkdir(parents=True, exist_ok=True)
    sdir = ROOT / "results/batch_state"; sdir.mkdir(parents=True, exist_ok=True)
    for which in a.sets.split(","):
        rows = list(items(which))
        reqs = [(cid, [{"role": "user", "content": user_prompt(st, q, ch)}]) for cid, st, q, ch, _, _ in rows]
        if a.sync:
            got = chat_many(reqs, a.model, purpose=f"teacher_{which}", workers=10, max_tokens=2048, temperature=0.7,
                            reasoning={"enabled": False})
        else:
            got, meta = batch(reqs, a.model, purpose=f"teacher_{which}", max_tokens=2048, temperature=0.7,
                              state_file=sdir / f"{which}.json")
        missing = [cid for cid, *_ in rows if not got.get(cid)]
        if missing:
            print(f"{which}: {len(missing)} missing, retrying sync")
            more = chat_many([r for r in reqs if r[0] in missing], a.model, purpose=f"teacher_{which}_retry",
                             workers=8, max_tokens=2048, temperature=0.7, reasoning={"enabled": False})
            got.update({k: v for k, v in more.items() if v})
        n_ok = n_corr = 0
        with (tdir / f"{which}.jsonl").open("w") as ft, (ROOT / f"data/train_{which}.jsonl").open("w") as fs:
            for (cid, st, q, ch, ans, meta_), (_, msgs) in zip(rows, reqs):
                out = got.get(cid)
                pa = parse_answer(out, len(ch))
                rec = {"id": cid, **meta_, "messages": [msgs[0], {"role": "assistant", "content": out}],
                       "gold_answer": ans + 1, "model_answer": pa, "correct": pa == ans + 1,
                       "error": None if out else "missing", "teacher": a.model}
                ft.write(json.dumps(rec) + "\n")
                if out:
                    n_ok += 1; n_corr += rec["correct"]
                    fs.write(json.dumps({"id": cid, "user": msgs[0]["content"], "assistant": out,
                                         "correct": rec["correct"]}) + "\n")
        print(f"{which}: {n_ok}/{len(rows)} traces, teacher accuracy {100*n_corr/max(1,n_ok):.1f}%")


if __name__ == "__main__":
    main()
