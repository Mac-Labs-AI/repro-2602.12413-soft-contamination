# Falsification reproduction: Soft Contamination Means Benchmarks Test Shallow Generalization

**Author:** Mackenzie Arevalo, Mac Labs AI

Paper: [arXiv:2602.12413](https://arxiv.org/abs/2602.12413) · Author code: [AriSpiesberger/Soft-Contamination-Prevelance](https://github.com/AriSpiesberger/Soft-Contamination-Prevelance) at `89fd470`

This is an extra, private falsification attempt. It is not one of the five papers submitted to the NeurIPS 2026 ML-Intern Repro hackathon. Nothing here is public until the author says otherwise.

- Private GitHub repo: [Mac-Labs-AI/repro-2602.12413-soft-contamination](https://github.com/Mac-Labs-AI/repro-2602.12413-soft-contamination)
- Private Hugging Face Space: [mackenzietechdocs/repro-2602.12413-soft-contamination](https://huggingface.co/spaces/mackenzietechdocs/repro-2602.12413-soft-contamination)
- Private traces dataset: [mackenzietechdocs/repro-2602.12413-soft-contamination-traces](https://huggingface.co/datasets/mackenzietechdocs/repro-2602.12413-soft-contamination-traces)

## Claim tested

Table 4, MuSR block: LoRA-finetuning Olmo 3 7B Instruct on synthetic semantic duplicates of the 125 *seen* MuSR murder mysteries raises accuracy on the 125 *unseen* items from 66.0 ± 3.0 to 86.0–87.9, while finetuning on the cosine-nearest corpus non-duplicates gives 68.6 / 65.3. The paper reads this as shallow generalization caused by soft contamination.

The decision rule is in `PREREGISTRATION.md` (written before any finetuned model was evaluated). The primary setting is 6 epochs and 3 seeds (`AMENDMENT_1.md`). A correct-only, matched-size sensitivity is in `SENSITIVITY_PREREG.md`.

## Verdict: verified

On the pre-registered rule, applied to the 6-epoch, 3-seed, all-traces comparison: the unseen-half gain from semantic duplicates is at least 10 points, and it exceeds the fresh non-duplicate control by at least 10 points with a 95% interval that excludes zero. The correct-only sensitivity, run on seed 0, points the same way, so the headline stays **verified**.

The absolute numbers are lower than Table 4 (ours 80.8 vs. the paper's 86.2 on regen). The cosine-nearest corpus condition was not run (compute cap).

| MuSR unseen half (125 items × 8 samples, T = 0.7) | Paper | Ours | 95% CI |
|---|---|---|---|
| No finetuning, 1,024-token budget (authors' eval setting) | 66.0 ± 3.0 | 63.1 | item bootstrap 58.2–67.9 |
| No finetuning, 2,048-token budget | n/a | 68.4 | 62.4–74.0 |
| Semantic duplicates (regen), 6 epochs, 3 seeds | 86.2 ± 2.2 (Table 4); 86.8 (Table 11, 3 epochs) | **80.8** (seeds 80.7, 79.3, 82.3) | seed *t* 77.0–84.5; item bootstrap 76.3–84.8 |
| Fresh non-duplicate control, 6 epochs, 3 seeds | n/a | **63.1** (seeds 62.8, 63.9, 62.5) | seed *t* 61.2–64.9; item bootstrap 56.9–69.1 |
| Semantic dupes, correct traces only, N = 201, seed 0 | n/a | 78.9 | item bootstrap 74.0–83.5 |
| Fresh control, correct traces only, N = 201, seed 0 | n/a | 61.7 | item bootstrap 55.0–68.3 |
| Cosine-nearest Dolci-SFT items | 68.6 / 65.3 | not run | |

Gains over the untuned 1,024-token model, unseen half:

- Duplicates: **+17.7** (item-bootstrap 95% CI +12.6 to +22.7; per seed +17.6, +16.2, +19.2). Against the 2,048-token untuned model: **+12.4** (CI +6.8 to +18.0).
- Fresh control: **−0.0** (CI −5.8 to +5.7).
- Duplicates minus control: **+17.7** (CI +13.2 to +22.3).
- Correct-only sensitivity, seed 0: duplicates **+15.8** (CI +10.7 to +20.9), control **−1.4** (CI −8.2 to +5.5), difference **+17.2** (CI +11.8 to +22.8).

Seen-half accuracy, 6 epochs, 3 seeds: duplicates 76.8 (seeds 77.4, 77.2, 75.9; seed *t* 74.8–78.9), control 61.3 (61.3, 61.8, 60.8). The paper reported seen and unseen as roughly equal (85.8 / 86.2 for regen). Here unseen is a few points above seen.

A 3-epoch, seed-0 pair (secondary; see `AMENDMENT_1.md`) gave unseen 70.6 for duplicates and 59.3 for the control.

`scripts/show_problem.py` prints accuracy next to the rate of parsable `ANSWER:` lines. About 40% of untuned generations at 1,024 tokens have no parsable answer (mean length 945 tokens). After finetuning, almost every generation answers, in about 440 tokens. That compliance effect is not enough to explain the 6-epoch duplicate gain: the 2,048-token untuned model already answers 98.7% of the time at 68.4, and duplicates still lead it by 12.4 points.

## Layout

| Path | Contents |
|---|---|
| `PREREGISTRATION.md`, `AMENDMENT_1.md`, `SENSITIVITY_PREREG.md` | decision rule and later amendments, all written before the runs they describe |
| `DEVIATIONS.md` | every difference from the paper's protocol |
| `scripts/prepare_data.py` | seen/unseen split, regen duplicates (authors' file), fresh control stories |
| `scripts/build_traces.py`, `openrouter.py` | teacher chain-of-thought traces via OpenRouter Batch API, spend log |
| `scripts/check_overlap.py` | control stories are not near any MuSR item (`results/overlap.json`) |
| `scripts/modal_app.py` | Modal workers: LoRA training, vLLM evaluation, cosine-neighbor scan (preemptible, `max_containers=1`) |
| `scripts/analyze.py`, `make_charts.py`, `show_problem.py` | metrics, CIs, verdict rule, figures, the format-compliance table |
| `data/` | splits, regen duplicates, control stories, teacher traces, SFT files |
| `results/` | `metrics.json`, per-item and per-generation tables, figures, API spend log, run log |

Raw model generations are not in git. They live in the private traces dataset, when uploaded.

## Cost

Modal $16.41 (H100 and L4; from the Modal billing report). OpenRouter $0.52 (`results/api_spend.jsonl`). No model weights are stored in the repo.

Rerun: `export OPENROUTER_API_KEY=...`, then `bash run.sh data|traces|modal|fetch|analyze|problem`. The authors' regenerated-duplicate file is fetched from their repo (Git LFS) into `data/`. MuSR is CC BY 4.0.
