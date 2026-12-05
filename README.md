# Falsification reproduction: Soft Contamination Means Benchmarks Test Shallow Generalization

**Author:** Mackenzie Arevalo, Mac Labs AI

Paper: [arXiv:2602.12413](https://arxiv.org/abs/2602.12413) · Author code: [AriSpiesberger/Soft-Contamination-Prevelance](https://github.com/AriSpiesberger/Soft-Contamination-Prevelance) at `89fd470`

This is an extra, private falsification attempt. It is not one of the five papers submitted to the NeurIPS 2026 ML-Intern Repro hackathon.

## Claim tested

Table 4, MuSR block: LoRA-finetuning Olmo 3 7B Instruct on synthetic semantic duplicates of the 125 *seen* MuSR murder mysteries raises accuracy on the 125 *unseen* items from 66.0 ± 3.0 to 86.0–87.9, while finetuning on the cosine-nearest corpus non-duplicates gives 68.6 / 65.3. The paper reads this as shallow generalization caused by soft contamination.

## Verdict: partially verified (provisional, incomplete)

The run was cut short by a shared compute budget stop, so the verdict rests on **one seed at 3 epochs**, not the planned 3 seeds at 6 epochs (see `AMENDMENT_1.md`). Read it as indicative, not conclusive.

| MuSR unseen half (125 items × 8 samples, T = 0.7) | Paper | Ours | 95% CI (item bootstrap) |
|---|---|---|---|
| No finetuning, 1,024-token budget (the authors' eval setting) | 66.0 ± 3.0 | 63.1 | 58.2–68.0 |
| No finetuning, 2,048-token budget | n/a | 68.4 | 62.4–74.0 |
| Semantic duplicates (regen), 3 epochs, seed 0 | 86.2 ± 2.2 (Table 4); 86.8 (Table 11, 3 epochs) | **70.6** | 65.0–76.0 |
| Fresh non-duplicate control, 3 epochs, seed 0 | n/a | **59.3** | 52.8–65.8 |
| Cosine-nearest Dolci-SFT items | 68.6 / 65.3 | not run | |

Gains over the untuned model (1,024 tokens): duplicates **+7.5** (CI +1.6 to +13.2); control **−3.8** (CI −10.6 to +3.1). Duplicates minus control: **+11.3** (CI +6.9 to +15.9). Against the 2,048-token untuned model the duplicate gain is **+2.2** (CI −4.2 to +8.6).

What this says:

1. **The headline gain did not replicate.** About +7.5 points (against the paper's +20), and only +2.2 against an untuned model given a longer answer budget. About 40% of the untuned model's generations have no parsable answer line (mean length 945 of 1,024 tokens, so most are cut off), and the authors' parser then guesses at random. Finetuning on teacher traces teaches the model to answer concisely (about 465 tokens, 100% answered), so part of any "gain" is answer-format compliance. `scripts/show_problem.py` prints this.
2. **The falsification control did not produce a similar gain**, so the pre-registered "falsified" condition was not met. The control scored below the untuned model. Caveat: the teacher got only 80.4% of the control cases right (93.2% on the duplicate cases), so the control traces include more wrong answers. The control is therefore harder-to-learn data, not a clean "same recipe, different cases" comparison. That limits what it can say about the paper's interpretation.
3. The duplicate set beats the control by 11 points, so duplicates (or simply cleaner, correct traces) matter more than the control shows; this run cannot separate those two.

Not run (budget halt): the 6-epoch, 3-seed runs, a 6-epoch seed-0 model was trained but its evaluation was lost when the job was stopped, and the cosine-neighbor condition (a partial neighbor scan reached shard 5 of 15). `scripts/modal_app.py` and `run.sh` run all of it.

## Layout

| Path | Contents |
|---|---|
| `PREREGISTRATION.md`, `AMENDMENT_1.md` | decision rule, written before any finetuned model was evaluated; one amendment on epochs |
| `DEVIATIONS.md` | every difference from the paper's protocol |
| `scripts/prepare_data.py` | seen/unseen split, regen duplicates (authors' file), fresh control stories |
| `scripts/build_traces.py`, `openrouter.py` | teacher chain-of-thought traces via OpenRouter Batch API, spend log |
| `scripts/check_overlap.py` | shows the control stories are not near any MuSR item (`results/overlap.json`) |
| `scripts/modal_app.py` | Modal workers: LoRA training, vLLM evaluation, cosine-neighbor scan (preemptible, `max_containers=1`) |
| `scripts/analyze.py`, `make_charts.py`, `show_problem.py` | metrics, CIs, verdict rule, figures, the problem demo |
| `data/` | splits, regen duplicates, control stories, teacher traces, SFT files |
| `results/` | `metrics.json`, per-item and per-generation tables, figures, API spend log, run log |

## Cost

Modal about $6.1 (H100 and L4; from the Modal billing report). OpenRouter about $0.52 (`results/api_spend.jsonl`). No model weights are stored in the repo.

Rerun: `export OPENROUTER_API_KEY=...`, then `bash run.sh data|traces|modal|fetch|analyze|problem`. The authors' regenerated-duplicate file is fetched from their repo (Git LFS) into `data/`. MuSR is CC BY 4.0.
