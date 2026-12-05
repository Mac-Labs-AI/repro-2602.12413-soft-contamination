# Decision rule (written before any finetuned model was evaluated)

Written Sat Dec 5, 2026, 2:35 PM ET, before the first training run. Not edited after results.

**Claim tested** (Table 4, MuSR block): LoRA-finetuning Olmo 3 7B Instruct on semantic duplicates of the 125 seen
MuSR murder mysteries raises accuracy on the 125 unseen items from 66.0 ± 3.0 to 86.0–87.9, while the
cosine-nearest corpus non-duplicates give 68.6 / 65.3. The paper reads the unseen gain as *shallow
generalization from soft contamination*.

**Falsification control.** Same recipe, same teacher, same number of training examples (250 = 125 cases x 2
stories), but the cases are freshly generated MuSR-style murder mysteries that are not derived from any MuSR item.

Let G_dup and G_ctrl be the unseen-half gains over the untuned model (mean of 3 seeds, 8 samples per item at
T = 0.7), and D = G_dup − G_ctrl, with a 95% CI from a paired item bootstrap pooled over seeds.

- **Verified**: G_dup ≥ 10 pp, and D ≥ 10 pp with its CI excluding 0 (duplicates beat a matched non-duplicate control).
- **Falsified (interpretation)**: G_dup ≥ 10 pp but G_ctrl is similar: D < 5 pp or D's CI includes 0. The unseen
  gain then does not need duplicates; it is task-format learning from MuSR-style data with teacher CoT.
- **Partially verified**: anything in between (for example, a real duplicate advantage smaller than the headline
  gap, or a numeric replication failure of the headline gain itself, G_dup < 10 pp).

Seen-half accuracy, the cosine-neighbor condition, and per-seed numbers are reported either way.
