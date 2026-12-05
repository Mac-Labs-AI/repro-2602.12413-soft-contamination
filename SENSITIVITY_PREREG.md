# Sensitivity pre-declaration: control-trace quality (Sat Dec 5, 2026, 4:20 PM ET)

Declared after the 3-epoch seed-0 results and before any further finetuned model was evaluated.

**Confound.** The teacher answered 93.2% of the duplicate cases correctly but only 80.4% of the fresh control cases, so
the control is trained on more wrong-answer traces. The primary comparison keeps all traces (the authors' default).

**Sensitivity set.** Keep only traces whose final answer matches the gold answer, in both sets, then draw the same number of
examples from each (N = 201, the size of the smaller correct-only set; random draw with seed 0). Names: `regenok`, `controlok`.
Same recipe, 6 epochs, seed 0 only (budget).

**Rule.** Same decision rule as `PREREGISTRATION.md`, applied to `regenok` vs `controlok` and reported next to the primary result.
The headline verdict stays tied to the primary (all-traces) comparison; if the sensitivity result points the other way, the
verdict text says so and is called "partially verified" at most.
