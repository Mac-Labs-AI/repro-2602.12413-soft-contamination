# Amendment 1 (Sat Dec 5, 2026, 3:23 PM ET): primary training length

`PREREGISTRATION.md` fixed the decision rule but not the number of epochs. The first runs used 3 epochs
(Appendix C, Table 11). After the first finetuned model (regen, seed 0) and the first control (seed 0) were
evaluated, I noticed that the paper's hyperparameter table (Table 6) lists **6 epochs** for MuSR, and Table 4 is the
main experiment. So the primary setting is now **6 epochs** (learning rate 2e-4, LoRA r=16, alpha=32, dropout 0.05).

What was seen before this change (3 epochs, seed 0, unseen half, 8 samples at T=0.7): regen 70.6, fresh control 59.3,
untuned model 63.1 (1,024-token budget) or 68.4 (2,048-token budget). The 3-epoch seed-0 pair is reported as a secondary,
single-seed result next to the 6-epoch runs. The decision rule in `PREREGISTRATION.md` is unchanged and is applied to
the 6-epoch, 3-seed results. Nothing else about the rule, the data, or the control was changed after seeing results.
