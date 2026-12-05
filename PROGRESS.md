# Soft Contamination (arXiv 2602.12413) progress

Updated: Sat Dec 5, 2026, 6:20 PM ET (America/New_York).

## Status: primary + sensitivity complete; cosine not run

The live app `ap-m0p2tAN84GvYtDuoWt1m0e` reached `all_done` at 6:13 PM ET and is stopped. Do not relaunch it.

### Unseen-half accuracy (125 items × 8 samples, T = 0.7)

| Run | Unseen / seen | Notes |
|---|---|---|
| base (1,024 tok) | 63.1 / 67.6 | |
| base (2,048 tok) | 68.4 / 68.9 | |
| regen 6ep, 3 seeds | 80.8 (80.7, 79.3, 82.3) / 76.8 | primary |
| control 6ep, 3 seeds | 63.1 (62.8, 63.9, 62.5) / 61.3 | primary |
| regenok 6ep s0 | 78.9 / 76.0 | sensitivity, N=201 |
| controlok 6ep s0 | 61.7 / 58.8 | sensitivity, N=201 |
| regen 3ep s0 | 70.6 / 67.3 | secondary |
| control 3ep s0 | 59.3 / 56.4 | secondary |

**Verdict: verified** (pre-registered rule, 6 epochs, 3 seeds, all traces). Sensitivity points the same way. Cosine-nearest condition was not launched: paper Modal actuals are $16.41, already past the $15 cap, and official-five jobs were still running under the $127 shared stop.

## Budget (6:20 PM ET)

- Modal billing report, this paper, today: $16.41 (this round's app $10.35; earlier apps $6.07).
- OpenRouter: $0.52.
- Shared ledger total after writing actuals: $112.92. Stop: $127.

## Remaining wrap-up

Wrap-up done at 6:22 PM ET. Repo SHA will be updated after this commit. Private Space and traces dataset uploaded and confirmed private (anonymous HTTP 401). Explainer and takeaway left blank. Nothing public.
