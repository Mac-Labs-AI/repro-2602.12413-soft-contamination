#!/usr/bin/env bash
# Soft Contamination (arXiv 2602.12413), MuSR Table 4 falsification reproduction. See README.md.
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-analyze}"
case "$MODE" in
  data)       python scripts/prepare_data.py --regen-json data/murder_mystery_regenerated_first173.json ;;  # needs OPENROUTER_API_KEY for control stories
  traces)     python scripts/build_traces.py ;;                                                             # needs OPENROUTER_API_KEY
  overlap)    python scripts/check_overlap.py ;;
  neighbors)  (cd scripts && modal run modal_app.py::find_neighbors) && python scripts/build_cosine_set.py ;;
  smoke)      (cd scripts && modal run modal_app.py::smoke) ;;
  modal)      (cd scripts && modal run --detach modal_app.py::main) ;;
  fetch)      mkdir -p results/raw && modal volume get --force softcontam-repro evals results/raw/ ;;
  analyze)    python scripts/analyze.py results/raw/evals && python scripts/export_generations.py && python scripts/make_charts.py ;;
  problem)    python scripts/show_problem.py ;;
  *) echo "usage: run.sh data|traces|overlap|neighbors|smoke|modal|fetch|analyze|problem"; exit 2 ;;
esac
