#!/usr/bin/env bash
set -euo pipefail
python -m src.models.phase2_rankers
python -m src.eval.phase2 --max-users "${EVAL_USERS:-2000}"
