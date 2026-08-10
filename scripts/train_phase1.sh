#!/usr/bin/env bash
set -euo pipefail
python -m src.data_pipeline
python -m src.models.two_tower --epochs "${EPOCHS:-2}" --max-pairs "${MAX_PAIRS:-50000}"
python -m src.models.ranker
