#!/usr/bin/env bash
set -euo pipefail
python -m scripts.benchmark
python -m scripts.ab_simulation
python -m scripts.drift_check
