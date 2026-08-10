#!/usr/bin/env bash
set -euo pipefail
mkdir -p data/raw
if [[ ! -d data/raw/MINDsmall_train ]]; then
  curl -L --fail --retry 3 -o data/raw/MINDsmall_train.zip 'https://mind201910small.blob.core.windows.net/release/MINDsmall_train.zip'
  unzip -q data/raw/MINDsmall_train.zip -d data/raw/MINDsmall_train
fi
if [[ ! -d data/raw/MINDsmall_dev ]]; then
  curl -L --fail --retry 3 -o data/raw/MINDsmall_dev.zip 'https://mind201910small.blob.core.windows.net/release/MINDsmall_dev.zip'
  unzip -q data/raw/MINDsmall_dev.zip -d data/raw/MINDsmall_dev
fi
