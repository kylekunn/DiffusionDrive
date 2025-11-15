#!/usr/bin/env bash

# Metric caching script for PDMS evaluation.
# NOTE: This file must use Unix LF line endings to avoid $'\r': command not found errors.

set -e

export NAVSIM_EXP_ROOT="/home/kun/code/DiffusionDrive/experiments"
export OPENSCENE_DATA_ROOT="/home/kun/code/DiffusionDrive/data"
export NUPLAN_MAPS_ROOT="/home/kun/code/DiffusionDrive/data/maps"

TRAIN_TEST_SPLIT="navtest"
CACHE_PATH="${NAVSIM_EXP_ROOT}/metric_cache"

python navsim/planning/script/run_metric_caching.py \
  train_test_split="${TRAIN_TEST_SPLIT}" \
  cache.cache_path="${CACHE_PATH}"


