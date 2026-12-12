#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
DATASET=${MEFDOCK_TRAIN_DATA:-${CARTESFDOCK_TRAIN_DATA:-}}
ARTIFACTS=${MEFDOCK_TRAIN_ARTIFACTS:-${CARTESFDOCK_TRAIN_ARTIFACTS:-}}
GPUS=${MEFDOCK_GPUS:-${CARTESFDOCK_GPUS:-0}}
: "${DATASET:?Set MEFDOCK_TRAIN_DATA to the training dataset directory}"
: "${ARTIFACTS:?Set MEFDOCK_TRAIN_ARTIFACTS to the prepared artifacts directory}"
DATASET=$(cd "$DATASET" && pwd)
ARTIFACTS=$(cd "$ARTIFACTS" && pwd)
NPROC=$(awk -F, '{print NF}' <<<"$GPUS")
POSES=${MEFDOCK_STAGE2_POSES:-${CARTESFDOCK_STAGE2_POSES:-}}
MANIFESTS=${MEFDOCK_STAGE2_MANIFESTS:-${CARTESFDOCK_STAGE2_MANIFESTS:-}}
: "${POSES:?Set MEFDOCK_STAGE2_POSES to the Stage I training pose root}"
: "${MANIFESTS:?Set MEFDOCK_STAGE2_MANIFESTS to the 2+4 manifest directory}"
POSES=$(cd "$POSES" && pwd)
MANIFESTS=$(cd "$MANIFESTS" && pwd)
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}
export TORCH_NCCL_BLOCKING_WAIT=${TORCH_NCCL_BLOCKING_WAIT:-1}
python -c 'import lightning, torch_geometric' >/dev/null || {
  echo "Activate the MEFDock environment before training." >&2; exit 2; }
CUDA_VISIBLE_DEVICES="$GPUS" python -m torch.distributed.run --standalone --nproc_per_node="$NPROC" \
  scripts/train/train_config.py configs/stage2_train.yaml \
  "log_dir=$ROOT/training_runs" "run_name=stage2_pdbbind2020" \
  "trainer.devices=$NPROC" "data.cache_path=$ARTIFACTS/graphs" \
  "data.split_train=$ARTIFACTS/splits/train.txt" \
  "data.split_val=$ARTIFACTS/splits/val.txt" \
  "data.interaction_cache_root=$DATASET" \
  "data.stage2_initial_pose_root=$POSES" \
  "data.stage2_pose_manifest=$MANIFESTS/{split}_manifest.json" "$@"
