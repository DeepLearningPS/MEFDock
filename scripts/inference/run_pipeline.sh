#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

usage() {
  cat <<'EOF'
Usage:
  run_pipeline.sh DATASET_DIR [OUTPUT_DIR] [options]

The input must contain prepared pockets and distance caches. The default output
directory is output/ under the repository root.

Options:
  --gpus GPU_CSV                 GPU IDs (default: 0,1,2,3)
  --batch-size N                 Poses per batch per GPU (default: 8)
  --distance-candidate-selection MODE
                                 model_default (default) or balanced_random
  --rdkit-initial-pose           Use paired RDKit coordinates for distance-cache lookup
  --no-rdkit-initial-pose        Use the cache without paired RDKit coordinates
  --rdkit-initial-pose-mode MODE  paired (default) or single
  --rdkit-initial-pose-root DIR   Directory containing RDKit coordinate sidecars
  -h, --help                     Show this help message

Environment settings:
  MEFDOCK_SAMPLES                Poses per complex (default: 40)
  MEFDOCK_STEPS                  Euler steps per stage (default: 15)

EOF
}

if [[ ${1:-} == "-h" || ${1:-} == "--help" ]]; then usage; exit 0; fi
DATA=${1:?Missing DATASET_DIR; use --help for usage}
shift
OUT="$ROOT/output"
if (($#)) && [[ "$1" != -* ]]; then
  OUT=$1
  shift
fi

POSITIONAL=()
GPUS=""
BATCH_SIZE=8
DISTANCE_CANDIDATE_SELECTION="model_default"
RDKIT_INITIAL_POSE="true"
RDKIT_INITIAL_POSE_ROOT=""
RDKIT_INITIAL_POSE_MODE="paired"
while (($#)); do
  case "$1" in
    --gpus) GPUS=${2:?--gpus requires a value}; shift 2 ;;
    --batch-size) BATCH_SIZE=${2:?--batch-size requires a value}; shift 2 ;;
    --distance-candidate-selection) DISTANCE_CANDIDATE_SELECTION=${2:?--distance-candidate-selection requires a value}; shift 2 ;;
    --rdkit-initial-pose) RDKIT_INITIAL_POSE="true"; shift ;;
    --no-rdkit-initial-pose) RDKIT_INITIAL_POSE="false"; shift ;;
    --rdkit-initial-pose-mode) RDKIT_INITIAL_POSE_MODE=${2:?--rdkit-initial-pose-mode requires a value}; shift 2 ;;
    --rdkit-initial-pose-root) RDKIT_INITIAL_POSE_ROOT=${2:?--rdkit-initial-pose-root requires a value}; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    --) shift; while (($#)); do POSITIONAL+=("$1"); shift; done ;;
    -*) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    *) POSITIONAL+=("$1"); shift ;;
  esac
done

GPUS=${GPUS:-${POSITIONAL[0]:-0,1,2,3}}
LIMIT=${MEFDOCK_LIMIT:-${CARTESFDOCK_LIMIT:-0}}
SAMPLES=${MEFDOCK_SAMPLES:-${CARTESFDOCK_SAMPLES:-40}}
STEPS=${MEFDOCK_STEPS:-${CARTESFDOCK_STEPS:-15}}
STAGE1_EPOCH=${MEFDOCK_STAGE1_EPOCH:-${CARTESFDOCK_STAGE1_EPOCH:-200}}
STAGE2_EPOCH=${MEFDOCK_STAGE2_EPOCH:-${CARTESFDOCK_STAGE2_EPOCH:-40}}
MODEL1_CKPT=${MEFDOCK_MODEL1_CKPT:-${CARTESFDOCK_MODEL1_CKPT:-$ROOT/checkpoints/model1.pt}}
MODEL2_CKPT=${MEFDOCK_MODEL2_CKPT:-${CARTESFDOCK_MODEL2_CKPT:-$ROOT/checkpoints/model2.pt}}
MODEL1_CONFIG=${MEFDOCK_MODEL1_CONFIG:-${CARTESFDOCK_MODEL1_CONFIG:-$ROOT/checkpoints/model1.yml}}
MODEL2_CONFIG=${MEFDOCK_MODEL2_CONFIG:-${CARTESFDOCK_MODEL2_CONFIG:-$ROOT/checkpoints/model2.yml}}
DATA=$(cd "$DATA" && pwd)
for asset in "$MODEL1_CKPT" "$MODEL2_CKPT" "$MODEL1_CONFIG" "$MODEL2_CONFIG"; do
  if [[ ! -f "$asset" ]]; then
    printf 'Missing required model file: %s\nSee the model files section of README.md.\n' "$asset" >&2
    exit 2
  fi
done
MODEL1_CKPT=$(realpath "$MODEL1_CKPT")
MODEL2_CKPT=$(realpath "$MODEL2_CKPT")
MODEL1_CONFIG=$(realpath "$MODEL1_CONFIG")
MODEL2_CONFIG=$(realpath "$MODEL2_CONFIG")
if [[ -n "$RDKIT_INITIAL_POSE_ROOT" ]]; then
  RDKIT_INITIAL_POSE_ROOT=$(realpath "$RDKIT_INITIAL_POSE_ROOT")
fi
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
MEFDOCK_DISTANCE_MODEL_ROOT=${MEFDOCK_DISTANCE_MODEL_ROOT:-${CARTESFDOCK_DISTANCE_MODEL_ROOT:-${IFMDOCK_DISTANCE_MODEL_ROOT:-$ROOT/MEFDock/utils/third_party/distance_model}}}
MEFDOCK_DISTANCE_MODEL_ROOT=$(realpath "$MEFDOCK_DISTANCE_MODEL_ROOT")
export MEFDOCK_DISTANCE_MODEL_ROOT
python - "$MODEL1_CKPT" "$MODEL1_CONFIG" "$STAGE1_EPOCH" \
  "$MODEL2_CKPT" "$MODEL2_CONFIG" "$STAGE2_EPOCH" <<'PY'
import sys
import torch
import MEFDock  # Registers legacy module names used by saved artifacts.
from omegaconf import OmegaConf

for model_number, offset, source_mode in ((1, 1, "gaussian"), (2, 4, "stage2_pose")):
    checkpoint, config_path, expected_epoch = sys.argv[offset:offset + 3]
    config = OmegaConf.load(config_path)
    actual_mode = config.transforms.get("cartesian_source_mode", "stage2_pose")
    if not config.transforms.get("cartesian_flow", False) or not config.model.get("cartesian_refinement", False):
        raise SystemExit(f"model{model_number}: checkpoint configuration is not Cartesian flow")
    if actual_mode != source_mode:
        raise SystemExit(f"model{model_number}: expected Cartesian source {source_mode}, got {actual_mode}")
    actual_epoch = torch.load(checkpoint, map_location="cpu", weights_only=False).get("epoch")
    if actual_epoch != int(expected_epoch):
        raise SystemExit(f"model{model_number}: expected epoch {expected_epoch}, got {actual_epoch}")
PY
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
cd "$ROOT"

# Stage I uses Cartesian Gaussian flow sampling.
STAGE1_EXTRA=()
if [[ "$RDKIT_INITIAL_POSE" == "true" ]]; then
  STAGE1_EXTRA+=(--rdkit-initial-pose --rdkit-initial-pose-mode "$RDKIT_INITIAL_POSE_MODE")
else
  STAGE1_EXTRA+=(--no-rdkit-initial-pose)
fi
if [[ -n "$RDKIT_INITIAL_POSE_ROOT" ]]; then
  STAGE1_EXTRA+=(--rdkit-initial-pose-root "$RDKIT_INITIAL_POSE_ROOT")
fi
python scripts/inference/evaluate_rigid_pocket_posebusters.py \
  --epoch "$STAGE1_EPOCH" --run-dir "$ROOT/checkpoints" --checkpoint "$MODEL1_CKPT" \
  --model-config "$MODEL1_CONFIG" \
  --data-dir "$DATA" --output-root "$OUT/stage1" --samples-per-complex "$SAMPLES" \
  --inference-steps "$STEPS" --batch-size "$BATCH_SIZE" --gpu-ids "$GPUS" \
  --limit-complexes "$LIMIT" --distance-candidate-selection "$DISTANCE_CANDIDATE_SELECTION" \
  "${STAGE1_EXTRA[@]}" --no-update-best-model --force
S1=$(printf '%s/stage1/epoch_%04d' "$OUT" "$STAGE1_EPOCH")

# Stage 2: Cartesian local flow.  Quick geometry/contact checks are recorded by
# the refiner but do not replace Stage-2 coordinates unless the legacy opt-in
# flag --quick-physical-fallback is passed directly to that script.
S2=$(printf '%s/stage2/epoch_%04d' "$OUT" "$STAGE2_EPOCH")
mkdir -p "$S2/predictions" "$S2/model"
cp "$S1/inputs.csv" "$S2/inputs.csv"
cp "$MODEL2_CKPT" "$S2/model/checkpoint.pt"
cp "$MODEL2_CONFIG" "$S2/model/model_parameters.yml"
IFS=',' read -ra GPU_ARRAY <<<"$GPUS"
PIDS=()
for SHARD in "${!GPU_ARRAY[@]}"; do
  CUDA_VISIBLE_DEVICES=${GPU_ARRAY[$SHARD]} python scripts/inference/refine_posebusters.py \
    --inputs "$S2/inputs.csv" --initial-root "$S1/predictions" \
    --output-root "$S2/predictions" --model-dir "$S2/model" \
    --checkpoint "$S2/model/checkpoint.pt" --steps "$STEPS" --pose-batch-size "$BATCH_SIZE" \
    --distance-candidate-selection "$DISTANCE_CANDIDATE_SELECTION" \
    --no-physical-fallback \
    ${RDKIT_INITIAL_POSE_ROOT:+--rdkit-initial-pose-root "$RDKIT_INITIAL_POSE_ROOT"} \
    --shard-index "$SHARD" --num-shards "${#GPU_ARRAY[@]}" \
    >"$S2/refine_gpu_${GPU_ARRAY[$SHARD]}.log" 2>&1 & PIDS+=("$!")
done
for PID in "${PIDS[@]}"; do wait "$PID"; done
python scripts/inference/evaluate_rigid_pocket_posebusters.py \
  --epoch "$STAGE2_EPOCH" --run-dir "$ROOT/checkpoints" --checkpoint "$MODEL2_CKPT" \
  --data-dir "$DATA" --output-root "$OUT/stage2" --samples-per-complex "$SAMPLES" \
  --inference-steps "$STEPS" --limit-complexes "$LIMIT" --export-only --no-update-best-model --force

# Export Model-2 candidates unchanged.  No external scorer is used and record
# order is the model/sampler order, not a ranking.
python scripts/inference/export_model2_poses.py \
  --epoch-dir "$S2" --data-dir "$DATA" --output-dir "$OUT/final_poses"
echo "Final Model-2 poses: $OUT/final_poses"
