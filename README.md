# MEFDock

MEFDock uses two equivariant Cartesian flows for protein–ligand docking in a fixed pocket. Stage I generates poses from a pocket-centered Gaussian distribution. Stage II learns geometric corrections from Stage I predictions.

![MEFDock model architecture](Figure1_MEFDock_framework.png)

Figure 1. MEFDock framework, showing pose generation, geometric refinement, and candidate scoring.

This repository provides preprocessing, training, inference, and evaluation utilities for the docking workflow.

## Installation

Use Linux with Bash, Conda, and an NVIDIA GPU. The installer specifies Python 3.10, PyTorch 2.4.1 with CUDA 12.4, and matching PyTorch Geometric extensions.

~~~bash
bash install_MEFDock_merged_fixed_v4.sh
conda activate MEFDock
python -c "import MEFDock; print(MEFDock.__version__)"
bash scripts/inference/run_pipeline.sh --help
~~~

Run the commands from the repository root. If a Conda environment named `MEFDock` already exists, pass a new name to the installer and activate that name. The package is installed as `mefdock` and imported as `MEFDock`. See the [PyTorch installation instructions](https://docs.pytorch.org/get-started/previous-versions/#v241) and the [PyG wheel index](https://data.pyg.org/whl/).

The legacy geometry utilities generate SO(3) and torus lookup tables in the working directory. Before running multiple processes in a clean checkout, initialize the caches once with `python -c "from MEFDock.geometry.manifolds import so3, torus"`. These caches occupy approximately 415 MiB of disk space and are excluded from Git.

## Model files

Keep the YAML configurations in `checkpoints/` and place the trusted weights as follows.

| File | Purpose |
| --- | --- |
| `checkpoints/model1.pt` | Stage I generation weights, epoch 200 |
| `checkpoints/model2.pt` | Stage II refinement weights, epoch 40 |
| `MEFDock/utils/third_party/distance_model/premodel/best.pt` | EC-Dock predictor weights for generating distance caches |

Weights, datasets, and generated outputs are stored separately from the source. For custom checkpoints, set `MEFDOCK_MODEL1_CKPT`, `MEFDOCK_MODEL2_CKPT`, `MEFDOCK_MODEL1_CONFIG`, and `MEFDOCK_MODEL2_CONFIG` as applicable. Match `MEFDOCK_STAGE1_EPOCH` and `MEFDOCK_STAGE2_EPOCH` to the checkpoint metadata. Load only trusted weights and pickle caches.

## Prepare data

Store each complex in its own directory with `<id>_protein.pdb` and `<id>_ligand.sdf`. The input ligand supplies the chemical graph and pocket location. For an example run, copy the input structures in `example/` to a writable dataset directory. Preprocessing writes pocket and grid files into that directory.

~~~bash
mkdir -p testdata
cp -R example testdata/quickstart
DATA="$PWD/testdata/quickstart"
ART="$PWD/output/quickstart_data"

python scripts/preprocess/prepare_dataset.py "$DATA" \
  --workers 1 --report "$ART/preparation.csv"

python scripts/preprocess/prepare_training_data.py \
  --dataset "$DATA" --cache "$ART/graphs" --split-dir "$ART/splits" \
  --workers 1 --seed 42 --no-require-distance-cache
~~~

### Distance caches

The model configurations use `interaction_<id>_v2.pkl` caches with explicit distance-to-graph atom mappings. Use matching prepared caches if available. To generate them for the example, use the graph cache above and the EC-Dock predictor.

~~~bash
DIST="$PWD/MEFDock/utils/third_party/distance_model"
CACHE_ARGS=(--dataset "$DATA" --split-dir "$ART/splits" --graph-cache "$ART/graphs"
            --work-dir "$ART/distance_work" --shards 1 --conf-size 10)

python scripts/preprocess/prepare_missing_ecdock_distance_cache.py prepare "${CACHE_ARGS[@]}"

PYTHONPATH="$PWD:$DIST${PYTHONPATH:+:$PYTHONPATH}" \
  python "$DIST/interface/interface.py" \
  --gpu 0 --mode batch_one2one --batch_size 1 --conf_size 10 --nthreads 4 \
  --input_batch_file "$ART/distance_work/missing_shard_0.csv" \
  --output_ligand_dir "$ART/distance_work/interface_shard_0" \
  --model_dir "$DIST/premodel/best.pt"

python scripts/preprocess/prepare_missing_ecdock_distance_cache.py finalize "${CACHE_ARGS[@]}"
~~~

If the shard CSV contains only a header, skip the predictor invocation. Check `invalid_inputs.csv` and `failed_outputs.csv` in the work directory. Use `--no-rdkit-initial-pose` for these newly built caches. The launcher's default paired mode requires the ten aligned RDKit candidate coordinates in the `rdkit_candidate_coords_list` field of the supplied cache.

## Run inference

~~~bash
OUT="$PWD/output/quickstart"
MEFDOCK_SAMPLES=4 MEFDOCK_STEPS=5 \
  bash scripts/inference/run_pipeline.sh \
  "$DATA" "$OUT" --gpus 0 --batch-size 4 --no-rdkit-initial-pose
~~~

The default is 40 candidates and 15 integration steps per stage. `MEFDOCK_STEPS=5` matches the step count used per stage in the main manuscript comparison. Reduce `--batch-size` to use less GPU memory. Final candidates are stored as `$OUT/final_poses/<id>/gen_<id>_ligand.sdf`, with a `manifest.json` at the root of `final_poses/`.

## Train the flow stages

Use a filtered PDBbind v2020 dataset with matching graph, split, and distance cache files. Stage I training uses paired conformer caches.

~~~bash
export MEFDOCK_TRAIN_DATA=/absolute/path/to/training_dataset
export MEFDOCK_TRAIN_ARTIFACTS=/absolute/path/to/prepared_artifacts
export MEFDOCK_GPUS=0

bash scripts/train/train_stage1.sh trainer.max_epochs=200 run_name=stage1_run
~~~

Prepared artifacts must include `graphs/`, `splits/train.txt`, and `splits/val.txt`. Stage II consumes frozen Stage I predictions. Organize each generation round with `train/predictions/<id>/docking_predictions.pkl`, `val/predictions/<id>/docking_predictions.pkl`, and `audit/{train,val}_per_complex.json`. In each audit, the RMSD array follows the order of poses in the prediction file. The manifest builder samples up to two poses at RMSD ≤ 2 Å and up to four at 2 Å < RMSD ≤ 3 Å per complex.

~~~bash
export MEFDOCK_STAGE2_POSES=/absolute/path/to/stage1_pose_source
export MEFDOCK_STAGE2_MANIFESTS=/absolute/path/to/stage2_manifests
python scripts/preprocess/build_stage2_2plus4_manifests.py \
  --source-root "$MEFDOCK_STAGE2_POSES" \
  --output-dir "$MEFDOCK_STAGE2_MANIFESTS" --seed 42

bash scripts/train/train_stage2.sh trainer.max_epochs=40 run_name=stage2_run
~~~

The launchers accept OmegaConf `key=value` overrides and write run outputs under `training_runs/`.

## Evaluation and citation

Obtain PDBbind v2020, PoseBusters v1, and PoseX from their original providers. The [benchmark metrics script](scripts/evaluation/benchmark_metrics.py) expects `gen_<id>_ligand.sdf` and the matching reference ligand SDF and protein PDB in each complex's directory. For Top-1 calculation, it reads the first SDF record and summarizes evaluable cases.

~~~bash
python scripts/evaluation/benchmark_metrics.py /path/to/predictions --posebusters
~~~

Zhiguang Fan, Xiang Li, Haoyang Liu, and Lili Fan. *Efficient Multi-Stage Equivariant Flow Matching for Molecular Docking*. Manuscript.

See [LICENSE](LICENSE) for the existing MIT notice. Code adapted from OpenFold retains its source notices and is covered by the [Apache 2.0 license](LICENSES/Apache-2.0.txt). Check the redistribution terms for the EC-Dock distance model, its weights, and any datasets before including them in a public release.
