#!/usr/bin/env python3
"""Build deterministic Model-2 manifests using the validated 2+4 pose policy."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def build(source: Path, output: Path, split: str, seed: int) -> None:
    bins = defaultdict(lambda: [[], []])
    audits = sorted(source.glob(f"round_*/audit/{split}_per_complex.json"))
    if not audits:
        raise FileNotFoundError(f"no round_*/audit/{split}_per_complex.json under {source}")
    for audit in audits:
        poses = audit.parent.parent / split / "predictions"
        for row in json.loads(audit.read_text()):
            if row.get("status") != "ok":
                continue
            name = str(row["complex_id"])
            pose_file = poses / name / "docking_predictions.pkl"
            if not pose_file.is_file():
                raise FileNotFoundError(pose_file)
            for index, value in enumerate(row["rmsds"]):
                rmsd = float(value)
                if rmsd <= 3.0:
                    bins[name][int(rmsd > 2.0)].append({
                        "complex_id": name, "pose_file": str(pose_file.resolve()),
                        "pose_index": index, "stage1_rmsd": rmsd,
                    })
    rng = random.Random(seed)
    samples, distribution = [], Counter()
    for name in sorted(bins):
        low, high = bins[name]
        chosen_low = rng.sample(low, min(2, len(low)))
        chosen_high = rng.sample(high, min(4, len(high)))
        samples.extend(chosen_low + chosen_high)
        distribution[f"{len(chosen_low)}+{len(chosen_high)}"] += 1
    if not samples:
        raise RuntimeError(f"no qualified {split} poses")
    payload = {
        "version": 1, "relax_rmsd_cutoff": 3.0, "max_poses_per_complex": 6,
        "selection_seed": seed,
        "selection_policy": "2 at RMSD<=2; 4 at 2<RMSD<=3; no cross-bin backfill",
        "num_complexes": len(bins), "num_samples": len(samples),
        "stratified_count_distribution": dict(distribution), "samples": samples,
    }
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"{split}_manifest.json"
    target.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"{split}: complexes={len(bins)} samples={len(samples)} -> {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for split in ("train", "val"):
        build(args.source_root.resolve(), args.output_dir.resolve(), split, args.seed)


if __name__ == "__main__":
    main()
