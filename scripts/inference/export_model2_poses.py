#!/usr/bin/env python3
"""Export unranked Stage-2 multi-record SDF files to a stable result layout."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epoch-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    inputs = pd.read_csv(args.epoch_dir / "inputs.csv")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for name in inputs["pdbid"].astype(str):
        source = args.epoch_dir / "predictions" / name / f"gen_{name}_ligand.sdf"
        destination = args.output_dir / name / source.name
        record = {"complex_id": name, "status": "missing", "source": str(source)}
        if source.is_file():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            receptor = args.data_dir / name / f"{name}_protein_processed.pdb"
            if receptor.is_file():
                shutil.copy2(receptor, destination.parent / receptor.name)
            record.update(status="ok", output=str(destination))
        records.append(record)

    manifest = args.output_dir / "manifest.json"
    manifest.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n")
    failed = sum(row["status"] != "ok" for row in records)
    print(f"exported={len(records) - failed} missing={failed} manifest={manifest}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
