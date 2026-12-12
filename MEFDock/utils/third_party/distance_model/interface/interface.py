import argparse
import os
import subprocess
import sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Run demo.py with specified GPU")
    parser.add_argument("--gpu", type=str, default="0", help="CUDA_VISIBLE_DEVICES")
    parser.add_argument("--mode", type=str, default="batch_one2one")
    parser.add_argument("--batch_size", type=int, default=5)
    parser.add_argument("--conf_size", type=int, default=5)
    parser.add_argument("--nthreads", type=int, default=4)
    parser.add_argument("--cluster", action="store_true")
    parser.add_argument("--input_batch_file", type=str, required=True)
    parser.add_argument("--output_ligand_dir", type=str, required=True)
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--steric_clash_fix", action="store_true")
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--end_idx", type=int, default=1000000000)
    args = parser.parse_args()

    cmd = [
        sys.executable, "demo.py",
        "--mode", args.mode,
        "--batch-size", str(args.batch_size),
        "--conf-size", str(args.conf_size),
        "--nthreads", str(args.nthreads),
        "--input-batch-file", str(Path(args.input_batch_file).resolve()),
        "--output-ligand-dir", str(Path(args.output_ligand_dir).resolve()),
        "--model-dir", str(Path(args.model_dir).resolve()),
        "--start_idx", str(args.start_idx),
        "--end_idx", str(args.end_idx),
        "--gpu", args.gpu,
    ]

    if args.cluster:
        cmd.append("--cluster")

    if args.steric_clash_fix:
        cmd.append("--steric-clash-fix")

    print("Running command:", cmd)
    subprocess.run(
        cmd,
        cwd=Path(__file__).resolve().parent,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": args.gpu},
        check=True,
    )

if __name__ == "__main__":
    main()
