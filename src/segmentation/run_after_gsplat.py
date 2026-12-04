"""Run the whole segmentation after training: export views -> SAM 3 masks -> labelled PLY.

Runs on the laptop (no NVIDIA needed). The export and labelling stages use this Python
(the project .venv); SAM 3 runs with --sam-python (the venv that has transformers and, for the
Intel GPU, the PyTorch XPU build). Each stage writes its own folder inside --out.
"""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("dataset", "ply", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--data-factor", required=True, type=int)
    parser.add_argument("--normalize", action=argparse.BooleanOptionalAction, required=True)
    parser.add_argument("--sam-python", default=sys.executable,
                        help="Python of the SAM 3 environment (default: this one)")
    parser.add_argument("--model", help="local SAM 3 folder (default: <repo>/models/sam3)")
    parser.add_argument("--device", choices=["auto", "cuda", "xpu", "cpu"], default="auto")
    parser.add_argument("--prompt", default="robotic arm")
    parser.add_argument("--max-frames", type=int, default=32)
    parser.add_argument("--meters-per-unit", type=float)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    tools = Path(__file__).resolve().parent
    views, masks = args.out / "views", args.out / "masks"

    subprocess.run([sys.executable, tools / "export_views.py", "--dataset", args.dataset,
                    "--ply", args.ply, "--data-factor", str(args.data_factor),
                    "--normalize" if args.normalize else "--no-normalize", "--out", views],
                   check=True)
    command = [args.sam_python, tools / "segment_frames.py", "--views", views, "--out", masks,
               "--prompt", args.prompt, "--max-frames", str(args.max_frames),
               "--device", args.device]
    if args.model:
        command += ["--model", args.model]
    subprocess.run(command, check=True)
    command = [sys.executable, tools / "label_splats.py", "--ply", args.ply, "--views", views,
               "--masks", masks, "--out", args.out / "result"]
    if args.meters_per_unit is not None:
        command += ["--meters-per-unit", str(args.meters_per_unit)]
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
