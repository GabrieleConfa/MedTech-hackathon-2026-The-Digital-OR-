"""Run NVIDIA Difix on images (remote, inside the sandbox venv) and record timing and memory.

What:  loads a Difix model exactly as the Difix3D README documents it
           pipe = DifixPipeline.from_pretrained("nvidia/difix", trust_remote_code=True)
           pipe(prompt, image=..., num_inference_steps=1, timesteps=[199], guidance_scale=0.0)
       (and, for "nvidia/difix_ref", the extra `ref_image=` argument), runs it on every input
       image, saves the outputs, and writes timings.json: load time, per-image inference time
       (after one warm-up run), peak GPU memory, output sizes and every Python warning raised.
Why:   the same script serves the smoke test (the repo's assets/example_input.png) and the real
       test (renders of our splat), so both are measured the same way.
How it connects: started by run_difix.sh (which sources sandbox_env.sh, so the weights land in
       $SANDBOX/cache/hf). Inputs and outputs are folders inside the sandbox.

Usage (inside the sandbox venv, from $SANDBOX):
  python scripts/difix_infer.py --model nvidia/difix --images Difix3D/assets/example_input.png \
      --out outputs/smoke_difix
  python scripts/difix_infer.py --model nvidia/difix_ref --images inputs/renders \
      --refs inputs/photos --out outputs/run_ref
"""

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import torch

PROMPT = "remove degradation"   # the prompt used in every README example


def list_images(path):
    """A single image file, or every .png/.jpg in a folder (sorted by name)."""
    p = Path(path)
    if p.is_file():
        return [p]
    return sorted(q for q in p.iterdir() if q.suffix.lower() in (".png", ".jpg", ".jpeg"))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=["nvidia/difix", "nvidia/difix_ref"])
    parser.add_argument("--images", required=True, help="image file or folder")
    parser.add_argument("--refs", help="folder with a reference image of the SAME file name per "
                                       "input, or a single file (difix_ref only)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--repeats", type=int, default=3, help="timed runs per image")
    args = parser.parse_args()

    # The pipeline class lives in the repo's src/ folder (README: `from pipeline_difix import ...`).
    repo = Path(os.environ["SANDBOX"]) / "Difix3D"
    sys.path.insert(0, str(repo / "src"))
    from diffusers.utils import load_image
    from pipeline_difix import DifixPipeline

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    caught = []
    warnings.simplefilter("always")
    with warnings.catch_warnings(record=True) as w:
        t0 = time.perf_counter()
        pipe = DifixPipeline.from_pretrained(args.model, trust_remote_code=True)
        pipe.to("cuda")
        load_s = time.perf_counter() - t0
        caught += w

    results = []
    torch.cuda.reset_peak_memory_stats()
    for i, img_path in enumerate(list_images(args.images)):
        image = load_image(str(img_path))
        kwargs = {"image": image, "num_inference_steps": 1, "timesteps": [199], "guidance_scale": 0.0}
        if args.model == "nvidia/difix_ref":
            ref = Path(args.refs)
            ref_path = ref if ref.is_file() else ref / img_path.name
            kwargs["ref_image"] = load_image(str(ref_path))
        with warnings.catch_warnings(record=True) as w:
            if i == 0:  # warm-up: CUDA kernels / xformers initialise on the first call
                pipe(PROMPT, **kwargs)
                torch.cuda.synchronize()
            times = []
            for _ in range(args.repeats):
                torch.cuda.synchronize()
                t = time.perf_counter()
                result = pipe(PROMPT, **kwargs).images[0]
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t)
            caught += w
        result.save(out / f"{img_path.stem}.png")
        results.append({"image": img_path.name, "input_size": list(image.size),
                        "output_size": list(result.size),
                        "seconds_median": round(sorted(times)[len(times) // 2], 4),
                        "seconds_all": [round(t, 4) for t in times]})
        print(f"{img_path.name}: {image.size} -> {result.size}, {results[-1]['seconds_median']} s")

    summary = {
        "model": args.model, "gpu": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "load_seconds": round(load_s, 1),
        "peak_gpu_memory_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "peak_gpu_memory_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
        "images": results,
        "warnings": sorted({f"{x.category.__name__}: {str(x.message)[:300]}" for x in caught}),
    }
    (out / "timings.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "images"}, indent=1))


if __name__ == "__main__":
    main()
