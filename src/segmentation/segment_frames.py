"""Run SAM 3 on the exported frames: one binary PNG mask per frame (white = prompt object).

Runs without NVIDIA: --device auto picks CUDA, then Intel GPU (XPU, e.g. Arc 140V), then CPU.
If the chosen GPU fails on the first frame, the run continues on CPU. Weights are read from a
local folder (--model, Hugging Face transformers format: config.json + *.safetensors +
processor files), so no download or login is needed at run time.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene_io import digest, load_json, new_output, save_json

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = REPO_ROOT / "models" / "sam3"


def pick_device(torch, wanted):
    if wanted != "auto":
        return wanted
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return "cpu"


def pick_dtype(torch, device, wanted):
    if wanted == "auto":  # half precision only where a GPU makes it pay off
        wanted = "float32" if device == "cpu" else "bfloat16"
    return getattr(torch, wanted)


def load_model(model_ref, device, dtype):
    from transformers import Sam3Model, Sam3Processor

    local = Path(model_ref).is_dir()
    processor = Sam3Processor.from_pretrained(str(model_ref), local_files_only=local)
    model = Sam3Model.from_pretrained(str(model_ref), local_files_only=local, dtype=dtype)
    return processor, model.to(device).eval()


def segment(torch, processor, model, image, prompt, score, device, dtype):
    """Union of every instance SAM 3 finds for the prompt, plus the instance scores."""
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
    for key, value in inputs.items():  # pixel values must match the model's dtype
        if torch.is_tensor(value) and torch.is_floating_point(value):
            inputs[key] = value.to(dtype)
    outputs = model(**inputs)
    instances = processor.post_process_instance_segmentation(
        outputs, threshold=score, mask_threshold=0.5,
        target_sizes=[(image.height, image.width)])[0]
    binary = np.zeros((image.height, image.width), dtype=bool)
    for mask in instances["masks"]:
        # float32 before numpy: numpy has no bfloat16.
        binary |= mask.detach().to("cpu", torch.float32).numpy().reshape(binary.shape) > 0.5
    scores = instances["scores"].detach().to("cpu", torch.float32).tolist()
    return binary, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--views", required=True, type=Path, help="folder with views.json")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--prompt", default="robotic arm")
    parser.add_argument("--score", type=float, default=0.5)
    parser.add_argument("--max-frames", type=int, default=32,
                        help="frames spread over the sequence (0 = all; label_splats uses <= 16)")
    parser.add_argument("--model", default=str(DEFAULT_MODEL),
                        help="local SAM 3 folder (transformers format) or a Hugging Face id")
    parser.add_argument("--device", choices=["auto", "cuda", "xpu", "cpu"], default="auto")
    parser.add_argument("--dtype", choices=["auto", "float32", "bfloat16", "float16"],
                        default="auto", help="auto: float32 on CPU, bfloat16 on a GPU")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0 = all cores)")
    args = parser.parse_args()
    if not 0 <= args.score <= 1 or args.max_frames < 0:
        parser.error("Check --score (0..1) and --max-frames (>= 0).")
    model_dir = Path(args.model)
    if model_dir.is_dir() and not (model_dir / "config.json").is_file():
        parser.error(f"{model_dir} has no config.json: SAM 3 weights in Hugging Face "
                     "transformers format are needed (not the original sam3.pt checkpoint).")
    if not model_dir.is_dir() and args.model == str(DEFAULT_MODEL):
        parser.error(f"No SAM 3 weights in {model_dir}. Put them there or pass --model.")

    import torch

    torch.set_num_threads(args.threads or os.cpu_count() or 1)
    device = pick_device(torch, args.device)
    dtype = pick_dtype(torch, device, args.dtype)
    manifest_path = args.views / "views.json"
    frames = load_json(manifest_path)["views"]
    if 0 < args.max_frames < len(frames):
        picks = np.linspace(0, len(frames) - 1, args.max_frames).round().astype(int)
        frames = [frames[i] for i in picks]

    print(f"SAM 3 on {device} ({str(dtype).removeprefix('torch.')}), {len(frames)} frames",
          flush=True)
    processor, model = load_model(args.model, device, dtype)
    records = []
    with new_output(args.out) as out, torch.inference_mode():
        for index, frame in enumerate(frames, 1):
            with Image.open(args.views / frame["rgb"]) as source:
                image = source.convert("RGB")
            start = time.perf_counter()
            try:
                binary, scores = segment(torch, processor, model, image, args.prompt,
                                         args.score, device, dtype)
            except (RuntimeError, NotImplementedError) as error:
                # An operator missing on the GPU backend shows up on the first frame:
                # finish the job on CPU instead of failing it.
                if device == "cpu" or index > 1:
                    raise
                print(f"{device} failed ({error.__class__.__name__}: {error}); "
                      "continuing on CPU (float32).", flush=True)
                device, dtype = "cpu", torch.float32
                processor, model = load_model(args.model, device, dtype)
                binary, scores = segment(torch, processor, model, image, args.prompt,
                                         args.score, device, dtype)
            name = frame["id"] + ".png"
            Image.fromarray(binary.astype(np.uint8) * 255).save(out / name)
            records.append({"id": frame["id"], "mask": name, "score": max(scores, default=0.0),
                                "area": float(binary.mean()), "instances": len(scores)})
            print(f"{index}/{len(frames)} {frame['source']}: {len(scores)} detection(s), "
                  f"{time.perf_counter() - start:.1f} s", flush=True)
        save_json(out / "masks.json", {"views_sha256": digest(manifest_path),
                                           "prompt": args.prompt, "device": device,
                                           "frames": records})


if __name__ == "__main__":
    main()
