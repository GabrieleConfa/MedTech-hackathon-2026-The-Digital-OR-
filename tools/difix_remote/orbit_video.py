"""Render "product presentation" orbits around the room from a splat (local, SplatTransform WebGPU).

What:  builds circular camera paths around a centre point of the room - one at eye height, one
       higher looking down - with the camera always aimed at a target in the middle of the room,
       renders every frame with SplatTransform's WebGPU renderer, and writes PNG frames per orbit
       (frames/<orbit>/NNNN.png) plus orbit.json (centre, radius, heights, frame count, poses).
       --preview N renders only N evenly spaced frames per orbit into one contact sheet, to check
       the path stays inside the room before rendering hundreds of frames.
Why:   a turntable-style video of the room for the pitch. The frames are later enhanced by 2D
       Difix on the remote workstation (VISUAL ONLY: Difix invents detail; never measure on it).
How it connects: camera conversion and renderer reused from render_views.py / verify_and_report.py
       (incl. SplatTransform's 180-degree turn of PLY data). Scene units are meters, Y up.

Usage:
  .venv/Scripts/python.exe tools/difix_remote/orbit_video.py --ply <splat.ply> --out outputs/difix/<run>/orbit --preview 8
  .venv/Scripts/python.exe tools/difix_remote/orbit_video.py --ply <splat.ply> --out outputs/difix/<run>/orbit
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "splat_cleanup"),
                str(Path(__file__).resolve().parents[2] / "src" / "segmentation")]
from render_views import camera
from verify_and_report import render_track


def look_at(pos, target):
    """OpenCV camera-to-world matrix at `pos` looking at `target`, world up = +Y."""
    fwd = target - pos
    fwd = fwd / np.linalg.norm(fwd)
    up = np.array([0.0, 1.0, 0.0])
    down = -(up - fwd * (up @ fwd))              # image "down" axis, orthogonal to forward
    down = down / np.linalg.norm(down)
    right = np.cross(down, fwd)                  # x = y cross z (right-handed OpenCV frame)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, down, fwd, pos
    return c2w


def orbit(centre_xz, radius, height, target, frames, start_deg):
    """`frames` poses on a horizontal circle (one full turn), all looking at `target`."""
    poses = []
    for k in range(frames):
        a = np.radians(start_deg) + 2 * np.pi * k / frames
        pos = np.array([centre_xz[0] + radius * np.cos(a), height, centre_xz[1] + radius * np.sin(a)])
        poses.append(look_at(pos, target))
    return poses


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ply", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--centre", default="-0.07,0.73", help="orbit centre x,z (m); default = middle "
                        "of the capture cameras' floor-plan bounding box")
    parser.add_argument("--radius", type=float, default=1.0, help="orbit radius (m)")
    parser.add_argument("--heights", default="1.6,2.3", help="camera heights of the orbits (m)")
    parser.add_argument("--target-y", type=float, default=0.9, help="height of the look-at point (m)")
    parser.add_argument("--seconds", type=float, default=6.0, help="duration of one orbit")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--fov", type=float, default=60.0, help="vertical field of view (deg)")
    parser.add_argument("--width", type=int, default=1024, help="frame width (16:9)")
    parser.add_argument("--start-deg", type=float, default=0.0)
    parser.add_argument("--preview", type=int, default=0, help="only N frames per orbit, as a contact sheet")
    args = parser.parse_args()

    centre = np.array([float(t) for t in args.centre.split(",")])
    target = np.array([centre[0], args.target_y, centre[1]])
    heights = [float(t) for t in args.heights.split(",")]
    frames = args.preview or round(args.seconds * args.fps)
    names = [f"orbit_{i + 1}_h{h:.1f}m" for i, h in enumerate(heights)]
    tracks = {n: orbit(centre, args.radius, h, target, frames, args.start_deg) for n, h in zip(names, heights)}

    args.out.mkdir(parents=True, exist_ok=True)
    rendered = {}
    for name, poses in tracks.items():
        cams = [camera(p, args.fov, 16 / 9, f"{name}_{k:04d}") for k, p in enumerate(poses)]
        with tempfile.TemporaryDirectory() as tmp:
            rendered[name] = render_track(args.ply, cams, args.width, Path(tmp))
        print(f"{name}: {len(cams)} frames rendered")

    if args.preview:
        f = ImageFont.truetype("arial.ttf", 14)
        tw, th = 320, 180
        sheet = Image.new("RGB", (frames * (tw + 4), len(names) * (th + 22)), "white")
        d = ImageDraw.Draw(sheet)
        for r, name in enumerate(names):
            for k, img in enumerate(rendered[name]):
                sheet.paste(img.resize((tw, th), Image.LANCZOS), (k * (tw + 4), r * (th + 22) + 20))
                d.text((k * (tw + 4) + 2, r * (th + 22) + 2), f"{name} {360 * k / frames:.0f} deg", fill="black", font=f)
        sheet.save(args.out / "preview.jpg", quality=88)
        print("preview ->", args.out / "preview.jpg")
        return

    for name, imgs in rendered.items():
        d = args.out / "frames" / name
        d.mkdir(parents=True, exist_ok=False)
        for k, img in enumerate(imgs):
            img.save(d / f"{name}_{k:04d}.png")
    meta = {"ply": str(args.ply), "centre_xz": centre.tolist(), "radius": args.radius, "heights": heights,
            "target": target.tolist(), "fps": args.fps, "seconds_per_orbit": args.seconds, "fov_deg": args.fov,
            "width": rendered[names[0]][0].width, "height": rendered[names[0]][0].height,
            "orbits": {n: [p.round(6).tolist() for p in tracks[n]] for n in names}}
    (args.out / "orbit.json").write_text(json.dumps(meta), encoding="utf-8")
    print("frames ->", args.out / "frames")


if __name__ == "__main__":
    main()
