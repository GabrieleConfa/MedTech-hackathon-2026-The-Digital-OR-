"""Side-by-side comparison sheets for the Difix test (local, project .venv).

What:  for every view in <run>/inputs/views.json writes images/<view>.jpg with four panels
           render of the cleaned splat | Difix | Difix + reference photo | real photo
       labelled with what each panel is (and whether the photo has the same pose or is only the
       nearest one), plus images/overview.jpg (all views, small) and, for chosen views, zoomed
       crops (images/<view>_crop.jpg) where hallucinations are easiest to judge.
Why:   the report needs pictures a reader can check by eye: diffusion models can invent texture
       or objects, and that is only visible next to the render and the real photo.
How it connects: reads outputs/difix/<run>/inputs and outputs/difix/<run>/remote (copied back
       from the workstation by scp); writes outputs/difix/<run>/images.

Usage:
  .venv/Scripts/python.exe tools/difix_remote/make_comparisons.py --run outputs/difix/20261204_aruco_v2 \
      --crop "offpath_img_0201:0,0,512,288" --crop "offpath_img_0153:0,288,512,576"
"""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

LABEL_H = 34


def font(size):
    """A TrueType font if Windows has Arial, else PIL's built-in bitmap font."""
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def labelled_row(panels, width):
    """Panels (PIL image, caption) resized to `width` each, side by side, caption above."""
    h = round(panels[0][0].height * width / panels[0][0].width)
    sheet = Image.new("RGB", (width * len(panels) + 6 * (len(panels) - 1), h + LABEL_H), "white")
    draw = ImageDraw.Draw(sheet)
    for k, (img, caption) in enumerate(panels):
        x = k * (width + 6)
        sheet.paste(img.convert("RGB").resize((width, h), Image.LANCZOS), (x, LABEL_H))
        draw.text((x + 6, 7), caption, fill="black", font=font(18))
    return sheet


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--crop", action="append", default=[],
                        help="view:x0,y0,x1,y1 in render pixels, shown at 2x")
    args = parser.parse_args()
    inputs, remote, out = args.run / "inputs", args.run / "remote", args.run / "images"
    out.mkdir(exist_ok=True)
    meta = json.loads((inputs / "views.json").read_text(encoding="utf-8"))

    def panels(view, box=None):
        photo_caption = ("photo, SAME pose" if view["same_pose"]
                         else f"nearest photo ({view['photo']}, {view['nearest_distance']:.2f} m away)")
        items = [(Image.open(inputs / view["render"]), "render (cleaned splat)"),
                 (Image.open(remote / "run_difix" / f"{view['id']}.png"), "Difix"),
                 (Image.open(remote / "run_difix_ref" / f"{view['id']}.png"), "Difix + ref photo"),
                 (Image.open(inputs / view["photo_file"]), photo_caption)]
        return [(img.crop(box), cap) for img, cap in items] if box else items

    rows = []
    for view in meta["views"]:
        labelled_row(panels(view), 640).save(out / f"{view['id']}.jpg", quality=90)
        rows.append(labelled_row(panels(view), 320))
        print("written", out / f"{view['id']}.jpg")
    overview = Image.new("RGB", (rows[0].width, sum(r.height + 8 for r in rows)), "white")
    y = 0
    for r in rows:
        overview.paste(r, (0, y))
        y += r.height + 8
    overview.save(out / "overview.jpg", quality=88)

    views = {v["id"]: v for v in meta["views"]}
    for item in args.crop:
        vid, _, box = item.partition(":")
        box = tuple(int(t) for t in box.split(","))
        labelled_row(panels(views[vid], box), 2 * (box[2] - box[0]) // 2 * 1).save(
            out / f"{vid}_crop.jpg", quality=92)
        print("written", out / f"{vid}_crop.jpg")


if __name__ == "__main__":
    main()
