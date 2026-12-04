"""Shared file conventions for one reconstruction (PLY table, JSON, stage folders).

Every stage (export_views, segment_frames, label_splats) writes into a fresh folder that is
published only when the stage finished, so a crashed run never leaves half an output behind.
"""
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np


@contextmanager
def new_output(path):
    """Yield a scratch folder that is renamed to `path` once the block completes."""
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Output already exists: {path}. Choose a new folder.")
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        work = Path(tmp) / "stage"
        work.mkdir()
        yield work
        os.rename(work, path)


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    """SHA-256 of a file: ties views, masks and labels to one exact PLY."""
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def vertices(path, mode="r"):
    """Memory-map the float32 vertex table of a standard uncompressed binary 3DGS PLY."""
    path = Path(path)
    names = []
    count = None
    with path.open("rb") as stream:
        if stream.readline().strip() != b"ply":
            raise ValueError(f"{path}: missing PLY header")
        fmt = stream.readline().split()
        formats = {b"binary_little_endian": "<f4", b"binary_big_endian": ">f4"}
        if len(fmt) != 3 or fmt[0] != b"format" or fmt[1] not in formats:
            raise ValueError("Export a binary 3DGS PLY with float32 properties.")
        for line in stream:
            words = line.split()
            if not words or words[0] in (b"comment", b"obj_info"):
                continue
            if words == [b"end_header"]:
                break
            if words[:2] == [b"element", b"vertex"] and count is None:
                count = int(words[2])
            elif (len(words) == 3 and words[0] == b"property"
                  and words[1] in (b"float", b"float32")):
                names.append(words[2].decode("ascii"))
            else:
                raise ValueError("Expected a standard 3DGS PLY: one float32 vertex element.")
        else:
            raise ValueError("Incomplete PLY header")
        offset = stream.tell()
    if not count or count < 0:
        raise ValueError("PLY has no Gaussians")
    dtype = np.dtype([(name, formats[fmt[1]]) for name in names])
    if offset + count * dtype.itemsize != path.stat().st_size:
        raise ValueError("PLY table size does not match the header")
    return np.memmap(path, dtype=dtype, mode=mode, offset=offset, shape=(count,))


def columns(points, names):
    return np.column_stack([points[name] for name in names]).astype(np.float32, copy=False)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float32)))
