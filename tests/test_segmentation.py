"""Synthetic checks for the laptop segmentation pipeline (src/segmentation), no SAM needed."""
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "segmentation"))
import colmap_io
import label_splats


def _write_colmap(root, poses, size=(64, 48), f=50.0):
    sparse = root / "sparse" / "0"
    sparse.mkdir(parents=True)
    w, h = size
    with open(sparse / "cameras.bin", "wb") as s:
        s.write(struct.pack("<Q", 1))
        s.write(struct.pack("<iiQQ", 1, 1, w, h))  # PINHOLE
        s.write(struct.pack("<dddd", f, f, w / 2, h / 2))
    with open(sparse / "images.bin", "wb") as s:
        s.write(struct.pack("<Q", len(poses)))
        for i, (q, t) in enumerate(poses, 1):
            s.write(struct.pack("<idddddddi", i, *q, *t, 1))
            s.write(f"frame_{i:02d}.png".encode() + b"\x00")
            s.write(struct.pack("<Q", 1))
            s.write(struct.pack("<ddq", 1.0, 2.0, -1))
    rng = np.random.default_rng(0)
    with open(sparse / "points3D.bin", "wb") as s:
        pts = rng.normal(size=(50, 3))
        s.write(struct.pack("<Q", len(pts)))
        for i, p in enumerate(pts):
            s.write(struct.pack("<QdddBBBd", i, *p, 1, 2, 3, 0.5))
            s.write(struct.pack("<Q", 2))
            s.write(struct.pack("<iiii", 1, 0, 2, 0))
    (root / "images").mkdir()
    for i in range(1, len(poses) + 1):
        Image.new("RGB", size).save(root / "images" / f"frame_{i:02d}.png")


def test_colmap_reader_and_scene(tmp_path):
    half = np.sqrt(0.5)
    poses = [((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 3.0)),
             ((half, 0.0, half, 0.0), (1.0, -0.5, 2.0))]
    _write_colmap(tmp_path, poses)
    scene = colmap_io.load_scene(tmp_path, factor=1, normalize=False)
    assert scene.image_names == ["frame_01.png", "frame_02.png"]
    # camera-to-world is the inverse of COLMAP's world-to-camera pose
    w2c = np.eye(4)
    w2c[:3, :3] = colmap_io.qvec_to_rotmat(poses[1][0])
    w2c[:3, 3] = poses[1][1]
    assert np.allclose(scene.camtoworlds[1] @ w2c, np.eye(4))
    assert np.allclose(scene.Ks[1], [[50, 0, 32], [0, 50, 24], [0, 0, 1]])
    assert len(scene.dist[1]) == 0
    normalized = colmap_io.load_scene(tmp_path, factor=1, normalize=True)
    rot = normalized.camtoworlds[:, :3, :3]
    assert np.allclose(rot @ rot.transpose(0, 2, 1), np.eye(3), atol=1e-9)  # still rigid


def test_depth_buffer_hides_the_back_surface():
    # Camera at the origin looking down +Z; an opaque wall at z=2 in front of one at z=4.
    K = np.array([[40.0, 0, 16], [0, 40.0, 16], [0, 0, 1]])
    grid = np.stack(np.meshgrid(np.linspace(-0.6, 0.6, 25), np.linspace(-0.6, 0.6, 25)),
                    -1).reshape(-1, 2)
    front = np.column_stack((grid, np.full(len(grid), 2.0)))
    back = np.column_stack((grid * 2, np.full(len(grid), 4.0)))
    xyz = np.vstack((front, back))
    ids, u, v, z = label_splats.project(xyz, np.eye(4), K, 32, 32)
    u, v = u.astype(np.intp), v.astype(np.intp)
    alpha = np.full(len(ids), 0.9)
    sigma = np.full(len(ids), 1.0)
    depth, owner = label_splats.depth_buffer(ids, u, v, z, alpha, sigma, 2.0, 8, 32, 32)
    zf = depth[v, u]
    visible = np.isfinite(zf) & (np.abs(z - zf) <= 0.04 * zf)
    seen = set(ids[visible].tolist())
    assert seen and all(i < len(front) for i in seen)  # only the front wall is visible
    assert owner[16, 16] < len(front)


def test_largest_cluster_drops_look_alikes():
    rng = np.random.default_rng(1)
    obj = rng.normal(0, 0.05, size=(200, 3))            # the object: one dense group
    far = rng.normal(0, 0.05, size=(30, 3)) + [5, 5, 5]  # look-alike elsewhere in the room
    xyz = np.vstack((obj, far, rng.normal(0, 3, size=(100, 3))))
    selected = np.zeros(len(xyz), dtype=bool)
    selected[:230] = True
    kept, dropped = label_splats.largest_cluster(xyz, selected, voxel=0.1)
    assert dropped == 30 and kept[:200].all() and not kept[200:].any()
