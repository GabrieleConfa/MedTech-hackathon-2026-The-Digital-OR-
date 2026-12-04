"""Read a COLMAP sparse model and rebuild gsplat's camera geometry, without gsplat or CUDA.

Why: export_views.py used to import the COLMAP loader from a gsplat checkout, which only the
GPU trainer machine has. This module reads the same binary files with numpy and repeats the
geometry steps of gsplat v1.5.3 `examples/datasets/colmap.py` (Parser) and `normalize.py`
(Apache-2.0), so the exported poses land in the same frame as a PLY written by
`simple_trainer.py` (which exports the means in the normalized space, no inverse transform).

Supported camera models: SIMPLE_PINHOLE, PINHOLE, SIMPLE_RADIAL, RADIAL, OPENCV (the
perspective models gsplat handles). Fisheye models raise an error.
"""
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# COLMAP model id -> (name, number of params). Only the names are used for the unsupported ones.
CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4), 3: ("RADIAL", 5),
    4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8), 6: ("FULL_OPENCV", 12), 7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4), 9: ("RADIAL_FISHEYE", 5), 10: ("THIN_PRISM_FISHEYE", 12),
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


@dataclass
class Camera:
    id: int
    model: str
    width: int
    height: int
    params: np.ndarray


@dataclass
class ImageRecord:
    id: int
    qvec: np.ndarray  # world-to-camera rotation, w x y z
    tvec: np.ndarray  # world-to-camera translation
    camera_id: int
    name: str


def _read(stream, fmt):
    size = struct.calcsize(fmt)
    data = stream.read(size)
    if len(data) != size:
        raise ValueError(f"{getattr(stream, 'name', 'COLMAP file')}: file ends early")
    return struct.unpack(fmt, data)


def read_cameras_bin(path):
    cameras = {}
    with open(path, "rb") as f:
        (count,) = _read(f, "<Q")
        for _ in range(count):
            camera_id, model_id, width, height = _read(f, "<iiQQ")
            if model_id not in CAMERA_MODELS:
                raise ValueError(f"Unknown COLMAP camera model id {model_id}")
            name, n_params = CAMERA_MODELS[model_id]
            params = np.array(_read(f, "<" + "d" * n_params), dtype=np.float64)
            cameras[camera_id] = Camera(camera_id, name, int(width), int(height), params)
    return cameras


def read_images_bin(path):
    images = {}
    with open(path, "rb") as f:
        (count,) = _read(f, "<Q")
        for _ in range(count):
            image_id, qw, qx, qy, qz, tx, ty, tz, camera_id = _read(f, "<idddddddi")
            name = bytearray()
            while (c := f.read(1)) != b"\x00":
                if not c:
                    raise ValueError("images.bin ends inside an image name")
                name += c
            (n_points,) = _read(f, "<Q")
            f.seek(n_points * 24, 1)  # per 2D point: x, y (double) + point3D id (int64)
            images[image_id] = ImageRecord(image_id, np.array([qw, qx, qy, qz]),
                                           np.array([tx, ty, tz]), camera_id, name.decode())
    return images


def read_points3d_bin(path):
    """Only the xyz of every 3D point (normalization needs nothing else)."""
    with open(path, "rb") as f:
        (count,) = _read(f, "<Q")
        xyz = np.empty((count, 3), dtype=np.float64)
        for i in range(count):
            _, x, y, z, _, _, _, _ = _read(f, "<QdddBBBd")
            xyz[i] = (x, y, z)
            (track,) = _read(f, "<Q")
            f.seek(track * 8, 1)  # per track element: image id + point2D index (int32 each)
    return xyz


def qvec_to_rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
    ])


def intrinsics(camera):
    """(fx, fy, cx, cy) and the OpenCV distortion vector, as gsplat's Parser builds them."""
    p = camera.params
    if camera.model == "SIMPLE_PINHOLE":
        return (p[0], p[0], p[1], p[2]), np.empty(0, dtype=np.float32)
    if camera.model == "PINHOLE":
        return (p[0], p[1], p[2], p[3]), np.empty(0, dtype=np.float32)
    if camera.model == "SIMPLE_RADIAL":
        return (p[0], p[0], p[1], p[2]), np.array([p[3], 0, 0, 0], dtype=np.float32)
    if camera.model == "RADIAL":
        return (p[0], p[0], p[1], p[2]), np.array([p[3], p[4], 0, 0], dtype=np.float32)
    if camera.model == "OPENCV":
        return (p[0], p[1], p[2], p[3]), np.array(p[4:8], dtype=np.float32)
    raise ValueError(f"Camera model {camera.model} is not supported (perspective models only).")


# --- gsplat v1.5.3 examples/datasets/normalize.py, same maths -------------------------------

def similarity_from_cameras(c2w):
    """Rotate so +Z is up, recentre on the cameras' focus point, scale by median distance."""
    t = c2w[:, :3, 3]
    R = c2w[:, :3, :3]
    ups = np.sum(R * np.array([0, -1.0, 0]), axis=-1)
    world_up = np.mean(ups, axis=0)
    world_up /= np.linalg.norm(world_up)
    up_camspace = np.array([0.0, -1.0, 0.0])
    c = (up_camspace * world_up).sum()
    cross = np.cross(world_up, up_camspace)
    skew = np.array([[0.0, -cross[2], cross[1]],
                     [cross[2], 0.0, -cross[0]],
                     [-cross[1], cross[0], 0.0]])
    if c > -1:
        R_align = np.eye(3) + skew + (skew @ skew) * 1 / (1 + c)
    else:
        R_align = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    R = R_align @ R
    fwds = np.sum(R * np.array([0, 0.0, 1.0]), axis=-1)
    t = (R_align @ t[..., None])[..., 0]
    nearest = t + (fwds * -t).sum(-1)[:, None] * fwds
    translate = -np.median(nearest, axis=0)
    transform = np.eye(4)
    transform[:3, 3] = translate
    transform[:3, :3] = R_align
    scale = 1.0 / np.median(np.linalg.norm(t + translate, axis=-1))
    transform[:3, :] *= scale
    return transform


def align_principal_axes(points):
    centroid = np.median(points, axis=0)
    covariance = np.cov(points - centroid, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvectors = eigenvectors[:, eigenvalues.argsort()[::-1]]
    if np.linalg.det(eigenvectors) < 0:
        eigenvectors[:, 0] *= -1
    rotation = eigenvectors.T
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = -rotation @ centroid
    return transform


def transform_points(matrix, points):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def transform_cameras(matrix, camtoworlds):
    camtoworlds = np.einsum("nij, ki -> nkj", camtoworlds, matrix)
    scaling = np.linalg.norm(camtoworlds[:, 0, :3], axis=1)
    camtoworlds[:, :3, :3] = camtoworlds[:, :3, :3] / scaling[:, None, None]
    return camtoworlds


def normalize_world(camtoworlds, points):
    """gsplat's normalize_world_space=True block, including its upside-down fix."""
    T1 = similarity_from_cameras(camtoworlds)
    camtoworlds = transform_cameras(T1, camtoworlds)
    points = transform_points(T1, points)
    T2 = align_principal_axes(points)
    camtoworlds = transform_cameras(T2, camtoworlds)
    points = transform_points(T2, points)
    transform = T2 @ T1
    if np.median(points[:, 2]) > np.mean(points[:, 2]):
        T3 = np.diag([1.0, -1.0, -1.0, 1.0])  # 180 degrees about X
        camtoworlds = transform_cameras(T3, camtoworlds)
        transform = T3 @ transform
    return camtoworlds, transform


# --- Scene: what gsplat's Parser exposes, for export_views.py --------------------------------

@dataclass
class Scene:
    image_names: list        # sorted COLMAP names
    image_paths: list        # file read for each name (None = resize the full image in memory)
    full_paths: list         # the original images/ file for each name
    camtoworlds: np.ndarray  # (N, 4, 4), OpenCV convention, in the PLY frame
    camera_ids: list
    Ks: dict                 # camera id -> K for the images as loaded (before undistortion)
    dist: dict               # camera id -> OpenCV distortion vector (empty = pinhole)
    sizes: dict              # camera id -> (width, height) as loaded
    factor: int
    transform: np.ndarray    # COLMAP world -> PLY frame (identity without normalization)


def _image_files(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*")
                  if p.suffix.lower() in IMAGE_EXTENSIONS)


def load_scene(data_dir, factor, normalize):
    data_dir = Path(data_dir)
    sparse = data_dir / "sparse" / "0"
    if not sparse.is_dir():
        sparse = data_dir / "sparse"
    for name in ("cameras.bin", "images.bin", "points3D.bin"):
        if not (sparse / name).is_file():
            raise FileNotFoundError(f"Missing {sparse / name} (binary COLMAP model expected).")
    cameras = read_cameras_bin(sparse / "cameras.bin")
    images = read_images_bin(sparse / "images.bin")
    if not images:
        raise ValueError("No registered images in COLMAP.")

    records = sorted(images.values(), key=lambda im: im.name)  # gsplat sorts by name
    w2c = np.zeros((len(records), 4, 4))
    w2c[:, 3, 3] = 1
    for i, im in enumerate(records):
        w2c[i, :3, :3] = qvec_to_rotmat(im.qvec)
        w2c[i, :3, 3] = im.tvec
    camtoworlds = np.linalg.inv(w2c)

    Ks, dist, sizes = {}, {}, {}
    for cid in {im.camera_id for im in records}:
        (fx, fy, cx, cy), params = intrinsics(cameras[cid])
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        K[:2, :] /= factor
        Ks[cid], dist[cid] = K, params
        sizes[cid] = (cameras[cid].width // factor, cameras[cid].height // factor)

    if normalize:
        camtoworlds, transform = normalize_world(camtoworlds,
                                                 read_points3d_bin(sparse / "points3D.bin"))
    else:
        transform = np.eye(4)

    # Images: gsplat reads images_<factor>/ (matched to images/ by sorted order). It rebuilds
    # JPEG folders as resized PNGs; here the full image is resized in memory instead, which
    # gives the same geometry because K is rescaled from the size actually loaded.
    full_dir = data_dir / "images"
    if not full_dir.is_dir():
        raise FileNotFoundError(f"Missing image folder {full_dir}")
    full_files = _image_files(full_dir)
    full_paths = {f: full_dir / f for f in full_files}
    names = [im.name for im in records]
    missing = [n for n in names if n not in full_paths]
    if missing:
        raise FileNotFoundError(f"{len(missing)} COLMAP images not in {full_dir}, e.g. {missing[0]}")
    small_dir = data_dir / f"images_{factor}"
    small = None
    if factor > 1 and small_dir.is_dir():
        small_files = _image_files(small_dir)
        if small_files and Path(small_files[0]).suffix.lower() == ".png":
            small = dict(zip(full_files, (small_dir / f for f in small_files)))
    image_paths = [small[n] if small else (full_paths[n] if factor == 1 else None) for n in names]

    return Scene(image_names=names, image_paths=image_paths,
                 full_paths=[full_paths[n] for n in names], camtoworlds=camtoworlds,
                 camera_ids=[im.camera_id for im in records], Ks=Ks, dist=dist, sizes=sizes,
                 factor=factor, transform=transform)
