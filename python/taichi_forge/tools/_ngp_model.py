"""Numeric NGP checkpoints. Generate a smoke fixture with

    python -m taichi_forge.tools._ngp_model sample.npz

Run either taichi_ngp.py with --model_path sample.npz --res 64. This is a
synthetic empty scene, not trained weights. For migration, export the keys
below with np.savez from a trusted training session, converting tensors to
numeric arrays first. Do not load object .npy files. No remote numeric
release currently has a project-pinned digest, so downloads are disabled.
"""
from contextlib import ExitStack, contextmanager
from math import prod
import numpy as np

from taichi_forge_runtime.aot._archive import Archive, Budget

_WEIGHTS = {"model.xyz_encoder.params": 11445040, "model.xyz_sigmas.params": 3072,
            "model.rgb_net.params": 6656}
_BITS = "model.density_bitfield"
_LIMIT = 80 << 20


def _header(stream, key, words):
    version = np.lib.format.read_magic(stream)
    if version not in ((1, 0), (2, 0)):
        raise ValueError("Unsupported numeric checkpoint format")
    read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
    shape, order, dtype = read(stream)
    if key == _BITS:
        valid = dtype in (np.uint8, np.uint32) and shape == (words * 4 // dtype.itemsize,)
    else:
        valid = dtype in (np.float16, np.float32, np.float64)
        if key == "poses":
            valid &= len(shape) == 3 and 21 <= shape[0] <= 4096 and shape[1:] == (3, 4)
        elif key == "directions":
            valid &= shape == (640000, 3)
        elif key == "camera_angle_x":
            valid &= shape == ()
        else:
            valid &= shape == (_WEIGHTS[key],)
    if not valid or order or prod(shape) * dtype.itemsize != stream.remaining:
        raise ValueError(f"Invalid NGP array: {key}")
    return shape, dtype


@contextmanager
def checkpoint(path, words, full_resolution):
    if not str(path).lower().endswith(".npz"):
        raise ValueError("Use --model_path with a numeric .npz exported by the trainer")
    required = {*_WEIGHTS, _BITS, "poses", "directions" if full_resolution else "camera_angle_x"}
    allowed = required | {"camera_angle_x", "directions"}
    with Archive(path, budget=Budget(_LIMIT)) as archive, ExitStack() as files:
        keys = {name[:-4] for name in archive.NameToInfo if name.endswith(".npy")}
        if (len(keys) != len(archive.NameToInfo) or not required <= keys <= allowed
                or sum(item.file_size for item in archive.filelist) > _LIMIT):
            raise ValueError("Invalid NGP checkpoint keys or size")
        arrays = {}
        for key in keys:
            stream = files.enter_context(archive.open(key + ".npy"))
            arrays[key] = (stream, *_header(stream, key, words))

        def load(key):
            stream, shape, dtype = arrays.pop(key)
            return np.frombuffer(stream.read(), dtype=dtype).reshape(shape)

        yield load


def load_model(renderer, path, dtype):
    full = tuple(renderer.res) == (800, 800)
    with checkpoint(path, renderer.density_bitfield.shape[0], full) as load:
        populate(renderer, load, dtype)


def populate(renderer, load, dtype):
    for field, key in zip((renderer.hash_embedding, renderer.sigma_weights, renderer.rgb_weights), _WEIGHTS):
        field.from_numpy(load(key).astype(dtype, copy=False))
    renderer.density_bitfield.from_numpy(load(_BITS).view(np.uint32))
    renderer.pose.from_numpy(load("poses")[20].astype(dtype, copy=False))
    rays = load("directions") if tuple(renderer.res) == (800, 800) else renderer.get_direction(load("camera_angle_x").item())
    renderer.directions.from_numpy(rays[:, None, :].astype(dtype, copy=False))


def sample(path):
    weights = {key: np.zeros(n, np.float16) for key, n in _WEIGHTS.items()}
    weights[_BITS] = np.zeros(65536, np.uint32)
    poses = np.repeat(np.eye(3, 4, dtype=np.float32)[None], 21, axis=0)
    poses[:, 2, 3] = -1
    rays = np.zeros((640000, 3), np.float16)
    rays[:, 2] = 1
    with open(path, "xb") as dest:
        np.savez_compressed(dest, poses=poses, camera_angle_x=np.float32(0.7), directions=rays, **weights)


if __name__ == "__main__":
    import sys

    sample(sys.argv[1])
