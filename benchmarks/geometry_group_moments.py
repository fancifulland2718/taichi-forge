"""Grouped world-space forces and local first moments. NumPy example only."""

import numpy as np


def summarize(group, centers, point, force, *, tensor=False):
    """Return occupied group IDs, resultants and either couples or force dyadics.

    The caller supplies membership. Keep the same groups even when changing
    the point at which each force acts. No filtering or rebinding here.
    """
    g = np.asarray(group)
    c, x, f = (np.asarray(a, dtype=np.float64) for a in (centers, point, force))
    if (
        g.ndim != 1
        or g.dtype.kind not in "iu"
        or c.ndim != 2
        or c.shape[1] != 3
        or x.shape != (len(g), 3)
        or f.shape != x.shape
        or (g < 0).any()
        or (g >= len(c)).any()
        or not all(np.isfinite(a).all() for a in (c, x, f))
    ):
        raise ValueError("expected valid group indices and finite world XYZ rows")
    keys, inv = np.unique(g, return_inverse=True)
    r = x - c[g]
    terms = f[:, :, None] * r[:, None, :] if tensor else np.cross(r, f)
    result = np.zeros((len(keys), 3))
    moment = np.zeros((len(keys), *terms.shape[1:]))
    np.add.at(result, inv, f)
    np.add.at(moment, inv, terms)
    return keys, result, moment


def couple(d):
    """Axial vector of D minus its transpose for D = sum f outer r."""
    return np.stack(
        (
            d[..., 2, 1] - d[..., 1, 2],
            d[..., 0, 2] - d[..., 2, 0],
            d[..., 1, 0] - d[..., 0, 1],
        ),
        axis=-1,
    )


def main():
    # One 0.75 mm bin. Coordinates in mm, forces in N.
    c = np.zeros((1, 3))
    x = np.array([[-0.25, 0, 0], [0.25, 0, 0]])
    for axis in (1, 0):
        f = np.array([-1.0, 1.0])[:, None] * np.eye(3)[axis]
        _, total, d = summarize([0, 0], c, x, f, tensor=True)
        print(
            "F", total[0], "couple", couple(d)[0], "unit x extension work", d[0, 0, 0]
        )
    # A zero first moment still does not determine nonlinear work.
    x = np.vstack((x, c))
    f = np.array([[1.0, 0, 0], [1, 0, 0], [-2, 0, 0]])
    _, total, d = summarize([0, 0, 0], c, x, f, tensor=True)
    print(
        "F",
        total[0],
        "max |D|",
        abs(d).max(),
        "quadratic work (x displacement = x squared / 1 mm)",
        np.sum(f[:, 0] * x[:, 0] ** 2),
    )


if __name__ == "__main__":
    main()
