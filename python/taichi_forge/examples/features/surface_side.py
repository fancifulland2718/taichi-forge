"""Conservative side test for a single known embedded shell in local f32 coordinates."""

import sys

import numpy as np
import taichi_forge as ti


def orientation(data, logical, *, embedded=False):
    """Return the outward multiplier, or zero to disable the shortcut.

    Recheck each new configuration. The caller must establish absence of
    self-intersection separately. Here the inputs are generated solids.
    """
    topo = data.topology
    diag = topo.diagnostics
    if not embedded or len(diag.components) != 1 or not diag.components[0].volume_applicable:
        return 0
    x = np.asarray(logical, np.float32)
    geometry = topo.measure(x, near=1e-3)
    if geometry.zero.size or geometry.near.size:
        return 0
    # Stay away from under/overflow in the f32 cross-product norm used
    # for corner angles. Rescale extreme assets into this example's range.
    if np.sqrt(geometry.area.min()) < 2.0**-24 or np.abs(x).max() > 2.0**24:
        return 0
    normals = data.normals(x)
    # All incident face normals must project positively on the feature.
    # Then the length of their (positive weighted) sum is at least
    # min_cos times the sum of the weights, even at high-valence vertices.
    for feature in (normals.edge[data.incidence.opposite], normals.vertex[data.triangles]):
        cosine = np.sum(feature * normals.face[:, None, :], axis=-1)
        if not np.all(cosine > 0.05):
            return 0
    return int(np.sign(geometry.signed_volumes[0]))


@ti.func
def side(p, h, corners: ti.template(), positions: ti.template(), outward):
    """Consume an existing closest hit. Only read signed_distance when signed_valid."""
    valid = h.index >= 0 and 0.0 <= h.distance_squared < ti.math.inf
    distance = ti.sqrt(h.distance_squared)
    local = 0
    zero = valid and distance == 0.0 and (p == h.point).all()
    if valid and outward != 0 and distance > 0.0:
        ids = corners.surface.indices(h.index)
        face = corners.face[h.face]
        n = face
        # The corner opposite a zero weight identifies the edge. At a
        # vertex two weights vanish, so vertex selection takes precedence.
        eps = 16.0 * 2.0**-23
        for k in ti.static(range(3)):
            if h.weights[k] <= eps:
                n = corners.edge[corners.opposite[h.face][k]]
        for k in ti.static(range(3)):
            if h.weights[k] >= 1.0 - 2.0 * eps:
                n = corners.vertex[corners.surface.vertices[h.index][k]]
        scale = ti.abs(p).max()
        for k in ti.static(range(3)):
            scale = ti.max(scale, ti.abs(positions[ids[k]]).max())
        gap = p - h.point
        projection = gap.dot(n)
        support = gap.dot(face)
        guard = eps * (scale + distance)
        consistent = (projection > guard and support > guard) or (projection < -guard and support < -guard)
        if consistent and n.norm_sqr() > 0.5 and h.weights.min() >= -eps and ti.abs(h.weights.sum() - 1.0) <= eps:
            local = ti.select(projection < 0, -1, 1)
    return ti.Struct(
        valid=valid,
        distance=distance,
        zero=zero,
        local_side=local,
        signed_valid=local != 0,
        signed_distance=distance * (local * outward) if local != 0 else 0.0,
    )


def example():
    shell = ti.geometry.SurfaceData.washer(0.25, 0.75, 0.125)
    mesh = shell.mesh()
    attrs = shell.corners(mesh, features=True)
    outward = orientation(shell, shell.positions, embedded=True)
    attrs.refresh(mesh.positions)

    @ti.kernel
    def query(x: ti.template(), p: ti.math.vec3, sign: ti.i32) -> ti.math.vec2:
        h = mesh.faces.closest_point(p, x)
        result = side(p, h, attrs, x, sign)
        return ti.math.vec2(ti.cast(result.signed_valid, ti.f32), result.signed_distance)

    for point in ([0.12, 0.04, 0.01], [0.38, 0.06, 0.05]):
        known, value = query(mesh.positions, point, outward)
        print(point, value if known else "needs classification")


if __name__ == "__main__":
    arch = getattr(ti, sys.argv[1] if len(sys.argv) > 1 else "cpu")
    ti.init(arch=arch, enable_fallback=False, offline_cache=False)
    assert ti.cfg.arch == arch
    example()
