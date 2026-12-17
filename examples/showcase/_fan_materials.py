"""Pleated paper, open bamboo ribs, metallic inlay and lacquer ground."""

import numpy as np
import taichi_forge as ti
import _ink

P, V = ti.math.vec2, ti.math.vec3
smooth, mix = ti.math.smoothstep, ti.math.mix
array = ti.types.ndarray(ndim=2)


def frame_mesh(rows, pleats):
    fans = len(rows) // (pleats + 2)
    # Split each panel along constant radius and narrow the inner part to
    # a wooden rib. Track the polar paper coordinates even as the mesh folds.
    points = rows.reshape(fans, pleats + 2, 3)
    center = points[:, :1]
    a, b = points[:, 1:-1] - center, points[:, 2:] - center
    vertices, coords = [], []
    j = np.broadcast_to(np.arange(pleats), (fans, pleats))
    apex = np.broadcast_to(np.arange(fans)[:, None], j.shape)
    for material, corners in enumerate(
        (
            ((0.31, 0.0), (1.0, 0.0), (1.0, 1.0), (0.31, 1.0)),
            ((0.02, 0.02), (0.322, 0.35), (0.322, 0.65), (0.02, 0.98)),
        )
    ):
        for r, k in corners:
            vertices.append(center + r * ((1 - k) * a + k * b))
            coords.append(np.stack([j + k, np.full(j.shape, r), apex, np.full(j.shape, material)], -1))
    pos = np.stack(vertices, axis=2).reshape(-1, 3).astype("f")
    uv = np.stack(coords, axis=2).reshape(-1, 4).astype("f")
    idx = np.arange(len(pos), dtype="i").reshape(-1, 4)
    faces = idx[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    # A small turned stud anchors each fan. Rings have a cylindrical side,
    # a bevel and a shallow convex cap. Normals come from the actual facets.
    forward = a[:, 0] - b[:, -1]
    forward /= np.linalg.norm(forward, axis=1, keepdims=True)
    theta = np.arange(32) * (2 * np.pi / 32)
    forward = forward[:, None, :]
    up = np.array([0.0, 1.0, 0.0])
    axis = np.cross(up, forward)
    circle = np.cos(theta)[None, :, None] * forward + np.sin(theta)[None, :, None] * up
    hub = np.stack(
        [
            center + circle * r + axis * h
            for r, h in [
                (0.066, -0.046),
                (0.066, 0.036),
                (0.057, 0.054),
                (0.033, 0.055),
                (0.021, 0.063),
                (0.0001, 0.067),
            ]
        ],
        1,
    )
    start = len(pos)
    ids = np.arange(hub.size // 3, dtype="i").reshape(fans, -1, len(theta)) + start
    rim = np.roll(ids, -1, axis=2)
    studs = np.stack([ids[:, :-1], rim[:, :-1], ids[:, 1:], rim[:, :-1], rim[:, 1:], ids[:, 1:]], -1)
    info = np.zeros((*hub.shape[:-1], 4), "f")
    info[:, :, :, 1] = np.arange(6)[None, :, None]
    info[:, :, :, 3] = 2.0
    return (
        np.vstack([pos, hub.reshape(-1, 3).astype("f")]),
        np.vstack([faces, studs.reshape(-1, 3)]),
        np.vstack([uv, info.reshape(-1, 4)]),
    )


@ti.func
def vector(a: ti.template(), i, k):
    return V(a[i, k], a[i, k + 1], a[i, k + 2])


@ti.kernel
def camera(rays: array, w: ti.i32, yaw: ti.f32, pitch: ti.f32, zoom: ti.f32, single: ti.i32):
    for i in range(rays.shape[0]):
        x = ((i % w + 0.5) / w - 0.5) * zoom
        y = (0.5 - (i // w + 0.5) / w) * zoom
        side = V(ti.cos(yaw), 0.0, -ti.sin(yaw))
        eye = V(ti.sin(yaw) * ti.cos(pitch), ti.sin(pitch), ti.cos(yaw) * ti.cos(pitch))
        focus = V(0.0, 0.45, 1.51) if single else V(0.04, 0.99, 0.55)
        # A long lens keeps the folds legible, with some perspective at the tips.
        origin = focus + eye * 10.0
        d = (side * x + eye.cross(side) * y - 10.0 * eye).normalized()
        for k in ti.static(range(3)):
            rays[i, k], rays[i, k + 4] = origin[k], d[k]
        rays[i, 3], rays[i, 7] = 0.0003, 40.0


@ti.func
def cloud(p):
    return (
        0.51 * _ink.noise(p) + 0.27 * _ink.noise(p * 2.23) + 0.15 * _ink.noise(p * 5.13) + 0.07 * _ink.noise(p * 13.3)
    )


@ti.func
def decorate(uv, style, view, n, reflection):
    k, r, fan, wood = uv
    fan = ti.round(fan)
    angle = (k - 15.0) * (2.78 / 30.0)
    p = r * P(ti.sin(angle), ti.cos(angle))
    x, y = p.x, p.y
    f = ti.math.fract(k)
    nv = ti.abs(n.dot(view))
    glint = 0.21 + 0.79 * smooth(-0.32, 0.82, reflection.y + 0.32 * reflection.x)
    raw = _ink.noise(p * 405)
    grain = 0.44 * _ink.noise(p * P(368.0, 39.0)) + 0.56 * raw
    fleck = _ink.noise(p * 157.0)
    leaf = V(1.0, 0.54, 0.095)
    metal = 0.0
    ink = V(0.005, 0.014, 0.021)
    # Sizing and paper fibers catch light differently across the fold.
    paper = V(0.93, 0.81, 0.61)
    sheen = 0.12
    if style == 1 or style == 2 or style == 4:
        # Layered mountain ridges. The brush texture lives in material space.
        rear = cloud(P(x * 4.0 + fan * 7.0, 2.4))
        arc = 0.13 * ti.sin(5.0 * x + fan * 3.0) + 0.11 * ti.sin(9.0 * x + fan)
        peak = 0.395 + 0.49 * rear + 0.35 * arc
        sun = (p - P(-0.19 + 0.42 * (fan % 2.0), 0.749)).norm()
        if style == 1:
            paper = mix(V(0.13, 0.002, 0.003), V(0.73, 0.036, 0.007), smooth(0.37, 1.0, r))
            if fan > 0.5:
                paper = mix(V(0.004, 0.018, 0.023), V(0.018, 0.147, 0.128), r)
            if sun < 0.126 and fan < 0.5:
                metal = 1.0
            if y < peak:
                paper = mix(V(0.042, 0.008, 0.007), V(0.55, 0.105, 0.012), smooth(0.41, peak + 0.08, y))
                metal = 0.23 + 0.14 * rear
            if y < 0.494 + 0.45 * arc + 0.093 * cloud(P(x * 8.0 + fan, 1.0)):
                paper = V(0.004, 0.012, 0.021)
                metal = 0.0
                curve = y + 0.044 * ti.sin(9.0 * x + 1.7) + 0.051 * ti.sin(6.0 * x + 3.0 * y)
                if ti.sin(145.0 * curve + 3.0 * ti.cos(7.0 * x + fan)) > 0.77:
                    metal = 0.77
            if fan > 0.5:
                metal *= 0.29
            if fleck > 0.844 and (raw > 0.58 or _ink.noise(p * 73.0) > 0.71):
                metal = 1.0
            if ti.abs(y - peak) < 0.004:
                metal = 1.0
        else:
            paper = V(0.96, 0.9, 0.75)
            ink = V(0.003, 0.033, 0.035) if style == 2 else V(0.008, 0.009, 0.01)
            if sun < 0.112 and fan < 0.5:
                paper = V(0.84, 0.045, 0.009) if style == 2 else V(0.95, 0.938, 0.88)
            for layer in ti.static(range(4)):
                ridge = 0.26 + 0.55 * cloud(P(4.0 * x + fan * 9.0, 9.0 * layer + 1.2)) + 0.067 * (2 - layer) + 0.6 * arc
                depth = ridge - y + 0.029 * (fleck - 0.5)
                if depth > 0.0:
                    stroke = (0.32 + 0.18 * layer) * (0.62 + 0.38 * ti.exp(-9.0 * depth))
                    if style == 2:
                        paper = mix(paper, mix(V(0.035, 0.36, 0.29), ink, layer / 3.0), stroke)
                    else:
                        paper = mix(paper, ink, stroke)
                    if depth < 0.008 and style == 2:
                        metal = 0.81
            if style == 4:
                paper *= 0.79 + 0.33 * cloud(p * 17.0)
        if 0.935 < r < 0.942 or 0.963 < r < 0.971 or r > 0.987 or r < 0.334:
            metal = 1.0
        if style == 4:
            metal *= 0.0
    else:
        # View-dependent interference on nacre with radial filigree.
        film = 13.0 * nv + 5.0 * r + 0.64 * ti.sin(7.0 * angle) + 0.55 * grain
        hue = 0.5 + 0.5 * ti.cos(film + V(0.1, 2.15, 4.18))
        paper = V(0.012, 0.021, 0.094) + hue**2 * V(0.36, 0.54, 0.75)
        paper *= (0.13 + 0.8 * r**2) * (0.55 + 0.45 * ti.cos(1.2 * k) ** 2)
        leaf = V(0.47, 0.58, 0.92) + 0.31 * ti.cos(5 * r + V(0.0, -2.0, 2.0))
        petal = r + 0.071 * ti.cos(31.4159 * angle + 0.3 * fan)
        if ti.abs(petal - 0.802) < 0.008 or ti.abs(petal - 0.835) < 0.004 or ti.abs(petal - 0.714) < 0.003:
            metal = 1.0
        if ti.min(f, 1.0 - f) < 0.038 or r > 0.975 or r < 0.344:
            metal = 0.92
        if ti.sin(185 * r - 11 * ti.cos(16.0 * angle)) > 0.9:
            paper *= 1.45
        sheen = 0.76
    if wood > 0.5:
        paper = V(0.12, 0.042, 0.012) if style == 1 else V(0.48, 0.29, 0.12)
        if style == 3:
            paper = V(0.04, 0.052, 0.14)
        if style == 4:
            paper = V(0.047, 0.042, 0.039)
        metal = 0.75 if (f < 0.39 or f > 0.61 or r < 0.135) else 0.13
        if style == 4:
            metal = 0.0
        paper *= 0.7 + 0.55 * ti.cos(52.0 * f)
    if wood > 1.5:
        metal = 1.0
        leaf *= 0.31 if r < 0.85 or 2.68 < r < 3.1 else 1.0
        if style == 4:
            leaf = V(0.19, 0.15, 0.10)
    crease = smooth(0.001, 0.08, ti.min(f, 1.0 - f))
    paper *= (0.69 + 0.31 * crease) * (0.82 + 0.34 * grain)
    paper *= 0.42 + 0.58 * smooth(0.29, 0.68, r)
    # Broad grazing reflection on fibers, narrower strip highlights on foil.
    lobe = ti.exp(-27 * (reflection.y - 0.61 + 0.29 * reflection.x) ** 2)
    strip = ti.exp(-104 * (reflection.x + 0.57 - 0.1 * reflection.y) ** 2)
    foil = leaf * (0.095 + 0.53 * glint + 0.14 * grain + 0.13 * fleck)
    color = mix(paper, foil, metal)
    gloss = leaf * metal * (0.03 + 1.26 * lobe + 1.82 * strip) * (0.36 + grain)
    gloss += (1 - metal) * sheen * (0.4 * strip + 0.51 * lobe + (1 - nv) ** 3) * V(0.91, 0.94, 1.0)
    if fan > 0.5:
        color *= 0.45 if style == 1 or style == 3 else 0.72
        gloss *= 0.19
    return color, gloss


@ti.kernel
def project(
    rays: array,
    verts: array,
    faces: array,
    uv: array,
    ids: array,
    hits: array,
    surface: array,
    style: ti.i32,
    bounce: ti.i32,
):
    for i in range(rays.shape[0]):
        o, d = vector(rays, i, 0), vector(rays, i, 4)
        prim = ids[i, 0]
        n = V(0.0, 1.0, 0.0)
        pos = o - d * (o.y / d.y)
        tint = V(0.009, 0.013, 0.016) + V(0.058, 0.025, 0.012) * ti.exp(-0.22 * pos.norm_sqr())
        if style == 2 or style == 4:
            tint = V(0.55, 0.67, 0.63) + 0.17 * ti.sin(0.9 * pos.x - 1.1 * pos.z)
            if style == 4:
                tint = V(0.27, 0.325, 0.315) + 0.057 * ti.sin(1.3 * pos.z + 0.3 * pos.x)
        if style == 3:
            tint = V(0.002, 0.004, 0.023) + V(0.021, 0.065, 0.122) * ti.exp(-0.22 * pos.norm_sqr())
        gloss = V(0.0)
        if prim >= 0:
            pos = o + d * hits[i, 0]
            a, b, c = faces[prim, 0], faces[prim, 1], faces[prim, 2]
            p0 = vector(verts, a, 0)
            n = (vector(verts, c, 0) - p0).cross(vector(verts, b, 0) - p0).normalized(1e-9)
            if n.dot(d) > 0.0:
                n = -n
            u, v = hits[i, 1], hits[i, 2]
            st = ti.math.vec4(0.0)
            for j in ti.static(range(4)):
                st[j] = (1 - u - v) * uv[a, j] + u * uv[b, j] + v * uv[c, j]
            tint, gloss = decorate(st, style, -d, n, ti.math.reflect(d, n))
        if bounce == 0:
            for j in ti.static(range(3)):
                surface[i, j] = pos[j]
                surface[i, j + 3] = n[j]
                surface[i, j + 6] = tint[j]
                surface[i, j + 10] = gloss[j]
                rays[i, j] = pos[j]
            surface[i, 9] = 0.0
            surface[i, 13] = hits[i, 0]
            rays[i, 5] = -d.y
            rays[i, 7] = 20.0 if prim < 0 else 0.001
        elif prim >= 0 and surface[i, 13] < 0.0:
            # A floor hit sees the actual folded silhouette from below.
            factor = (0.53 if style == 1 or style == 3 else 0.14) * ti.exp(-0.8 * hits[i, 0])
            for j in ti.static(range(3)):
                surface[i, j + 6] = mix(surface[i, j + 6], 0.53 * tint[j] + 0.21 * gloss[j], factor)
            surface[i, 13] = -1.0 - hits[i, 0]


@ti.kernel
def finish(surface: array, count: ti.i32, style: ti.i32, rgb: array):
    for i in range(surface.shape[0]):
        n = vector(surface, i, 3)
        key = surface[i, 9] / count
        ambient = (0.185 + 0.095 * n.y + 0.061 * n.z) * V(0.8, 0.89, 1.0)
        tint = vector(surface, i, 6)
        gloss = vector(surface, i, 10)
        if style == 2 or style == 4:
            ambient += 0.14
        col = tint * (ambient + key * V(1.19, 1.02, 0.88)) + gloss * (0.32 + 0.96 * key)
        if surface[i, 13] < 0:
            pos = vector(surface, i, 0)
            col *= 0.49 + 0.51 * key
            col *= 0.65 + 0.35 * ti.exp(-0.09 * pos.norm_sqr())
        if style == 3:
            col += tint * 0.16
        for k in ti.static(range(3)):
            rgb[i, k] = col[k]


@ti.kernel
def lens(surface: array, rgb: array, w: ti.i32, image: ti.types.ndarray(ndim=3)):
    for i in range(rgb.shape[0]):
        x, y = i % w, i // w
        depth = surface[i, 13]
        blur = 0.005 * ti.max(0.0, depth - 10.26)
        if depth < 0.0:
            blur = 0.003 + 0.004 * ti.min(4.0, -1.0 - depth)
        radius = w * blur
        col = vector(rgb, i, 0)
        weight = 1.0
        if radius > 0.55:
            for j in range(28):
                theta = j * 2.399963
                r = radius * ti.sqrt((j + 0.5) / 28.0)
                ix = ti.math.clamp(x + ti.cast(ti.round(r * ti.cos(theta)), ti.i32), 0, w - 1)
                iy = ti.math.clamp(y + ti.cast(ti.round(r * ti.sin(theta)), ti.i32), 0, w - 1)
                k = ix + w * iy
                if surface[k, 13] < 0.0 or surface[k, 13] > 10.18:
                    col += vector(rgb, k, 0)
                    weight += 1.0
        col /= weight
        col *= 1.0 - 0.58 * ((x / w - 0.5) ** 2 + (y / w - 0.5) ** 2)
        mapped = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14)
        for k in ti.static(range(3)):
            image[y, x, k] = ti.cast(255 * ti.math.clamp(mapped[k], 0.0, 1.0) ** (1.0 / 2.2), ti.u8)
