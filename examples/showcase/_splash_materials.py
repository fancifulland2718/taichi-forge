"""Look development for the MPM density surface. All lighting is in linear RGB."""

import taichi_forge as ti
import _ink

V = ti.math.vec3
mix = ti.math.mix
smooth = ti.math.smoothstep


@ti.func
def studio(d, style):
    # Analytic environment with luminous panels and black flags. Directions
    # stay fixed in the studio as the camera moves.
    cool, warm = V(0.68, 0.88, 1.0), V(1.0, 0.83, 0.61)
    ambient = V(0.016, 0.021, 0.026)
    if style == 2:
        ambient, cool, warm = V(0.34, 0.46, 0.47), V(0.57, 1.0, 0.97), V(1.0, 0.93, 0.76)
    if style == 3:
        ambient, cool, warm = V(0.009, 0.019, 0.069), V(0.02, 0.65, 1.0), V(1.0, 0.08, 0.48)
    ceiling = ti.exp(-7 * (d.y - 0.82) ** 2)
    rim = ti.exp(-28 * (d.z + 0.59) ** 2) * (0.3 + 0.7 * ti.abs(d.x))
    panel = 1.0 - smooth(0.115, 0.165, ti.abs(d.x + 0.64 - 0.18 * d.y))
    panel *= smooth(-0.14, 0.12, d.y) * smooth(-0.65, -0.18, d.z)
    blade = (1.0 - smooth(0.012, 0.035, ti.abs(d.y - 0.39 - 0.37 * d.x))) * smooth(-0.6, 0.35, d.x)
    hair = ti.exp(-2800 * (d.y - 0.31 - 0.37 * d.x) ** 2) * smooth(-0.35, 0.42, d.x)
    horizon = ti.exp(-240 * (d.y + 0.26) ** 2) * smooth(-0.6, 0.2, -d.z)
    return (
        ambient * (0.29 + 1.3 * ceiling)
        + warm * (1.5 * ceiling + 0.52 * rim + 6.5 * panel + 4.0 * hair)
        + cool * (4.8 * blade + 1.7 * horizon + 2.9 * rim * ti.max(d.x, 0.0))
    )


@ti.func
def floor(p, style):
    q = p.xz - 0.5
    l2 = q.norm_sqr()
    pool = ti.exp(-3.9 * l2)
    color = V(0.002, 0.003, 0.006) + V(0.026, 0.012, 0.008) * pool
    if style == 2:
        color = V(0.135, 0.185, 0.162) + V(0.19, 0.23, 0.208) * pool
        color += V(0.082, 0.09, 0.057) * ti.sin(7 * q.y - 4 * q.x) * ti.exp(-1.7 * l2)
    if style == 3:
        color = V(0.001, 0.002, 0.009) + V(0.006, 0.004, 0.028) * pool
        color += V(0.002, 0.036, 0.07) * ti.exp(-5 * (q.x + 0.43) ** 2 - 2 * q.y**2)
    return color


@ti.func
def normal(soup: ti.template(), p):
    grad = V(0.0)
    for axis in ti.static(range(3)):
        d = ti.Vector.unit(3, axis) * 0.007
        grad[axis] = soup.sample(p - d).x - soup.sample(p + d).x
    return grad.normalized(1e-10)


@ti.func
def transmitted(soup: ti.template(), p, eye, n, mu, style):
    # Snell refraction at entry and first exit. Use an environment estimate
    # for further bounces and total internal reflection.
    eta = 1.0 / 1.34
    inside = ti.math.refract(-eye, n, eta)
    length = 0.002
    while length < 0.55:
        if soup.sample(p + inside * length).x < 0.24:
            break
        length += 0.005
    q = p + inside * length
    exit_n = normal(soup, q)
    outgoing = ti.math.refract(inside, -exit_n, 1.0 / eta)
    if outgoing.norm_sqr() < 1e-6:
        outgoing = ti.math.reflect(inside, exit_n)
    trans = ti.exp(-mu * length)
    back = studio(outgoing, style)
    if outgoing.y < -0.001:
        tiled = floor(q + outgoing * ((0.05 - q.y) / outgoing.y), style)
        back = 0.28 * back + tiled
    if style == 3:
        # A ring light below the fluid is visible through thin sheets.
        back += V(0.08, 1.0, 0.96) * 2.4 * ti.exp(-35 * (outgoing.y + 0.43) ** 2)
        back += V(0.42, 0.19, 0.93) * ti.exp(-24 * (outgoing.x - 0.35) ** 2)
    return trans, back


@ti.func
def visibility(soup: ti.template(), p, n):
    # Short-range occlusion plus a longer ray toward the key light.
    amount = 0.0
    for k in range(24):
        q = p + 0.004 * n + (0.007 + k * 0.017) * V(-0.52, 0.79, 0.32)
        amount += soup.sample(q).x
    return ti.exp(-0.45 * amount)


@ti.func
def finish(soup: ti.template(), p, eye, kind, style):
    key = V(-0.52, 0.79, 0.32)
    n = V(0.0, 1.0, 0.0)
    if kind == 1:
        n = (p - V(0.5, 0.072, 0.5)).normalized(1e-8)
    if kind == 2:
        n = normal(soup, p)
    nv = ti.math.clamp(n.dot(eye), 0.0, 1.0)
    reflected = studio(2.0 * nv * n - eye, style)
    vis = visibility(soup, p, n)
    shade = 0.1 + 0.90 * vis
    if kind == 2:
        # Recesses catch less of the studio reflection.
        refl_ray = 2.0 * nv * n - eye
        occlusion = 0.0
        for k in range(12):
            occlusion += soup.sample(p + 0.006 * n + (0.014 + 0.014 * k) * refl_ray).x
        reflected *= 0.24 + 0.76 * ti.exp(-0.69 * occlusion)
    radius = (p.xz - 0.5).norm()
    col = floor(p, style) * (0.96 - 0.68 * ti.exp(-53 * radius**2)) * shade
    if kind == 0:
        # Brushed inlay at the foot of the transparent basin.
        ring = ti.exp(-32000 * (radius - 0.468) ** 2)
        col += ring * (V(0.52, 0.30, 0.11) if style == 1 else V(0.14, 0.19, 0.22)) * (0.08 + 0.12 * vis)
        col += 0.017 * reflected * ti.exp(-4 * radius * radius)
    if kind == 1:
        metal = V(0.94, 0.56, 0.22)
        if style == 2:
            metal = V(0.44, 0.7, 0.68)
        if style == 3:
            metal = V(0.35, 0.54, 0.96)
        col = (0.054 + reflected * 0.72) * metal * shade
    if kind == 2:
        dye = soup.sample(p - eye * 0.007)
        fraction = ti.math.clamp(dye.y / ti.max(dye.x, 0.001), 0.0, 1.0)
        f = smooth(0.42, 0.58, fraction) if style == 1 else fraction
        fresnel = (1.0 - nv) ** 5
        diffuse = ti.max(0.0, n.dot(key)) * vis
        if style == 1:
            # Deep red clearcoat and a gold leaf conductor have distinct F0.
            base = mix(V(0.135, 0.003, 0.001), V(0.24, 0.078, 0.012), f)
            spec = mix(V(0.043, 0.037, 0.031), V(0.62, 0.285, 0.051), f)
            body = base * (0.205 + 1.1 * diffuse + 0.18 * ti.max(0.0, n.y))
            col = (body + (spec + (1 - spec) * fresnel) * reflected) * (0.70 + 0.30 * vis)
            col += V(0.94, 0.58, 0.11) * ti.exp(-440.0 * (fraction - 0.5) ** 2) * (0.11 + 0.62 * diffuse)
        else:
            mu = mix(V(31.0, 7.0, 13.0), V(4.0, 6.0, 9.0), f)
            milk = mix(V(0.006, 0.15, 0.126), V(0.69, 0.57, 0.39), f)
            if style == 3:
                mu = mix(V(40.0, 12.0, 6.3), V(10.0, 42.0, 6.1), f)
                milk = mix(V(0.002, 0.125, 0.33), V(0.25, 0.009, 0.43), f)
            trans, back = transmitted(soup, p, eye, n, mu, style)
            reflectance = 0.026 + 0.974 * fresnel
            scattering = milk * (1 - trans) * (0.36 + 0.74 * diffuse)
            if style == 2:
                scattering += milk * (0.09 + 0.09 * diffuse)
                reflectance = 0.072 + 0.928 * fresnel
                back = 0.12 * back + 0.29 * milk
            else:
                back = 1.23 * back + milk * 0.035
                scattering *= 0.28
                scattering += V(0.015, 0.33, 0.47) * (4 * f * (1 - f)) ** 3 * ti.exp(-0.16 * mu.y)
                reflectance = 0.118 + 0.882 * fresnel
                reflected += (
                    V(1.0, 0.85, 1.0)
                    * 6.0
                    * ti.exp(-152 * (2.0 * nv * n.y - eye.y - 0.74) ** 2)
                    * smooth(-0.52, 0.2, n.x)
                )
                interference = 0.51 + 0.49 * ti.cos(13 * nv + V(0.6, 2.7, 4.8))
                scattering += 0.75 * interference * (1 - nv) ** 3
            col = ((1 - reflectance) * (scattering + trans * back) + reflectance * reflected) * (0.33 + 0.67 * vis)
    # Filmic shoulder followed by display encoding.
    c = ti.max(col, 0.0)
    return ti.math.clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), 0.0, 1.0) ** (1.0 / 2.2)


@ti.func
def ink(soup: ti.template(), p, eye, kind, q):
    # Follow the camera ray into the advected pigment. The first layer
    # dominates, with a faint contribution from sheets behind it.
    amount = 0.0
    grain = _ink.fiber(q * 2.3)
    if kind == 0:
        r = (p.xz - 0.5).norm()
        shadow = 1.0 - visibility(soup, p, V(0.0, 1.0, 0.0))
        amount = (0.16 * shadow + 0.49 * ti.exp(-44 * r * r)) * (0.4 + grain)
    else:
        n = (p - V(0.5, 0.072, 0.5)).normalized(1e-9)
        if kind == 2:
            n = normal(soup, p)
        nv = ti.max(0.0, n.dot(eye))
        hill = ti.max(0.0, n.dot(V(-0.66, 0.68, 0.32)))
        shadow = 1.0 - visibility(soup, p, n)
        amount = 0.91 - 0.46 * hill + 0.17 * shadow
        if kind == 2:
            path, dark = 0.0, 0.0
            for i in range(48):
                z = 0.002 + i * 0.006
                sample = soup.sample(p - z * eye)
                d = ti.min(sample.x, 1.0)
                path += d
                dark += sample.y * ti.exp(-0.11 * i)
            dye = soup.surface_dye(p, eye)
            # Diffuse pigment attenuates light approximately exponentially.
            load = 1.0 - ti.exp(-ti.max(0.0, 2.75 * dye + 0.012 * dark) * (0.71 + 0.55 * grain))
            wet = 1.0 - ti.exp(-path * 0.22)
            amount = 0.048 + 0.20 * shadow + 0.112 * (1.0 - hill)
            amount += load * (0.67 + 0.22 * wet) - 0.075 * hill
            amount += (0.18 + 0.48 * grain) * (1.0 - smooth(0.0, 0.50, nv))
            amount += 0.18 * (1.0 - wet)
            amount -= 0.11 * smooth(0.76, 0.98, hill) * wet
            reflection = 2.0 * nv * n - eye
            shine = ti.exp(-91 * (reflection.y - 0.64 - 0.31 * reflection.x) ** 2)
            shine += 0.46 * ti.exp(-270 * (reflection.x + 0.7) ** 2) * smooth(0.12, 0.41, reflection.y)
            amount -= (0.215 + 0.19 * grain) * shine * (0.16 + 0.84 * load)
        amount += (grain - 0.50) * 0.172
    color = _ink.wash(q, amount)
    if kind == 0:
        light = ti.exp(-3.6 * (q - ti.math.vec2(-0.18, 0.17)).norm_sqr())
        sky = mix(V(0.32, 0.383, 0.406), V(0.70, 0.756, 0.746), light)
        color = sky + 0.065 * (grain - 0.5) - amount * 0.77
        color += 0.029 * (_ink.noise(q * 590) - 0.5)
    return color
