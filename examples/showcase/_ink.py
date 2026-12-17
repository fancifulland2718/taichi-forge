"""Fixed procedural paper grain and wet-ink shading in normalized coordinates."""

import taichi_forge as ti

P = ti.math.vec2
V = ti.math.vec3
mix = ti.math.mix


@ti.func
def grain(p):
    q = ti.math.fract(p * P(0.1031, 0.1030))
    q += q.dot(q.yx + 33.33)
    return ti.math.fract((q.x + q.y) * q.x)


@ti.func
def noise(p):
    i = ti.floor(p)
    a = ti.math.fract(p)
    a = a * a * (3.0 - 2.0 * a)
    v = mix(grain(i), grain(i + P(1.0, 0.0)), a.x)
    w = mix(grain(i + P(0.0, 1.0)), grain(i + 1.0), a.x)
    return mix(v, w, a.y)


@ti.func
def fiber(q):
    return 0.44 * noise(q * 18) + 0.26 * noise(q * 62) + 0.19 * noise(q * 175) + 0.11 * noise(q * 440)


@ti.func
def paper(q):
    d = fiber(q)
    pulp = 0.032 * (d - 0.5) + 0.036 * (noise(q * 660) - 0.5) + 0.021 * (noise(q * P(124.0, 730.0)) - 0.5)
    return V(0.964, 0.95, 0.908) + pulp - 0.053 * q.norm_sqr()


@ti.func
def wash(q, density):
    # Let the paper show through diluted pigment.
    tone = ti.math.clamp(density, 0.0, 1.0)
    return mix(paper(q), V(0.032, 0.037, 0.041), tone) + 0.095 * tone * (1 - tone) * (noise(q * 430) - 0.5)
