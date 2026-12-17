"""Analytic horizontal strokes and pins, adapted from the supplied dual-projection study."""

from math import pi, sin, sqrt
import numpy as np

WIDTH = dict(T=0.86, A=0.96, I=0.209, C=0.94, H=0.84, F=0.706, O=0.99, R=0.824, G=0.977, E=0.727)
NAMES = ("TAICHI", "FORGE")
TRACK = 0.103
THICK = 0.203


def merge(spans, eps=1e-10):
    out = []
    for a, b in sorted(spans):
        if b <= a:
            continue
        if out and a <= out[-1][1] + eps:
            out[-1] = out[-1][0], max(b, out[-1][1])
        else:
            out.append((a, b))
    return out


def glyph(letter, y):
    w, t = WIDTH[letter], THICK
    if letter == "T":
        return [(0, w)] if y >= 0.812 else [((w - t) / 2, (w + t) / 2)]
    if letter == "A":
        a = 0.353 * y
        b = 0.211 + 0.305 * y
        return [(a, w - a)] if 0.205 <= y <= 0.38 else merge([(a, b), (w - b, w - a)])
    if letter == "I":
        return [(0, w)]
    if letter in ("O", "C", "G"):
        q = abs(2 * y - 1)
        ro = w / 2 * sqrt(max(0.0, 1 - q * q))
        ri = (w / 2 - t) * sqrt(max(0.0, 1 - (q / 0.623) ** 2))
        h = w / 2
        spans = [(h - ro, h - ri), (h + ri, h + ro)]
        if letter == "C" and 0.355 < y < 0.645:
            spans = spans[:1]
        if letter == "G":
            if 0.33 < y < 0.653:
                spans = spans[:1]
            if 0.347 < y < 0.516:
                spans += [(0.495, w)]
            if 0.055 < y < 0.372:
                spans += [(w - 0.195, w)]
        return merge(spans)
    if letter == "H":
        return [(0, w)] if 0.402 < y < 0.592 else [(0, t), (w - t, w)]
    if letter in ("F", "E"):
        if y > 0.818 or (letter == "E" and y < 0.182):
            return [(0, w)]
        if 0.41 < y < 0.583:
            return [(0, w * 0.88)]
        return [(0, t)]
    if letter == "R":
        spans = [(0.0, t)]
        if y > 0.355:
            h = 0.469
            q = abs(y - 0.6775)
            ro = 0.335 * sqrt(max(0.0, 1 - (q / 0.3225) ** 2))
            ri = 0.122 * sqrt(max(0.0, 1 - (q / 0.143) ** 2))
            spans += [(0.0, h + ro)] if ri == 0.0 else [(h + ri, h + ro)]
        if y < 0.45:
            x = 0.595 - 0.64 * y
            spans += [(x, x + 0.229)]
        return merge(spans)
    raise ValueError(letter)


def target(word, y):
    cursor = -0.5 * (sum(WIDTH[c] for c in word) + TRACK * (len(word) - 1))
    out = []
    for c in word:
        out.extend((cursor + a, cursor + b) for a, b in glyph(c, y))
        cursor += WIDTH[c] + TRACK
    return out


def split_to(spans, count):
    # Preserve all gaps. Split only the broadest visible strokes.
    result = list(spans)
    while len(result) < count:
        i = max(range(len(result)), key=lambda i: result[i][1] - result[i][0])
        a, b = result[i]
        result[i : i + 1] = [(a, (a + b) / 2), ((a + b) / 2, b)]
    return result


def make_seed(rows=32, samples=17):
    """Return (n, samples, 3) straight pieces and a middle pin for each.
    Final curves should pass through pins, hold endpoint positions, and stay
    monotone in x,z. Rows are independent. The midpoint constraints are 3D.
    """
    if rows < 12 or samples < 5 or samples % 2 != 1:
        raise ValueError("use at least 12 rows and an odd sample count of at least 5")
    pieces, pins = [], []
    u = np.linspace(0, 1, samples)
    for j in range(rows):
        y = (j + 0.5) / rows
        xs, zs = (target(word, y) for word in NAMES)
        n = max(len(xs), len(zs))
        for k, ((a, b), (c, d)) in enumerate(zip(split_to(xs, n), split_to(zs, n))):
            bend = 0.155 * sin(2 * pi * y + 0.75 * k)
            pieces.append(np.stack([a + (b - a) * u, np.full_like(u, y - 0.5), c + (d - c) * u], axis=-1))
            pins.append([a + (b - a) * (0.5 + bend), y - 0.5, c + (d - c) * (0.5 - bend)])
    return np.array(pieces), np.array(pins)


def check(wires, rows, tol=2e-6):
    if not np.isfinite(wires).all() or np.max(np.ptp(wires[:, :, 1], axis=1)) >= tol:
        raise ValueError("nonfinite input or a wire that leaves its layer")
    for axis, word in ((0, NAMES[0]), (2, NAMES[1])):
        if np.min(np.diff(wires[:, :, axis], axis=1)) < -tol:
            raise ValueError("backtracking in a projected stroke")
        for j in range(rows):
            y = (j + 0.5) / rows
            selected = np.abs(wires[:, 0, 1] + 0.5 - y) < tol
            v = wires[selected, :, axis]
            spans = merge(zip(v[:, 0], v[:, -1]), eps=tol)
            np.testing.assert_allclose(spans, target(word, y), atol=tol, rtol=0.0)
    return len(wires)
