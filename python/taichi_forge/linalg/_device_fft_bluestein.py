"""Batched chirp convolutions along arbitrary strided axes of a compact FFT."""

import math

import taichi_forge as ti


def make_bluestein(dtype, sign, width, read_pair, write_pair):
    """Build device functions. Each padded line shares the last line's chirp spectrum."""

    @ti.func
    def chirp(j, size: ti.template()):
        # Reduce j*j modulo 2N before conversion to the working precision.
        # Avoid both signed overflow and a shaderInt64 requirement for f32.
        period = ti.static(2 * size)
        phase = 0
        if ti.static(size <= 46341):
            phase = (j * j) % period
        else:
            a, b = j, j
            while b > 0:
                if b & 1:
                    phase = (phase + a) % period
                a = (a + a) % period
                b = b >> 1
        if phase > size:
            phase -= period
        angle = dtype(ti.static(sign * math.pi / size)) * ti.cast(phase, dtype)
        c, s = ti.cos(angle), ti.sin(angle)
        if phase == 0:
            c, s = dtype(1.0), dtype(0.0)
        elif phase == size:
            c, s = dtype(-1.0), dtype(0.0)
        return c, s

    @ti.func
    def root(k, span: ti.template()):
        angle = dtype(ti.static(math.pi / span)) * ti.cast(k, dtype)
        c, s = ti.cos(angle), ti.sin(angle)
        if 2 * k == span:
            c, s = dtype(0.0), dtype(1.0)
        return c, s

    @ti.func
    def transform_axis(
        work: ti.template(), aux: ti.template(), size: ti.template(), stride: ti.template(),
        lines: ti.template(), length: ti.template(), levels: ti.template(),
    ):
        # L data rows and one even convolution kernel. Both ends of the
        # kernel row represent lags -(N-1)..N-1. Rewrite every padding cell.
        for flat in range((lines + 1) * length):
            line, j = flat // length, flat % length
            re, im = dtype(0.0), dtype(0.0)
            if line == lines:
                lag = ti.min(j, length - j)
                if lag < size:
                    c, s = chirp(lag, size)
                    re, im = c, -s
            elif j < size:
                point = (line // stride * size + j) * stride + line % stride
                ar, ai = read_pair(work, point // width, point % width)
                c, s = chirp(j, size)
                re, im = ar * c - ai * s, ar * s + ai * c
            aux[flat, 0], aux[flat, 1] = re, im

        # Forward decimation in frequency leaves both spectra in the same
        # bit-reversed order. Inverse decimation in time consumes that order.
        for stage in ti.static(range(levels)):
            for flat in range((lines + 1) * (length // 2)):
                span = ti.static(length >> (stage + 1))
                k = flat % span
                left = 2 * (flat - k) + k
                right = left + span
                ar, ai = aux[left, 0], aux[left, 1]
                br, bi = aux[right, 0], aux[right, 1]
                c, s = root(k, span)
                dr, di = ar - br, ai - bi
                aux[left, 0], aux[left, 1] = ar + br, ai + bi
                aux[right, 0], aux[right, 1] = dr * c + di * s, di * c - dr * s

        for flat in range(lines * length):
            at = lines * length + flat % length
            ar, ai = aux[flat, 0], aux[flat, 1]
            br, bi = aux[at, 0], aux[at, 1]
            # Normalize the internal convolution independently of output_scale.
            inv = dtype(ti.static(1.0 / length))
            br, bi = br * inv, bi * inv
            aux[flat, 0], aux[flat, 1] = ar * br - ai * bi, ar * bi + ai * br

        for stage in ti.static(range(levels)):
            for flat in range(lines * (length // 2)):
                span = ti.static(1 << stage)
                k = flat % span
                left = 2 * (flat - k) + k
                right = left + span
                ar, ai = aux[left, 0], aux[left, 1]
                br, bi = aux[right, 0], aux[right, 1]
                c, s = root(k, span)
                tr, tj = br * c - bi * s, br * s + bi * c
                aux[left, 0], aux[left, 1] = ar + tr, ai + tj
                aux[right, 0], aux[right, 1] = ar - tr, ai - tj

        for flat in range(lines * size):
            line, j = flat // size, flat % size
            point = (line // stride * size + j) * stride + line % stride
            at = line * length + j
            ar, ai = aux[at, 0], aux[at, 1]
            c, s = chirp(j, size)
            write_pair(work, point // width, point % width, ar * c - ai * s, ar * s + ai * c)

    return transform_axis
