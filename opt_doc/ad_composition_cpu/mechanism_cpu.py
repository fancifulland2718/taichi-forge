"""CPU evidence for mutable storage, function lowering, and residual linearization."""

import json

import numpy as np
import taichi_forge as ti


def init(**options):
    ti.init(
        arch=ti.cpu,
        enable_fallback=False,
        offline_cache=False,
        default_fp=ti.f64,
        cpu_max_num_threads=1,
        **options,
    )


def writes():
    """Compare reverse rules for total replacement across two disjoint inputs."""
    init()
    vector = ti.types.ndarray(ti.f32, ndim=1)
    x, z, y = [ti.ndarray(ti.f32, 1, needs_grad=True) for _ in range(3)]
    x.fill(2)
    z.fill(5)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)

    @ti.kernel
    def scale(src: vector, dst: vector, factor: ti.f32):
        for i in src:
            dst[i] = factor * src[i]

    @ti.kernel
    def observe(src: vector):
        loss[None] = src[0]

    results = {}
    for kind in ("kernel", "native"):
        for buf in (x, z, y):
            buf.grad.fill(0)
        with ti.ad.Tape(loss):
            for src, factor in ((x, 2), (z, 3)):
                if kind == "kernel":
                    scale(src, y, factor)
                else:
                    ti.algorithms.experimental_transform(src, y, scale=factor, method="cpu_native")
            observe(y)
        result = [float(b.grad[0]) for b in (x, z, y)]
        assert loss[None] == 15
        np.testing.assert_equal(result, [0, 3, 0] if kind == "kernel" else [2, 3, 1])
        results[kind] = dict(loss=loss[None], dx_dz_remaining_dy=result)
    return results


def material_call(promotion, warm):
    init(auto_real_function=promotion, auto_real_function_threshold_us=0)
    strain = ti.field(ti.f64, shape=(), needs_grad=True)
    result = ti.field(ti.f64, shape=(), needs_grad=True)
    strain[None] = 0.5

    @ti.func
    def stress(e: ti.f64) -> ti.f64:
        return e + 2.0 * e**3

    @ti.kernel
    def warm_sites():
        result[None] = stress(strain[None]) + stress(0.0) + stress(1.0)

    @ti.kernel
    def evaluate():
        result[None] = stress(strain[None])

    if warm:
        warm_sites()
    try:
        with ti.ad.Tape(result):
            evaluate()
    except ti.TaichiCompilationError as error:
        message = "Real function in gradient kernels unsupported"
        assert promotion and warm and message in str(error)
        assert result[None] == 0.75
        return dict(primal=result[None], reverse_error=message)
    assert not (promotion and warm)
    np.testing.assert_equal([result[None], strain.grad[None]], [0.75, 2.5])
    return dict(primal=result[None], derivative=strain.grad[None])


def rectangular_action(state, rate, direction, weight):
    """Pack (du0, du1, dk) into the domain of a frozen residual linearization."""

    def buffer(dtype, values):
        data = np.asarray(values, dtype=np.int32 if dtype == ti.i32 else np.float32)
        array = ti.ndarray(dtype, shape=data.shape)
        array.from_numpy(data)
        return array

    vector = ti.types.ndarray(ti.f32, ndim=1)
    index = ti.types.ndarray(ti.i32, ndim=1)

    @ti.kernel
    def apply(n: ti.i32, topology: index, numeric: vector, v: vector, out: vector):
        for i in range(n):
            u = numeric[i]
            tangent = (1.0 + 3.0 * numeric[2] * u**2) * v[i] + u**3 * v[2]
            flux = numeric[3] * v[topology[0]]
            out[i] = tangent + (flux if i == topology[0] else -flux)

    @ti.kernel
    def transpose(n: ti.i32, topology: index, numeric: vector, w: vector, out: vector):
        for i in range(n):
            val = 0.0
            if i < 2:
                val = (1.0 + 3.0 * numeric[2] * numeric[i]**2) * w[i]
                if i == topology[0]:
                    val += numeric[3] * (w[0] - w[1])
            else:
                val = numeric[0]**3 * w[0] + numeric[1]**3 * w[1]
            out[i] = val

    operator = ti.linalg.LinearOperator.from_kernel(
        apply, (2, 3), buffer(ti.i32, [0]), adjoint=transpose,
        numeric=buffer(ti.f32, [*state, rate, 0.7]),
    )
    av = operator.apply(buffer(ti.f32, direction)).to_numpy()
    atw = operator.adjoint().apply(buffer(ti.f32, weight)).to_numpy()
    return av, atw


def nonlinear_step():
    """Two lumped volumes with one-way transport and a smooth cubic sink."""
    init()
    state = ti.field(ti.f64, shape=2, needs_dual=True, needs_grad=True)
    rate = ti.field(ti.f64, shape=(), needs_dual=True, needs_grad=True)
    r = ti.field(ti.f64, shape=2, needs_dual=True, needs_grad=True)
    seed = ti.field(ti.f64, shape=2)
    dot = ti.field(ti.f64, shape=(), needs_grad=True)
    c = np.array([0.25, -1.5])

    @ti.func
    def sink(u):
        return rate[None] * u**3

    @ti.kernel
    def residual():
        flux = 0.7 * state[0]
        r[0] = state[0] + flux + sink(state[0]) - 1.0
        r[1] = state[1] - flux + sink(state[1]) - 0.4

    @ti.kernel
    def pair():
        for i in r:
            dot[None] += seed[i] * r[i]

    def jvp(src, direction):
        with ti.ad.FwdMode(loss=r, param=src, seed=direction):
            residual()
        return r.dual.to_numpy()

    def jacobian():
        return np.column_stack([jvp(state, direction) for direction in np.eye(2)])

    def vjp(v):
        seed.from_numpy(v)
        with ti.ad.Tape(dot):
            residual()
            pair()
        return state.grad.to_numpy(), rate.grad[None]

    def solve(k):
        rate[None] = k
        state.fill(0)
        for _ in range(12):
            residual()
            value = r.to_numpy()
            if np.linalg.norm(value) < 1e-13:
                return state.to_numpy()
            u = state.to_numpy()
            state.from_numpy(u - np.linalg.solve(jacobian(), value))
        raise RuntimeError("Newton iteration failed")

    k = 0.75
    u = solve(k)
    J = jacobian()
    analytic = np.diag(1 + 3 * k * u**2) + np.array([[0.7, 0.0], [-0.7, 0.0]])
    np.testing.assert_allclose(J, analytic, rtol=0, atol=1e-13)
    residual()
    residual_norm = float(np.linalg.norm(r.to_numpy()))
    lam = np.linalg.solve(J.T, c)
    jt_lam, param_vjp = vjp(lam)
    np.testing.assert_allclose(jt_lam, c, rtol=0, atol=1e-13)
    r_k = jvp(rate, [1.0])
    np.testing.assert_allclose(r_k, u**3, rtol=0, atol=1e-13)
    loss_jvp = float(c @ np.linalg.solve(J, -r_k))
    dk = -param_vjp
    wrong_dk = -float(np.linalg.solve(J, c) @ r_k)
    # The compiled ndarray operator is deliberately f32. Compare its hand-written
    # actions with the independent field AD at the same linearization point.
    direction = np.array([0.3, -0.2, 0.5])
    av, atw = rectangular_action(u, k, direction, lam)
    ref_av = jvp(state, direction[:2]) + direction[2] * r_k
    np.testing.assert_allclose(av, ref_av, rtol=0, atol=2e-7)
    np.testing.assert_allclose(atw, [*jt_lam, param_vjp], rtol=0, atol=2e-7)
    dot_gap = float(abs(lam @ av - direction @ atw))
    assert dot_gap < 2e-7
    h = 1e-5
    fd = float(c @ (solve(k + h) - solve(k - h)) / (2 * h))
    np.testing.assert_allclose([dk, loss_jvp], fd, rtol=0, atol=1e-10)
    assert residual_norm < 1e-13 and abs(wrong_dk - fd) > 1e-2

    # A public seed boundary. The residual is never submitted with this parameter.
    try:
        with ti.ad.FwdMode(loss=r, param=ti.ndarray(ti.f64, 2, needs_grad=True), seed=[1., 0.]):
            residual()
    except ti.TaichiRuntimeError as error:
        assert "param must be" in str(error)
        ndarray_error = str(error).strip()
    else:
        raise AssertionError("0.7.1 unexpectedly accepted an ndarray tangent parameter")

    return {
        "state": u.tolist(),
        "jacobian": J.tolist(),
        "r_k": r_k.tolist(),
        "lambda": lam.tolist(),
        "residual_norm": residual_norm,
        "transpose_residual": float(np.linalg.norm(jt_lam - c)),
        "implicit_vjp": dk,
        "implicit_jvp": loss_jvp,
        "finite_difference": fd,
        "using_untransposed_solve": wrong_dk,
        "ndarray_seed_error": ndarray_error,
        "rectangular_f32": {
            "direction": direction.tolist(),
            "apply": av.tolist(),
            "transpose": atw.tolist(),
            "dot_gap": dot_gap,
        },
    }


if __name__ == "__main__":
    data = {
        "writes": writes(),
        "local_function": {
            "inline_warm": material_call(False, True),
            "promotion_cold": material_call(True, False),
            "promotion_warm": material_call(True, True),
        },
        "nonlinear": nonlinear_step(),
    }
    print(json.dumps(data, indent=2))
