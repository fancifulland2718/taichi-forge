"""Optional CPU comparison with released Warp, Dr.Jit and JAX. See the report."""
import json
from importlib.metadata import version

import drjit as dr
import jax
import jax.numpy as jnp
import numpy as np
import warp as wp
from drjit.llvm.ad import Float, UInt


VALUES = [0.5, 1.25, -2.0]
FIRST, SECOND = [0, 0, 2], [1, 1, 0]
WEIGHTS = [2.0, -1.0, 3.0]


@wp.kernel
def gather(x: wp.array[float], index: wp.array[int], y: wp.array[float]):
    i = wp.tid()
    y[i] = x[index[i]]


@wp.kernel
def scatter_seed(dy: wp.array[float], index: wp.array[int], dx: wp.array[float]):
    i = wp.tid()
    wp.atomic_add(dx, index[i], dy[i])


def warp_observations():
    x = wp.array(VALUES, dtype=float, requires_grad=True)
    y = wp.zeros_like(x)
    index = wp.array(FIRST, dtype=int)
    seed = wp.array(WEIGHTS, dtype=float)
    results = {}
    for label, automatic, callback, mutate, save, expected in (
        ("ordinary", True, False, False, False, [1, 0, 3]),
        ("both", True, True, False, False, [2, 0, 6]),
        ("outer_only", False, True, False, False, [1, 0, 3]),
        ("overwritten", True, False, True, False, [3, 1, 0]),
        ("saved", True, False, True, True, [1, 0, 3]),
    ):
        x.grad.zero_()
        index.assign(FIRST)
        used = wp.clone(index) if save else index
        with wp.Tape() as tape:
            wp.launch(gather, 3, inputs=[x, used], outputs=[y], record_tape=automatic)
            if callback:
                tape.record_func(lambda: wp.launch(scatter_seed, 3, inputs=[y.grad, used, x.grad]), [x, y])
        if mutate:
            index.assign(SECOND)
        assert float(y.numpy() @ WEIGHTS) == -5.5
        tape.backward(grads={y: seed})
        dx = x.grad.numpy()
        np.testing.assert_array_equal(dx, expected)
        results[label] = dict(dx=dx.tolist(), records=len(tape.launches))

    # Capture then differentiate, vs capture an already specified forward/backward sequence.
    index.assign(FIRST)
    x.grad.zero_()
    y.zero_()
    with wp.ScopedCapture(device="cpu") as primal:
        wp.launch(gather, 3, inputs=[x, index], outputs=[y])
    with wp.Tape() as outside:
        wp.capture_launch(primal.graph)
    outside.backward(grads={y: seed})
    np.testing.assert_array_equal(y.numpy(), np.asarray(VALUES)[FIRST])
    np.testing.assert_array_equal(x.grad.numpy(), [0, 0, 0])
    results["replay_inside_tape"] = dict(dx=x.grad.numpy().tolist(), records=len(outside.launches))
    with wp.ScopedCapture(device="cpu") as pair:
        with wp.Tape() as inside:
            wp.launch(gather, 3, inputs=[x, index], outputs=[y])
        inside.backward()
    y.grad.assign(seed)
    wp.capture_launch(pair.graph)
    np.testing.assert_array_equal(x.grad.numpy(), [1, 0, 3])
    results["replay_with_adjoint"] = x.grad.numpy().tolist()
    return results


def warp_pressure():
    from warp.examples.optim import example_fluid_checkpoint as automatic
    from warp.examples.optim import example_fluid_checkpoint_custom_backward as custom

    n = int(automatic.N_GRID)
    rng = np.random.default_rng(7)
    div_data, initial, seed_data = (rng.standard_normal((n, n), dtype=np.float32) for _ in range(3))
    seed = wp.array(seed_data)
    iterations = 3

    def run(use_callback):
        div = wp.array(div_data, requires_grad=True)
        p0 = wp.array(initial, requires_grad=True)
        if use_callback:
            solver = custom.JacobiSolver(iterations)
            y = wp.empty_like(p0)
            with wp.Tape() as tape:
                solver.solve(div, p0, y, tape)
        else:
            y = p0
            with wp.Tape() as tape:
                for _ in range(iterations):
                    previous, y = y, wp.empty_like(p0)
                    wp.launch(automatic.jacobi_iter, (n, n), inputs=[div, previous], outputs=[y])
        tape.backward(grads={y: seed})
        return len(tape.launches), (y.numpy(), p0.grad.numpy(), div.grad.numpy())

    launches, reference = run(False)
    callbacks, actual = run(True)
    assert (launches, callbacks) == (3, 1)
    errors = {}
    for name, observed, expected in zip(("pressure", "initial_pressure_vjp", "divergence_vjp"), actual, reference):
        peak = float(np.abs(expected).max())
        assert peak > 0
        error = float(np.abs(observed - expected).max()) / peak
        assert error < 1e-5
        errors[name] = error
    return dict(grid=n, iterations=iterations, kernel_records=launches, callback_records=callbacks,
                relative_linf_errors=errors)


class Sample(dr.CustomOp):
    def eval(self, x, index):
        self.index = index
        self.size = dr.width(x)
        return dr.gather(Float, x, index)

    def forward(self):
        self.set_grad_out(dr.gather(Float, self.grad_in("x"), self.index))

    def backward(self):
        dx = dr.zeros(Float, self.size)
        dr.scatter_reduce(dr.ReduceOp.Add, dx, self.grad_out(), self.index)
        self.set_grad_in("x", dx)


def drjit_observations():
    def trace():
        x = Float(VALUES)
        dr.enable_grad(x)
        y0 = dr.custom(Sample, x, UInt(FIRST))
        y1 = dr.custom(Sample, x, UInt(SECOND))
        return x, dr.dot(Float(WEIGHTS), y0 + y1)

    x, loss = trace()
    dr.backward(loss)
    dx = dr.grad(x).numpy()
    np.testing.assert_array_equal(dx, [4, 1, 3])
    x, loss = trace()
    dr.set_grad(x, Float([0.5, -2.0, 1.0]))
    tangent = float(dr.forward_to(loss)[0])
    assert tangent == 3.0
    return dict(two_calls_dx=dx.tolist(), two_calls_direction=tangent)


def jax_observations():
    x, idx = jnp.array(VALUES), jnp.array(FIRST)
    y, back = jax.vjp(lambda velocity: velocity[idx], x)
    idx = idx.at[:].set(jnp.array(SECOND))
    assert float(y @ jnp.array(WEIGHTS)) == -5.5
    dx, = back(jnp.array(WEIGHTS))
    np.testing.assert_array_equal(dx, [1, 0, 3])
    np.testing.assert_array_equal(x[idx], np.asarray(VALUES)[SECOND])

    edge, b, c = jnp.array([1., -1.]), jnp.array([1., -0.25]), jnp.array([0.25, -1.5])
    mass = jnp.diag(jnp.array([2., 1.]))

    def exact(mv, rhs):
        return jnp.linalg.solve(jax.vmap(mv)(jnp.eye(2)).T, rhs)

    def one_cg(mv, rhs):
        return rhs * (rhs @ rhs) / (rhs @ mv(rhs))

    def loss(k, solve, declared):
        a = mass + k * jnp.outer(edge, edge)
        mv = lambda v: a @ v
        if declared:
            u = jax.lax.custom_linear_solve(mv, b, solve=solve, transpose_solve=exact)
        else:
            u = solve(mv, b)
        return c @ u

    results = {"gather_dx_after_rebinding": dx.tolist()}
    for name, solve, declared in (("exact_rule", exact, True), ("one_step", one_cg, False),
                                  ("one_step_declared_exact", one_cg, True)):
        f = lambda k: loss(k, solve, declared)
        k, h = 0.75, 1e-5
        value, grad = jax.value_and_grad(f)(k)
        fd = float((f(k + h) - f(k - h)) / (2 * h))
        if name == "one_step_declared_exact":
            assert abs(grad - fd) > 0.1
            assert float(value) == results["one_step"]["loss"]
        else:
            np.testing.assert_allclose(grad, fd, rtol=0, atol=1e-9)
        results[name] = dict(loss=float(value), dk=float(grad), fd=fd)
    return results


if __name__ == "__main__":
    jax.config.update("jax_platforms", "cpu")
    jax.config.update("jax_enable_x64", True)
    assert jax.default_backend() == "cpu"
    with wp.ScopedDevice("cpu"):
        warp_results = warp_observations()
        pressure = warp_pressure()
    print(json.dumps(dict(versions={p: version(p) for p in ("warp-lang", "drjit", "jax", "jaxlib")},
                          warp=warp_results, warp_pressure=pressure, drjit=drjit_observations(),
                          jax=jax_observations()), indent=2))
