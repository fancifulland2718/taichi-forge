"""Differentiate a two-mass implicit step with respect to its spring and load."""

import json

import numpy as np
import taichi_forge as ti


EDGE = np.array([1.0, -1.0])
MASS = np.diag([2.0, 1.0])
LOAD = np.array([1.0, -0.25])
SEED = np.array([0.25, -1.5])


def matrix(k):
    return MASS + k * np.outer(EDGE, EDGE)


def array(data, *, integer=False, needs_grad=False):
    host = np.asarray(data, dtype=np.int32 if integer else np.float64)
    result = ti.ndarray(ti.i32 if integer else ti.f64, host.shape, needs_grad=needs_grad)
    result.from_numpy(host)
    return result


def probe():
    ti.init(arch=ti.cpu, enable_fallback=False, default_fp=ti.f64,
            offline_cache=False, cpu_max_num_threads=1)
    pattern = ti.linalg.SparsePattern.csr(2, 2, array([0, 2, 4], integer=True),
                                          array([0, 1, 0, 1], integer=True))
    stiffness = ti.field(ti.f64, shape=(), needs_grad=True)
    k = 0.75
    stiffness[None] = k
    rhs = array(LOAD, needs_grad=True)
    u = array([0, 0], needs_grad=True)
    loss = ti.field(ti.f64, shape=(), needs_grad=True)

    def make_operator(coeff):
        return ti.linalg.aslinearoperator(pattern.matrix(array(matrix(coeff).ravel())),
                                          traits=ti.linalg.OperatorTraits.spd())

    def plan(op, budget=4):
        return ti.linalg.experimental.SolvePlan(op, method="cg", max_iterations=budget,
                                               atol=1e-13, rtol=1e-13)

    def solved(solver, b):
        result = solver.solve(b)
        if not result.converged:
            raise RuntimeError(result.termination_reason)
        return result.solution.to_numpy()

    @ti.kernel
    def observe(x: ti.types.ndarray(ti.f64, ndim=1)):
        loss[None] += 0.25 * x[0] - 1.5 * x[1]

    live = make_operator(k)
    live_plan = plan(live)
    # Does Tape record the native edge from the load to the solution?
    with ti.ad.Tape(loss):
        direct = live_plan.solve(rhs, out=u)
        observe(u)
    assert direct.converged
    np.testing.assert_allclose(u.to_numpy(), np.linalg.solve(matrix(k), LOAD), atol=1e-12)
    np.testing.assert_array_equal(u.grad.to_numpy(), SEED)
    unregistered_db = rhs.grad.to_numpy()
    np.testing.assert_allclose(unregistered_db, [0, 0])
    rhs.grad.fill(0)
    u.grad.fill(0)

    @ti.ad.grad_replaced
    def step(saved):
        coeff = stiffness[None]
        live.update_numeric(array(matrix(coeff).ravel()))
        result = live_plan.solve(rhs, out=u)
        if not result.converged:
            raise RuntimeError(result.termination_reason)
        # The caller supplies one distinct slot per invocation, held by the Tape.
        saved.update(k=coeff, extension=float(EDGE @ u.to_numpy()),
                     iterations=result.iterations, terminal=result.termination_reason)

    @ti.ad.grad_for(step)
    def step_vjp(saved):
        # Rebuild the exact forward coefficients for this tiny synchronous case.
        adjoint = solved(plan(make_operator(saved["k"])), u.grad)
        rhs.grad.from_numpy(rhs.grad.to_numpy() + adjoint)
        stiffness.grad[None] -= float(EDGE @ adjoint) * saved["extension"]

    saved = {}
    newer_values = array(matrix(4.0).ravel())
    with ti.ad.Tape(loss):
        step(saved)
        observe(u)
        live.update_numeric(newer_values)
    x = u.to_numpy()
    db = rhs.grad.to_numpy()
    dk = stiffness.grad[None]
    np.testing.assert_allclose(x, np.linalg.solve(matrix(k), LOAD), atol=1e-12)
    np.testing.assert_allclose(db, np.linalg.solve(matrix(k).T, SEED), atol=1e-12)
    true_residual = float(np.linalg.norm(LOAD - matrix(k) @ x))
    adj_residual = float(np.linalg.norm(SEED - matrix(k).T @ db))
    assert max(true_residual, adj_residual) < 1e-12

    latest_adjoint = solved(live_plan, array(SEED))
    wrong_dk = -float(EDGE @ latest_adjoint) * saved["extension"]

    def forward_loss(coeff, budget, load=LOAD):
        result = plan(make_operator(coeff), budget).solve(array(load))
        return float(SEED @ result.solution.to_numpy()), result

    h = 1e-5
    dk_fd = (forward_loss(k + h, 4)[0] - forward_loss(k - h, 4)[0]) / (2 * h)
    np.testing.assert_allclose(dk, dk_fd, rtol=1e-8)
    assert abs(wrong_dk - dk) > 0.1

    # An explicit pushforward of the equation, independent of the custom VJP.
    k_dot = -0.6
    b_dot = np.array([0.3, 0.8])
    tangent_rhs = b_dot - k_dot * EDGE * (EDGE @ x)
    du = solved(plan(make_operator(k)), array(tangent_rhs))
    pushforward = float(SEED @ du)
    pullback = float(db @ b_dot + dk * k_dot)
    directional_fd = (forward_loss(k + h * k_dot, 4, LOAD + h * b_dot)[0]
                      - forward_loss(k - h * k_dot, 4, LOAD - h * b_dot)[0]) / (2 * h)
    np.testing.assert_allclose([pushforward, pullback], directional_fd, rtol=0, atol=1e-10)

    # For x0=0, a single CG iterate is alpha*b with alpha=(b.b)/(b.A.b).
    truncated_fd = (forward_loss(k + h, 1)[0] - forward_loss(k - h, 1)[0]) / (2 * h)
    truncated_exact = -float((SEED @ LOAD) * (LOAD @ LOAD) * (EDGE @ LOAD)**2
                             / (LOAD @ matrix(k) @ LOAD)**2)
    np.testing.assert_allclose(truncated_exact, truncated_fd, atol=1e-10)
    _, truncated = forward_loss(k, 1)
    assert not truncated.converged and truncated.iterations == 1
    assert abs(truncated_fd - dk) > 0.1
    return dict(saved=saved, solution=x.tolist(), loss=loss[None],
                direct_tape_du=SEED.tolist(), direct_tape_db=unregistered_db.tolist(),
                vjp_db=db.tolist(), vjp_dk=dk,
                converged_fd_dk=dk_fd, live_generation_dk=wrong_dk,
                primal_residual=true_residual, adjoint_residual=adj_residual,
                jvp_du=du.tolist(), jvp_pairing=pushforward, vjp_pairing=pullback,
                direction_fd=directional_fd, one_step_dk=truncated_exact,
                one_step_fd_dk=truncated_fd, one_step_terminal=truncated.termination_reason,
                one_step_residual=float(np.linalg.norm(LOAD - matrix(k) @ truncated.solution.to_numpy())))


if __name__ == "__main__":
    print(json.dumps(probe(), indent=2))
