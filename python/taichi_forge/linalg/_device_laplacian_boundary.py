"""Device-side checks for mixed Dirichlet, exchange and floating graph components."""

import taichi_forge as ti


BOUNDARY_PORTS = ("fixed", "prescribed", "conductance", "external", "exchange", "reaction")


def boundary_actions(options, arithmetic, rhs, tmp, peak, total):
    dtype = options.dtype
    nonfinite, invalid, product, add, _, _, accumulate, _, _ = arithmetic

    @ti.func
    def validate(
        base, end, fixed: ti.template(), prescribed: ti.template(), conductance: ti.template(), external: ti.template(),
    ):
        code = 0
        for i in range(base, end):
            if (fixed[i] != 0 and fixed[i] != 1) or conductance[i] < 0 or (
                nonfinite(prescribed[i]) or nonfinite(conductance[i]) or nonfinite(external[i])
            ):
                code = 2
            elif (invalid(prescribed[i]) or invalid(conductance[i]) or invalid(external[i])) and code == 0:
                code = 3
        return code

    @ti.func
    def boundary_row(fixed, prescribed, conductance, external, x, laplacian, target):
        # Evaluate the original equation, even at a prescribed vertex.
        # Closed ports must not form an irrelevant, possibly overflowing difference.
        bad = False
        outward = dtype(0.0)
        if conductance > 0:
            drop, lost = add(x, -external)
            outward, failed = product(conductance, drop)
            bad = lost or failed
        lhs, left = add(laplacian, outward)
        defect, right = add(target, -lhs)
        injection = dtype(0.0)
        if fixed != 0:
            bad = bad or x != prescribed
            injection = -defect
            defect = dtype(0.0)
        return defect, outward, injection, bad or left or right

    @ti.func
    def conserve(
        base, end, labels: ti.template(), w: ti.template(), exchange: ti.template(), reaction: ti.template(),
    ):
        # Postcondition after checking every free row, including each numerical pin.
        # Reuse reductions that CG no longer needs. Never combine different groups.
        bad = False
        for i in range(base, end):
            w[tmp+i] = dtype(0.0)
            w[total+i] = dtype(0.0)
            w[peak+i] = dtype(0.0)
        for i in range(base, end):
            g = labels[i]
            supply, lost = add(w[rhs+i], reaction[i])
            w[total+g], left = add(w[total+g], supply)
            w[tmp+g], right = add(w[tmp+g], exchange[i])
            scale = ti.max(ti.abs(w[rhs+i]), ti.abs(reaction[i]), ti.abs(exchange[i]))
            w[peak+g] = ti.max(w[peak+g], scale)
            bad = bad or lost or left or right
        for g in range(base, end):
            if labels[g] == g:
                scale = ti.max(w[peak+g], ti.abs(w[tmp+g]))
                bound, lost = accumulate(dtype(options.atol), dtype(options.rtol), scale)
                diff, failed = add(w[total+g], -w[tmp+g])
                bad = bad or lost or failed or ti.abs(diff) > bound
        return bad

    return validate, boundary_row, conserve
