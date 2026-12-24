"""Preplanned validity checks for f64 Forge heat-method candidates."""
import argparse
import traceback
import numpy as np
import potpourri3d as pp
from runtools import (DEV, HELD, start, append, records, revision, rss, verify_seed)
from .inputs import generate
from .reference import Direct, metrics, component
from .forge import Heat

LIMIT = dict(max_over_radius=.12, rms_over_radius=.045, heat_l2=2.e-10,
             poisson_rel=2.e-9, direct_linf_over_radius=1.e-8,
             heat_max_relative=1.e-7, time_relative=1.e-10)
SIZES = (256, 4096, 16384)
FAMILIES = ('regular', 'hard')


def version():
    return revision('c2-pcg', 'runtools.py', 'c2/forge.py', 'c2/inputs.py',
                    'c2/reference.py', 'c2/check.py')


class Potpourri:
    """Use the same reachable vertices as Direct, returning +inf outside."""
    def __init__(self, m, robust=True):
        v, f, self.source, self.keep = component(m.vertices, m.faces, m.source)
        self.solver = pp.MeshHeatMethodDistanceSolver(v, f, t_coef=1., use_robust=robust)

    def solve(self, local_source=None):
        out = np.full(len(self.keep), np.inf)
        s = self.source if local_source is None else local_source
        out[self.keep] = self.solver.compute_distance(s)
        return out


def geometry_ok(stats):
    return (stats['reachable_ok'] and stats['min_value'] >= -1.e-10 and
            stats['max_over_radius'] <= LIMIT['max_over_radius'] and
            stats['rms_over_radius'] <= LIMIT['rms_over_radius'])


def compare(m, oracle, ref, uref, solver, out, u):
    k = oracle.keep
    data = metrics(out, m.exact)
    data.update(oracle.residuals(out, u))
    data.update(direct_linf_over_radius=float(np.max(np.abs(out[k] - ref[k])) /
                                              m.exact[k].max()),
                heat_max_relative=float(np.max(np.abs((u - uref) / uref))),
                time_relative=float(abs(oracle.t - solver.t) / oracle.t),
                component_match=bool(np.array_equal(k, solver.keep)),
                steps=solver.stats)
    data['ok'] = (geometry_ok(data) and data['component_match'] and data['source'] == 0.
                  and data['steps']['zero_faces'] == 0 and data['min_heat'] > 0.
                  and all(data[key] <= val for key, val in LIMIT.items()))
    return data


def validate(m):
    oracle = Direct(m)
    ref, uref = oracle.solve()
    ref_stats = metrics(ref, m.exact)
    ref_stats.update(oracle.residuals(ref, uref))
    results = {'limits': LIMIT, 'scipy_direct': ref_stats, 'vertices': len(m.vertices),
               'faces': len(m.faces), 'source': m.source, 'diffusion_time': oracle.t}
    passing = geometry_ok(ref_stats)
    for robust in (False, True):
        pp_out = Potpourri(m, robust).solve()
        pstats = metrics(pp_out, m.exact)
        k = oracle.keep
        pstats['linf_vs_direct_over_radius'] = float(
            np.max(np.abs(pp_out[k] - ref[k])) / m.exact[k].max())
        pstats['geometry_ok'] = geometry_ok(pstats)
        pstats['source'] = float(pp_out[m.source])
        results['potpourri_robust' if robust else 'potpourri_plain'] = pstats
    for mode in ('element', 'csr'):
        obj = Heat(m.vertices, m.faces, m.source, mode)
        out, u = obj.solve()
        results[mode] = compare(m, oracle, ref, uref, obj, out, u)
        passing &= results[mode]['ok']
    results['peak_process_kib'] = rss()
    return bool(passing), results


def batch(sizes, families, seeds, *, path='cases.jsonl', dry_run=False):
    ver = version()
    history = records(path)
    seen = {(r['revision'], r['case_id']) for r in history}
    hashed = {r['input_hash']: r['case_id'] for r in history if r.get('input_hash')}
    start()
    for n in sizes:
        for family in families:
            for seed in seeds:
                verify_seed(seed)
                m = generate(n, family, seed)
                if not dry_run and (ver, m.name) in seen:
                    print('already recorded', m.name)
                    continue
                digest = m.digest()
                if hashed.get(digest, m.name) != m.name:
                    raise RuntimeError('content collision ' + m.name)
                hashed[digest] = m.name
                try:
                    ok, result = validate(m)
                except Exception as exc:
                    traceback.print_exc()
                    ok, result = False, {'error': repr(exc), 'traceback': traceback.format_exc()}
                entry = dict(case_id=m.name, backend='ti.cpu', revision=ver, status='pass' if ok else 'fail',
                             input_hash=digest, family=family, seed=seed, size=n, evidence=result)
                if not dry_run:
                    append(path, entry)
                print(m.name, entry['status'], 'max/radius', result.get('csr', {}).get('max_over_radius'),
                      'relative heat error', result.get('csr', {}).get('heat_max_relative'),
                      'Poisson residual', result.get('csr', {}).get('poisson_rel'), flush=True)
                if not ok:
                    print(result)
                seen.add((ver, m.name))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--sizes', type=int, nargs='+', choices=SIZES, default=SIZES)
    p.add_argument('--families', nargs='+', choices=FAMILIES, default=FAMILIES)
    p.add_argument('--seeds', type=int, nargs='+', choices=DEV + HELD, default=DEV)
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    batch(args.sizes, args.families, args.seeds, dry_run=args.dry_run)
