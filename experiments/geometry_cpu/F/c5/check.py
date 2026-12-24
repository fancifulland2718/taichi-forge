"""C5 full candidate/selection verification against two independent algorithms."""
import argparse
import traceback
import numpy as np
from runtools import DEV, HELD, start, records, append, verify_seed, revision, rss
from .inputs import generate
from .reference import NumpySampler, dispersion, separation
from .native import NativeSampler, load
from .forge import Sampler

SIZES = (1024, 16384, 131072)
FAMILIES = ('regular', 'hard')
LIMIT = dict(position_atol=1.e-11, bary_atol=2.e-14, bary_z=5.7, chi_p=1.e-6,
             layer_z=5.7, low_ratio=.85, min_retained=.12, spacing_eps=1.e-12)


def version():
    return revision('c5-grid', 'runtools.py', 'c5/forge.py', 'c5/inputs.py', 'c5/native.cpp',
                    'c5/native.py', 'c5/reference.py', 'c5/check.py')


def compare(draw, ref):
    result = dict(face_mismatch=int((draw.face != ref.face).sum()),
                  keep_mismatch=int((draw.mask != ref.mask).sum()),
                  point_max_abs=float(np.max(np.abs(draw.points-ref.points))),
                  bary_max_abs=float(np.max(np.abs(draw.barycentric-ref.barycentric))),
                  bary_row_error=float(np.max(np.abs(draw.barycentric.sum(axis=1)-1.))),
                  min_bary=float(np.min(draw.barycentric)), kept=int(draw.mask.sum()))
    ok = (result['face_mismatch'] == result['keep_mismatch'] == 0 and
          result['point_max_abs'] <= LIMIT['position_atol'] and
          result['bary_max_abs'] <= LIMIT['bary_atol'] and
          result['bary_row_error'] <= LIMIT['bary_atol'] and result['min_bary'] >= 0.)
    return bool(ok), result


def validate(m):
    oracle = NumpySampler(m)
    ref = oracle.solve()
    native = NativeSampler(m)
    passed, native_check = compare(native.solve(), ref)
    n = len(m.uniforms)
    data = dict(limits=LIMIT, candidates=n, vertices=len(m.vertices), faces=len(m.faces),
                radius=m.radius, area=float(oracle.area.sum()), zero_area_faces=int((oracle.area == 0.).sum()),
                native=native_check)
    for mode in ('hash', 'adaptive'):
        sampler = Sampler(m, mode)
        draw = sampler.solve()
        ok, info = compare(draw, ref)
        info.update(route=sampler.route, grid_shape=sampler.shape, slots=sampler.slots)
        data[mode] = info
        passed &= ok
    # Both candidates and the independent native reference must exactly
    # reproduce the selected set before the distribution check applies.
    geom = separation(draw, m.radius)
    stats = dispersion(m, draw, oracle.area)
    q = stats['expected_second_layer']
    z = (abs(stats['observed_second_layer']-q)/np.sqrt(q*(1.-q)/n)) if 0. < q < 1. else 0.
    stats['layer_z'] = float(z)
    passed &= (geom['min_over_radius'] >= 1.-LIMIT['spacing_eps'] and
               geom['rejected_without_earlier_blocker'] == 0 and
               geom['retained'] >= LIMIT['min_retained'] and
               stats['zero_area_selected'] == 0 and stats['chi2_p'] >= LIMIT['chi_p'] and
               stats['bary_mean_max_z'] <= LIMIT['bary_z'] and
               stats['bary_square_max_z'] <= LIMIT['bary_z'] and
               stats['layer_z'] <= LIMIT['layer_z'] and
               stats['low_power_ratio'] <= LIMIT['low_ratio'])
    data.update(spacing=geom, distribution=stats, peak_process_kib=rss())
    return bool(passed), data


def batch(sizes, families, seeds, dry_run=False):
    rev = version()
    history = records('cases.jsonl')
    seen = {(r['case_id'], r['revision']) for r in history}
    hashes = {r['input_hash']: r['case_id'] for r in history}
    load()
    start()
    for n in sizes:
        for family in families:
            for seed in seeds:
                verify_seed(seed)
                m = generate(n, family, seed)
                if (m.name, rev) in seen and not dry_run:
                    continue
                digest = m.digest()
                if hashes.get(digest, m.name) != m.name:
                    raise ValueError('repeated input ' + m.name)
                try:
                    ok, data = validate(m)
                except Exception as e:
                    traceback.print_exc()
                    ok, data = False, dict(error=repr(e), traceback=traceback.format_exc())
                status = 'pass' if ok else 'fail'
                if not dry_run:
                    append('cases.jsonl', dict(case_id=m.name, revision=rev, backend='ti.cpu',
                           input_hash=digest, status=status, family=family, seed=seed, size=n,
                           evidence=data))
                print(m.name, status, 'min/r', data.get('spacing',{}).get('min_over_radius'),
                      'low/random', data.get('distribution',{}).get('low_power_ratio'))
                if not ok:
                    print(data)
                seen.add((m.name, rev))
                hashes[digest] = m.name


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--sizes', type=int, nargs='+', choices=SIZES, default=SIZES)
    p.add_argument('--families', nargs='+', choices=FAMILIES, default=FAMILIES)
    p.add_argument('--seeds', type=int, nargs='+', choices=DEV + HELD, default=DEV)
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    batch(args.sizes, args.families, args.seeds, args.dry_run)
