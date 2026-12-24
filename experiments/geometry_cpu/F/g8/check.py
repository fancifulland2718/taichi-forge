import argparse
import traceback
import numpy as np
from runtools import DEV, HELD, start, records, append, verify_seed, revision, rss
from .inputs import generate
from .reference import Sorting
from .native import Native, load
from .forge import Voxelizer

SIZES = (4096, 65536, 524288)
FAMILIES = ('regular', 'hard')
LIMIT = dict(center_step_atol=2.e-14, center_ulp=4.)


def version():
    return revision('g8-map', 'runtools.py', 'g8/forge.py', 'g8/reference.py',
                    'g8/native.py', 'g8/native.cpp', 'g8/check.py', 'g8/inputs.py')


def compare(obj, d, coords, ref, h):
    stats = {'coordinates_mismatch': int((obj.coords != coords).sum())}
    ok = stats['coordinates_mismatch'] == 0
    for field in ('keys', 'counts', 'inverse', 'members', 'offsets'):
        a, b = getattr(d,field), getattr(ref,field)
        mismatch = int(np.sum(a!=b)) if a.shape == b.shape else -1
        ok &= mismatch == 0
        stats[field+'_mismatch'] = mismatch
    if d.centroids.shape != ref.centroids.shape:
        return False, stats
    err = np.abs(d.centroids-ref.centroids)
    bound = np.maximum(h*LIMIT['center_step_atol'], np.abs(np.spacing(ref.centroids))*LIMIT['center_ulp'])
    stats.update(center_max_abs=float(err.max()), center_max_in_steps=float((err/h).max()),
                 center_err_over_limit=float((err/bound).max()), groups=len(d.keys))
    ok &= bool(np.all(err<=bound))
    if isinstance(obj, Voxelizer):
        stats.update(route=('chain','open','dense')[obj.route], slots=obj.slots,
                     shape=obj.shape)
    return bool(ok), stats


def validate(m):
    oracle = Sorting(m)
    ref = oracle.solve()
    data = dict(points=len(m.points), width=m.step, origin=m.origin, limits=LIMIT,
                groups=len(ref.keys), peak_occupancy=int(ref.counts.max()),
                negative_keys=int((ref.keys<0).any(axis=1).sum()),
                max_abs_cell=int(np.abs(ref.keys).max()), **oracle.stats)
    ok = True
    for mode in ('native','chain','adaptive'):
        obj = Native(m) if mode=='native' else Voxelizer(m,mode)
        d = obj.solve()
        good, data[mode] = compare(obj,d,oracle.coords,ref,m.step)
        ok &= good
    # Verify both directions without relying on reference ordering.
    starts = d.offsets[:-1]
    first_ids = d.members[starts]
    gid = np.repeat(np.arange(len(d.counts),dtype=np.int32),d.counts)
    data['invariants'] = dict(
        key_inverse=bool(np.array_equal(d.keys[d.inverse], oracle.coords)),
        offsets=bool(d.offsets[0]==0 and d.offsets[-1]==len(m.points) and
                     np.array_equal(np.diff(d.offsets), d.counts)),
        permutation=bool(np.all(np.bincount(d.members, minlength=len(m.points))==1)),
        memberships=bool(np.array_equal(d.inverse[d.members],gid)),
        order=bool(np.all(np.diff(first_ids)>0) and
                   np.all((gid[1:]!=gid[:-1]) | (d.members[1:]>d.members[:-1]))))
    # Measure what an uncentered sequential sum would lose under large shifts.
    naive = np.column_stack([np.bincount(d.inverse, weights=x) for x in m.points.T]) / d.counts[:,None]
    err = np.abs(naive-ref.centroids)
    data['uncentered_mean_max_abs'] = float(err.max())
    data['uncentered_mean_max_in_steps'] = float((err/m.step).max())
    data['peak_process_kib'] = rss()
    return bool(ok and all(data['invariants'].values())), data


def batch(sizes, families, seeds, dry_run=False):
    rev = version()
    history = records('cases.jsonl')
    seen = {(r['case_id'],r['revision']) for r in history}
    hashes = {r['input_hash']:r['case_id'] for r in history}
    load()
    start()
    for n in sizes:
        for family in families:
            for seed in seeds:
                verify_seed(seed)
                m = generate(n, family, seed)
                if (m.name,rev) in seen and not dry_run:
                    continue
                digest = m.digest()
                if hashes.get(digest,m.name) != m.name:
                    raise ValueError('repeated input ' + m.name)
                try:
                    ok, data = validate(m)
                except Exception as e:
                    traceback.print_exc()
                    ok,data = False,dict(error=repr(e),traceback=traceback.format_exc())
                status = 'pass' if ok else 'fail'
                if not dry_run:
                    append('cases.jsonl',dict(case_id=m.name,revision=rev,backend='ti.cpu',
                           input_hash=digest,status=status,family=family,seed=seed,size=n,
                           evidence=data))
                print(m.name,status,'groups',data.get('groups'),'boundary misses before correction',
                      data.get('rounded_floor_disagreements'),'centroid/step',
                      data.get('adaptive',{}).get('center_max_in_steps'))
                if not ok:
                    print(data)
                seen.add((m.name,rev))
                hashes[digest]=m.name


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--sizes', type=int, nargs='+', choices=SIZES, default=SIZES)
    p.add_argument('--families', nargs='+', choices=FAMILIES, default=FAMILIES)
    p.add_argument('--seeds', type=int, nargs='+', choices=DEV+HELD, default=DEV)
    p.add_argument('--dry-run',action='store_true')
    args = p.parse_args()
    batch(args.sizes, args.families, args.seeds, args.dry_run)
