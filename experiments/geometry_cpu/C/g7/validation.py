"""Known-pose, paired-solver and rank-deficiency certificates."""
import numpy as np
from scipy.spatial.transform import Rotation
import taichi_forge as ti
from g1 import native
from . import kernels
from .reference import metrics,angle,prepare
from .solver import solve,solve_timed


def ground_oracle(scan):
    """Independent fit given the hidden true correspondences, including repeats."""
    usable = scan.target_to_source>=0
    x,y = scan.source[scan.target_to_source[usable]],scan.target[usable]
    X,Y = x.mean(axis=0),y.mean(axis=0)
    rigid,_ = Rotation.align_vectors(y-Y,x-X)
    R = rigid.as_matrix()
    t = Y-R@X
    error = float(np.sqrt(np.mean(np.sum((x@R.T+t-y)**2,axis=1))))
    return R,t,error


def assess(scan,pose):
    m = metrics(scan,pose)
    uncertainty = scan.sigma/np.sqrt(m["overlap"]*len(scan.source))
    thresholds = dict(rotation_rad=float(25*uncertainty),translation=float(10*uncertainty),
                      noise_free_rms=float(12*uncertainty),measured_rms=2*scan.sigma,
                      orthogonality_linf=1.e-10)
    ok = m["reason"]=="converged" and all(m[k]<=limit for k,limit in thresholds.items())
    proper = abs(m["det"]-1.)<=1.e-10
    R,t,oracle = ground_oracle(scan)
    m.update(known_pair_optimal_rms=oracle,oracle_angle_gap=angle(R.T@pose.rotation),
             oracle_translation_gap=float(np.linalg.norm(t-pose.translation)),
             limits={**thresholds,"min_recall":.98,"max_det_error":1.e-10,"max_oracle_rms_ratio":1.01},
             valid=bool(ok and proper and m["correspondence_recall"]>=.98 and m["measured_rms"]<=oracle*1.01))
    return m


def differential(pose,other):
    dR = angle(pose.rotation.T@other.rotation)
    dt = float(np.linalg.norm(pose.translation-other.translation))
    return dict(rotation_rad=dR,translation=dt,tol=1.e-8,
                valid=bool(dR<=1.e-8 and dt<=1.e-8 and pose.reason==other.reason))


def check_rank(scan):
    axis = scan.rotation[:,1]
    line = np.linspace(-1.,1.,len(scan.source))[:,None]*axis
    line_target = line@scan.rotation.T+scan.translation
    a = solve(line,line_target)
    b = solve(scan.source,line_target)
    c = solve(np.zeros_like(line),line_target)
    return dict(source_line=a.reason,target_line=b.reason,rank_zero=c.reason,
                valid=bool(a.reason==b.reason==c.reason=="degenerate"))


def probe_match(scan,pose,seed):
    p,q,origin,rms = prepare(scan.source,scan.target)
    choose = np.random.default_rng([seed,len(p),217]).choice(len(p),16,replace=False)
    p = p[choose]
    estimate = np.column_stack((pose.rotation,
                   (pose.translation+(pose.rotation@origin-origin))/rms))
    tree = native.build(q)
    dist = np.empty(len(p),np.float64)
    ids = np.empty(len(p),np.int32)
    kernels.match(p,estimate,tree.xyz,tree.orig_id,tree.bounds,tree.meta,tree.leaves,dist,ids)
    ti.sync()
    placed = p@estimate[:,:3].T+estimate[:,3]
    delta = placed[:,None,:]-q[None,:,:]
    truth = np.linalg.norm(delta,axis=2).min(axis=1)
    err = float(np.max(np.abs(dist-truth)))
    actual_err = float(np.max(np.abs(np.linalg.norm(placed-q[ids],axis=1)-truth)))
    return dict(exhaustive_queries=len(p),max_error=err,max_selected_point_error=actual_err,
                tol=1.e-13,valid=bool(max(err,actual_err)<=1.e-13))


def check(scan,seed):
    pose,timing = solve_timed(scan.source,scan.target)
    candidate = assess(scan,pose)
    scipy_pose = solve(scan.source,scan.target,engine="scipy")
    control = assess(scan,scipy_pose)
    diff = differential(pose,scipy_pose)
    rank = check_rank(scan)
    probe = probe_match(scan,pose,seed)
    v0 = None
    if len(scan.source)<=4096:
        scan_pose = solve(scan.source,scan.target,engine="scan")
        v0 = differential(pose,scan_pose)
    checks = [candidate,control,diff,rank,probe]+([v0] if v0 else [])
    return dict(valid=all(c["valid"] for c in checks),n_source=len(scan.source),
                n_target=len(scan.target),candidate=candidate,scipy=control,scipy_difference=diff,
                degeneracy=rank,probe=probe,v0_difference=v0,v0_full=v0 is not None,
                history=pose.history,iterations=timing["iterations"],
                rejected_extrapolations=timing["rejected_extrapolations"],
                estimate_rotation=pose.rotation.tolist(),estimate_translation=pose.translation.tolist(),
                true_rotation=scan.rotation.tolist(),true_translation=scan.translation.tolist())
