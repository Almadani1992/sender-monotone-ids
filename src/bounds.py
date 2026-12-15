"""Upper bound (LP over an under-approximated reachable set), in-sample oracle and dominance-rule detector
achievable oracle lower bound and an out-of-sample dominance-rule detector (both over an
over-approximated reachable set), per dataset, profile, split and seed."""
import csv, os, time
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
import common as L
import data as R

MIN_PKT = 60
CNT4 = ['SRC_FLOWS_W', 'SRC_DST_HOSTS_W', 'SRC_DST_PORTS_W', 'DST_SRC_HOSTS_W', 'DST_FLOWS_W']   # no-reply counter dropped (not causal)


def inputs(prof):
    D = L.PROFILES[prof]
    return [f for f in L.FLOW_ALL if D[f] is not None] + CNT4


def _cols(feats):
    return {f: i for i, f in enumerate(feats)}


def under_rel(a, b, feats, prof, room=None):
    """Boolean matrix |a| x |b|: the sender can provably turn attack a into benign b on all inputs.
    Only server-invisible inserted packets, delays within the flow's counter epoch and added flows from the same
    host before the attack flow are used. room: per attack, ms left in its start epoch after its end, or -1 if
    the flow already spans epochs (then its counters and duration are kept as they are)."""
    D = L.PROFILES[prof]; I = _cols(feats)
    A = a[:, None, :]; B = b[None, :, :]
    g = lambda f: (A[..., I[f]], B[..., I[f]])
    ok = np.ones((len(a), len(b)), bool)
    for f in feats:
        if D[f] == 0:
            ok &= B[..., I[f]] == A[..., I[f]]
    ap, bp = g('IN_PKTS'); dp = bp - ap
    ab, bb = g('IN_BYTES'); db = bb - ab
    ok &= dp >= 0
    ok &= (dp > 0) | (db == 0)
    if 'LONGEST_FLOW_PKT' in I:
        al, bl = g('LONGEST_FLOW_PKT'); dl = bl - al
        ok &= dl >= 0
        ok &= (dp > 0) | (dl == 0)
        ok &= (dp == 0) | (bl >= MIN_PKT)
        ok &= db <= dp * bl
        ok &= db >= MIN_PKT * dp + np.where(dl > 0, bl - MIN_PKT, 0)
    else:                                   # longest packet not an input: inserted packets of 60..1514 bytes
        ok &= (db >= MIN_PKT * dp) & (db <= 1514 * dp)
    R = np.full(len(a), -1.0) if room is None else np.asarray(room, float)
    Rm = R[:, None]
    if 'FLOW_DURATION_MILLISECONDS' in I:
        ad, bd = g('FLOW_DURATION_MILLISECONDS')
        # longer only with >= 2 packets, gaps below a 30 s idle timeout, below a 120 s active timeout, and
        # without leaving the start epoch of the counters
        grow = (bd > ad) & (dp >= 1) & (bp >= 2) & (bd <= 120_000) & (bd <= 30_000 * (bp - 1)) & (bd - ad <= Rm)
        if 'SRC_FLOWS_W' in I:
            grow &= False      # a longer flow is read out longer, which can raise its counters: keep it out
        ok &= (bd == ad) | grow
    af, bf = g('CLIENT_TCP_FLAGS'); ai, bi = af.astype(np.int64), bf.astype(np.int64)
    tcp = A[..., I['PROTOCOL']] == 6
    ok &= np.where(tcp, ((bi & ai) == ai) & ((bi == ai) | (dp >= 1)), bi == ai)
    for f in ('OUT_BYTES', 'OUT_PKTS'):
        if f in I and D[f] == 1:
            x0, x1 = g(f); ok &= x1 >= x0
    if 'SRC_FLOWS_W' in I:
        a0, a1 = g('SRC_FLOWS_W'); dfl = a1 - a0; ok &= dfl >= 0
        h0, h1 = g('SRC_DST_HOSTS_W'); v0, v1 = g('DST_FLOWS_W'); p0, p1 = g('SRC_DST_PORTS_W')
        dh, dv = h1 - h0, v1 - v0
        ok &= (h1 >= h0) & (v1 >= v0) & (p1 >= p0) & (dh + dv <= dfl) & ((p1 - p0) <= dfl)
        # flows that raise neither the destinations nor the victim's count need an old non-victim destination
        ok &= (dh + dv == dfl) | (h0 >= 2) | (dh >= 1)
        s0, s1 = g('DST_SRC_HOSTS_W'); ok &= s1 == s0
        ok &= (Rm >= 0) | ((dfl == 0) & (dh == 0) & (dv == 0) & (p1 == p0))   # flows spanning epochs: keep
    return ok


def over_rel(a, b, feats, prof, **kw):
    """Superset of everything the sender can reach: up-only inputs not smaller, fixed inputs equal."""
    D = L.PROFILES[prof]; I = _cols(feats)
    ok = np.ones((len(a), len(b)), bool)
    for f in feats:
        j = I[f]
        if D[f] == 0:
            ok &= b[None, :, j] == a[:, None, j]
        else:
            ok &= b[None, :, j] >= a[:, None, j]
    return ok


def neighbours(rel, a, b, feats, prof, chunk=2000, **kw):
    R, C = [], []
    for s in range(0, len(b), chunk):
        r, c = np.nonzero(rel(a, b[s:s + chunk], feats, prof, **kw))
        R.append(r); C.append(c + s)
    R = np.concatenate(R) if R else np.array([], int); C = np.concatenate(C) if C else np.array([], int)
    o = np.argsort(R, kind='stable'); R, C = R[o], C[o]
    cuts = np.searchsorted(R, np.arange(1, len(a)))
    return [x.astype(np.int64) for x in np.split(C, cuts)]


def upper_bound(nb, nB, alpha):
    """LP relaxation of: choose attacks to detect robustly, every benign point reachable from a chosen
    attack is alarmed, at most alpha*nB alarms. Valid upper bound (attacks needing > alpha*nB alarms
    are infeasible in the integer program and are dropped)."""
    cap = alpha * nB
    keep = [i for i, x in enumerate(nb) if len(x) <= cap]
    per_point = len(keep) / len(nb)
    if not keep:
        return 0.0, per_point
    bset = np.unique(np.concatenate([nb[i] for i in keep])) if any(len(nb[i]) for i in keep) else np.array([], int)
    bidx = {v: k for k, v in enumerate(bset)}
    nz, ny = len(keep), len(bset)
    rows, cols, vals = [], [], []
    r = 0
    for zi, i in enumerate(keep):
        for v in nb[i]:
            rows += [r, r]; cols += [zi, nz + bidx[v]]; vals += [1.0, -1.0]; r += 1
    if ny:
        rows += [r] * ny; cols += list(range(nz, nz + ny)); vals += [1.0] * ny
        nrow = r + 1
        A = coo_matrix((vals, (rows, cols)), shape=(nrow, nz + ny)).tocsr()
        bvec = np.zeros(nrow); bvec[-1] = cap
        res = linprog(-np.r_[np.ones(nz), np.zeros(ny)], A_ub=A, b_ub=bvec, bounds=(0, 1), method='highs')
        val = -res.fun
    else:
        val = nz
    return val / len(nb), per_point


def greedy_cover(nb, nB, alpha):
    """Achievable (oracle) robust detection: greedily add attacks with the smallest number of new
    benign alarms until the budget is spent."""
    cap = alpha * nB
    covered = np.zeros(nB, bool); used = 0; chosen = 0
    alive = np.ones(len(nb), bool)
    while alive.any():
        idx = np.where(alive)[0]
        cost = np.array([int((~covered[nb[i]]).sum()) for i in idx])
        j = int(np.argmin(cost)); i = idx[j]
        if used + cost[j] > cap:
            break                               # cheapest remaining attack no longer fits
        free = idx[cost == 0]                   # every zero-cost attack is detected at once
        if len(free):
            chosen += len(free); alive[free] = False; continue
        covered[nb[i]] = True; used += cost[j]; chosen += 1; alive[i] = False
    return chosen / len(nb)


def run_bounds(df, site, out_csv, profiles=('strict', 'trusted'), seeds=(0, 1, 2),
               kinds=('time', 'random'), n_att=1000, n_ben=30_000, alpha=0.01):
    y = df['Label'].to_numpy().astype(int); n = len(y)
    new = not os.path.exists(out_csv)
    with open(out_csv, 'a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['dataset', 'profile', 'split', 'seed', 'inputs', 'n_att', 'n_ben',
                                           'per_point_upper', 'union_upper', 'oracle_lower'])
        if new:
            w.writeheader()
        for prof in profiles:
            fsets = {'flow': [f for f in inputs(prof) if f not in CNT4], 'flow + counters': inputs(prof)}
            for kind in kinds:
                for seed in seeds:
                    rng = np.random.default_rng(seed)
                    tr, va, te = R._splits(n, kind, rng)
                    srng = np.random.default_rng(20_000 + seed)
                    ta, tb = te[y[te] == 1], te[y[te] == 0]
                    sa = srng.choice(ta, min(n_att, len(ta)), replace=False)
                    sb = srng.choice(tb, min(n_ben, len(tb)), replace=False)
                    for nm, fl in fsets.items():
                        t0 = time.time()
                        Xa = df.iloc[sa][fl].to_numpy(np.float64); Xb = df.iloc[sb][fl].to_numpy(np.float64)
                        t0us = df['t'].to_numpy(np.int64)[sa] * 1000
                        tend = t0us + df['FLOW_DURATION_MILLISECONDS'].to_numpy(np.float64)[sa].astype(np.int64) * 1000
                        epend = ((t0us >> 26) + 1) << 26
                        room = np.where((tend >> 26) == (t0us >> 26), (epend - 1 - tend) / 1000.0, -1.0)
                        nbu = neighbours(under_rel, Xa, Xb, fl, prof, room=room)
                        ub, pp = upper_bound(nbu, len(Xb), alpha)
                        nbo = neighbours(over_rel, Xa, Xb, fl, prof)
                        lb = greedy_cover(nbo, len(Xb), alpha)
                        w.writerow(dict(dataset=site, profile=prof, split=kind, seed=seed, inputs=nm, n_att=len(sa),
                                        n_ben=len(sb), per_point_upper=round(pp, 4), union_upper=round(ub, 4),
                                        oracle_lower=round(lb, 4)))
                        fh.flush()
                        print(f'{site} {prof:13s} {kind:6s} s{seed} {nm:16s} per-point {pp:.3f} union {ub:.3f} '
                              f'oracle-lower {lb:.3f} (n_ben {len(sb)}) [{time.time()-t0:.0f}s]', flush=True)
