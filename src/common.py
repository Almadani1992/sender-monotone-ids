"""Data loading (NetFlow-v3), per-source window counters, sender capability model,
detectors (normal, feature-drop, adversarially retrained, directional, directional + counter rules)
and an exact robustness verifier for tree ensembles over axis-aligned boxes.
"""
import gc
import zipfile

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# ----------------------------------------------------------------------------- data
NUM = ['FLOW_START_MILLISECONDS', 'L4_DST_PORT', 'PROTOCOL', 'CLIENT_TCP_FLAGS', 'SERVER_TCP_FLAGS',
       'IN_BYTES', 'IN_PKTS', 'OUT_BYTES', 'OUT_PKTS', 'LONGEST_FLOW_PKT', 'SHORTEST_FLOW_PKT',
       'FLOW_DURATION_MILLISECONDS', 'SRC_TO_DST_IAT_AVG', 'NUM_PKTS_UP_TO_128_BYTES', 'Label']


def _ip2int(s):
    p = s.astype(str).str.split('.', expand=True).fillna('0')
    p = p.apply(pd.to_numeric, errors='coerce').fillna(0).astype(np.int64).to_numpy()
    return ((p[:, 0] << 24) | (p[:, 1] << 16) | (p[:, 2] << 8) | p[:, 3]).astype(np.uint32)


def load_nf(zpath, chunksize=2_000_000):
    """Read an official NetFlow-v3 zip in chunks with compact dtypes, sorted by flow start."""
    zf = zipfile.ZipFile(zpath)
    name = [n for n in zf.namelist() if n.endswith('.csv') and 'NF-' in n.split('/')[-1]][0]
    parts = []
    with zf.open(name) as fh:
        for ch in pd.read_csv(fh, usecols=NUM + ['IPV4_SRC_ADDR', 'IPV4_DST_ADDR', 'Attack'],
                              chunksize=chunksize, low_memory=False):
            c = pd.DataFrame({'src': _ip2int(ch['IPV4_SRC_ADDR']), 'dst': _ip2int(ch['IPV4_DST_ADDR'])})
            c['t'] = pd.to_numeric(ch['FLOW_START_MILLISECONDS'], errors='coerce').fillna(0).to_numpy(np.int64)
            for col in NUM[1:]:
                c[col] = pd.to_numeric(ch[col], errors='coerce').fillna(0).to_numpy(np.float32)
            c['Attack'] = ch['Attack'].astype(str).to_numpy()
            parts.append(c)
            del ch
            gc.collect()
    df = pd.concat(parts, ignore_index=True)
    del parts
    gc.collect()
    df['Attack'] = df['Attack'].astype('category')
    df = df.sort_values('t', kind='stable', ignore_index=True)
    return df, name


CNT = ['SRC_FLOWS_W', 'SRC_DST_HOSTS_W', 'SRC_DST_PORTS_W', 'SRC_NOREPLY_W', 'SRC_SYN_NOACK_W',
       'DST_SRC_HOSTS_W', 'DST_FLOWS_W']


def _cum_distinct(key, val):
    first = ~pd.DataFrame({'k': key, 'v': val}).duplicated()
    return pd.Series(first.to_numpy(np.int32)).groupby(key, sort=False).cumsum().to_numpy(np.float32)


def add_counters(df, W=None):
    """Window counters with the switch's semantics (see counters): epochs of 2^26 us, a flow counted once in
    every epoch in which it is active, inputs = running maximum of the values read at its packets. Exact counts
    keyed by address. Under a sender that can only add traffic, every counter can only grow."""
    import counters as PC
    out = PC.counters(df['t'].to_numpy(), df['FLOW_DURATION_MILLISECONDS'].to_numpy(), df['src'].to_numpy(),
                      df['dst'].to_numpy(), df['L4_DST_PORT'].to_numpy(), df['PROTOCOL'].to_numpy(), exact=True)
    for k, v in out.items():
        df[k] = v
    df['SRC_NOREPLY_W'] = np.float32(0); df['SRC_SYN_NOACK_W'] = np.float32(0)   # removed counters (not up-only)
    del out
    gc.collect()
    return df


# ------------------------------------------------------------------ feature sets and directions
# Per-flow features a switch can keep. Direction = how a client-side sender can move it:
#  +1 only up (padding, dummy packets, delay), -1 only down, 0 cannot change, None both ways.
FLOW_ALL = ['PROTOCOL', 'OUT_BYTES', 'OUT_PKTS', 'SERVER_TCP_FLAGS', 'CLIENT_TCP_FLAGS', 'IN_BYTES', 'IN_PKTS',
            'LONGEST_FLOW_PKT', 'SHORTEST_FLOW_PKT', 'FLOW_DURATION_MILLISECONDS', 'SRC_TO_DST_IAT_AVG',
            'NUM_PKTS_UP_TO_128_BYTES']
DIRECTION = {'PROTOCOL': 0, 'OUT_BYTES': 0, 'OUT_PKTS': 0, 'SERVER_TCP_FLAGS': 0,
             'IN_BYTES': 1, 'IN_PKTS': 1, 'LONGEST_FLOW_PKT': 1, 'FLOW_DURATION_MILLISECONDS': 1,
             'CLIENT_TCP_FLAGS': None, 'SHORTEST_FLOW_PKT': None, 'SRC_TO_DST_IAT_AVG': None,
             'NUM_PKTS_UP_TO_128_BYTES': None, **{c: 1 for c in CNT}}
FLOW_DIR = [f for f in FLOW_ALL if DIRECTION[f] is not None]
FLOW_FIXED = [f for f in FLOW_ALL if DIRECTION[f] == 0]   # features the sender cannot change at all


def sender_box(x, feats, size):
    """Axis-aligned over-approximation of every feature vector a client-side sender can produce.

    size: 'medium' (pad 50 %, 5 dummy packets, delay x3, counters up to 10x) or 'unlimited'.
    Server-side fields and protocol are fixed; sender can only add traffic, never remove its own.
    """
    a, k, b, cm = (0.5, 5, 2.0, 10.0) if size == 'medium' else (1e6, 10**7, 1e6, 1e9)
    I = {f: i for i, f in enumerate(feats)}
    lo, hi = x.copy(), x.copy()
    inp = x[I['IN_PKTS']] if 'IN_PKTS' in I else 0.0

    def up(f, v):
        if f in I:
            hi[I[f]] = max(hi[I[f]], v)

    def down(f, v):
        if f in I:
            lo[I[f]] = min(lo[I[f]], v)

    if 'IN_BYTES' in I:
        up('IN_BYTES', x[I['IN_BYTES']] * (1 + a) + k * 1514)
    if 'IN_PKTS' in I:
        up('IN_PKTS', x[I['IN_PKTS']] + k)
    up('LONGEST_FLOW_PKT', 1514.0)
    if 'SHORTEST_FLOW_PKT' in I:
        down('SHORTEST_FLOW_PKT', 40.0)
        up('SHORTEST_FLOW_PKT', 1514.0)
    if 'FLOW_DURATION_MILLISECONDS' in I:
        up('FLOW_DURATION_MILLISECONDS', x[I['FLOW_DURATION_MILLISECONDS']] * (1 + b) + 1000 * b)
    if 'SRC_TO_DST_IAT_AVG' in I:
        down('SRC_TO_DST_IAT_AVG', 0.0)
        up('SRC_TO_DST_IAT_AVG', x[I['SRC_TO_DST_IAT_AVG']] * (1 + b) + 1000 * b)
    if 'NUM_PKTS_UP_TO_128_BYTES' in I:
        down('NUM_PKTS_UP_TO_128_BYTES', max(0.0, x[I['NUM_PKTS_UP_TO_128_BYTES']] - inp))
        up('NUM_PKTS_UP_TO_128_BYTES', x[I['NUM_PKTS_UP_TO_128_BYTES']] + k)
    if 'CLIENT_TCP_FLAGS' in I:
        down('CLIENT_TCP_FLAGS', 0.0)
        up('CLIENT_TCP_FLAGS', 255.0)
    for c in CNT:
        if c in I:
            up(c, x[I[c]] * cm + 100)
    return lo, hi


def sample_sender(X, feats, rng, size='medium'):
    """Random feasible sender perturbations (for adversarial retraining)."""
    out = X.copy()
    for i in range(len(X)):
        lo, hi = sender_box(X[i], feats, size)
        u = rng.random(len(feats))
        out[i] = lo + (hi - lo) * u
    return out


# ------------------------------------------------------------------------------- verifier
def leaf_boxes(tree):
    t = tree.tree_
    out = []

    def rec(node, lo, hi):
        if t.children_left[node] == -1:
            v = t.value[node][0]
            out.append((lo.copy(), hi.copy(), float(v[1] / v.sum())))
            return
        f, th = t.feature[node], t.threshold[node]
        h2 = hi.copy(); h2[f] = min(h2[f], th); rec(t.children_left[node], lo, h2)      # x <= th
        l2 = lo.copy(); l2[f] = max(l2[f], th); rec(t.children_right[node], l2, hi)     # x >  th
    d = t.n_features
    rec(0, np.full(d, -np.inf), np.full(d, np.inf))
    return np.array([b[0] for b in out]), np.array([b[1] for b in out]), np.array([b[2] for b in out])


def _reach(LHV, lo, hi):
    L, H, _ = LHV
    return np.where(np.all((hi > L) & (lo <= H), axis=1))[0]


def forest_score(trees, x):
    return float(np.mean([tr[2][_reach(tr, x, x)][0] for tr in trees]))


EPS = 1e-9   # one shared margin so that detection and certification never disagree by rounding


def detected(trees, x, thr):
    return forest_score(trees, x) > thr + EPS


def certify(trees, lo, hi, thr, budget=50_000, return_witness=False):
    """True: every input in the closed box [lo, hi] keeps the mean leaf value > thr. False: some input
    does not (with return_witness=True, also returns one such input). None: search budget exhausted.

    Exact for the box: leaf regions are half-open (L, H] per coordinate, so a combination of leaves is
    feasible only if every coordinate admits an x with x > max(L), x >= lo and x <= min(H, hi)."""
    thr = thr + EPS
    T = len(trees)
    lo = np.asarray(lo, dtype=np.float64); hi = np.asarray(hi, dtype=np.float64)
    R = [_reach(tr, lo, hi) for tr in trees]
    if any(len(r) == 0 for r in R):
        return (True, None) if return_witness else True
    minv = [trees[t][2][R[t]].min() for t in range(T)]
    if sum(minv) / T > thr:
        return (True, None) if return_witness else True
    order = np.argsort([len(r) for r in R])
    suffix = np.zeros(T + 1)
    for j in range(T - 1, -1, -1):
        suffix[j] = suffix[j + 1] + minv[order[j]]
    cnt = [0]
    found = [None]

    def empty(cl, ch):
        # exists x with x > cl, x >= lo, x <= ch ?
        return np.any(np.where(cl >= lo, ch <= cl, ch < lo))

    def point(cl, ch):
        x = np.where(cl >= lo, np.nextafter(cl, np.inf), lo)
        return np.minimum(x, ch)

    def dfs(i, cl, ch, s):
        cnt[0] += 1
        if cnt[0] > budget:
            raise TimeoutError
        if i == T:
            if s / T <= thr:
                found[0] = point(cl, ch)
                return True
            return False
        t = order[i]
        L, H, V = trees[t]
        for l in sorted(R[t], key=lambda l: V[l]):
            if (s + V[l] + suffix[i + 1]) / T > thr:
                break
            ncl = np.maximum(cl, L[l]); nch = np.minimum(ch, H[l])
            if empty(ncl, nch):
                continue
            if dfs(i + 1, ncl, nch, s + V[l]):
                return True
        return False
    try:
        ev = dfs(0, np.full_like(lo, -np.inf), hi.copy(), 0.0)
    except TimeoutError:
        return (None, None) if return_witness else None
    return (not ev, found[0]) if return_witness else (not ev)


# ------------------------------------------------------------------------------- detectors
class _DetForest(RandomForestClassifier):
    """Random forest whose scores are summed in a fixed order (one thread at prediction), so that
    a detector with few distinct scores always lands on the same side of its threshold."""

    def predict_proba(self, X):
        nj, self.n_jobs = self.n_jobs, 1
        try:
            return super().predict_proba(X)
        finally:
            self.n_jobs = nj


def make_forest(n_trees, depth, seed, cst=None):
    return _DetForest(n_estimators=n_trees, max_depth=depth, class_weight='balanced',
                                  random_state=seed, n_jobs=2, monotonic_cst=cst)


def counter_rules(Xc_train_benign, q=0.9999):
    """One threshold per counter: the q-quantile of benign values. 'Any counter above its threshold'
    is non-decreasing in every counter, so OR-ing it with a directional forest keeps the guarantee."""
    return np.quantile(Xc_train_benign, q, axis=0)


def leaf_boxes_in(tree, cols, d):
    """Leaf boxes of a tree trained on a column subset, written in a d-dimensional feature space."""
    L, H, V = leaf_boxes(tree)
    Lf = np.full((len(V), d), -np.inf); Hf = np.full((len(V), d), np.inf)
    Lf[:, cols] = L; Hf[:, cols] = H
    return Lf, Hf, V


class MixedForest:
    """Union of a forest on fixed fields and a directional forest, scored by the mean over all trees.
    Every tree is non-decreasing in every field a sender can move, so the union keeps the guarantee,
    and feature-drop and the directional forest are its two extreme cases."""

    def __init__(self, feats, n_fixed, n_dir, depth, seed):
        self.feats = list(feats)
        self.fix_cols = [self.feats.index(f) for f in FLOW_FIXED]
        cst = [DIRECTION[f] for f in self.feats]
        self.n_fixed, self.n_dir = n_fixed, n_dir
        self.fd = make_forest(n_fixed, depth, seed) if n_fixed else None
        self.dr = make_forest(n_dir, depth, seed + 1000, cst) if n_dir else None

    def fit(self, X, y):
        if self.fd is not None:
            self.fd.fit(X[:, self.fix_cols], y)
        if self.dr is not None:
            self.dr.fit(X, y)
        return self

    def predict_proba(self, X):
        s = np.zeros(len(X))
        if self.fd is not None:
            s += self.n_fixed * self.fd.predict_proba(X[:, self.fix_cols])[:, 1]
        if self.dr is not None:
            s += self.n_dir * self.dr.predict_proba(X)[:, 1]
        s /= (self.n_fixed + self.n_dir)
        return np.column_stack([1 - s, s])

    def trees(self):
        d = len(self.feats)
        out = []
        if self.fd is not None:
            out += [leaf_boxes_in(e, self.fix_cols, d) for e in self.fd.estimators_]
        if self.dr is not None:
            out += [leaf_boxes(e) for e in self.dr.estimators_]
        return out


CNT_DST = ['DST_SRC_HOSTS_W', 'DST_FLOWS_W']   # victim-side counters: spoofed or spread sources still raise them


def resources(trees):
    """Switch footprint of a forest given as leaf boxes: leaves (decision-table entries) and,
    per feature, the number of distinct split thresholds (each adds one range to that feature's table)."""
    leaves = sum(len(t[2]) for t in trees)
    d = trees[0][0].shape[1]
    thr = [set() for _ in range(d)]
    for L, H, _ in trees:
        for j in range(d):
            thr[j].update(v for v in np.concatenate([L[:, j], H[:, j]]) if np.isfinite(v))
    return leaves, [len(s) for s in thr]


# ============================================================ threat-model profiles
# A profile says, for every switch-computable quantity, how an additive sender can move it:
#   +1 only up, 0 not at all, None both ways (unusable by a certified detector).
# Additive sender: may pad its own packets, add packets and flows, and delay packets; it never removes
# or speeds up the packets its attack needs. CLIENT_TCP_FLAGS is a bitwise OR over the client's packets,
# so added packets can only set bits and the value can only grow.
CNT3 = ['SRC_FLOWS_W', 'SRC_DST_HOSTS_W', 'SRC_DST_PORTS_W', 'SRC_NOREPLY_W', 'DST_SRC_HOSTS_W', 'DST_FLOWS_W']
SERVER_SIDE = ['OUT_BYTES', 'OUT_PKTS', 'SERVER_TCP_FLAGS']
_CLIENT = {'PROTOCOL': 0, 'CLIENT_TCP_FLAGS': 1, 'IN_BYTES': 1, 'IN_PKTS': 1, 'LONGEST_FLOW_PKT': 1,
           'FLOW_DURATION_MILLISECONDS': 1, 'SHORTEST_FLOW_PKT': None, 'SRC_TO_DST_IAT_AVG': None,
           'NUM_PKTS_UP_TO_128_BYTES': None, 'SRC_SYN_NOACK_W': None,
           'SRC_FLOWS_W': 1, 'SRC_DST_HOSTS_W': 1, 'SRC_DST_PORTS_W': 1, 'DST_SRC_HOSTS_W': 1, 'DST_FLOWS_W': 1}
PROFILES = {
    # strict: the sender can also elicit or cut short server replies, so server-side fields move both ways
    # NetFlow's LONGEST_FLOW_PKT and FLOW_DURATION_MILLISECONDS cover both directions, so a sender that
    # can cut server replies short can also lower them: two-way under this profile.
    'strict': {**_CLIENT, 'OUT_BYTES': None, 'OUT_PKTS': None, 'SERVER_TCP_FLAGS': None, 'SRC_NOREPLY_W': None,
               'LONGEST_FLOW_PKT': None, 'FLOW_DURATION_MILLISECONDS': None},
    # trusted: server replies are taken as fixed (the usual assumption in the NIDS literature)
    'trusted': {**_CLIENT, 'OUT_BYTES': 0, 'OUT_PKTS': 0, 'SERVER_TCP_FLAGS': 0, 'SRC_NOREPLY_W': 1},
}


def feats_of(prof, kind):
    D = PROFILES[prof]
    if kind == 'all':
        return list(FLOW_ALL)
    if kind == 'fixed':
        return [f for f in FLOW_ALL if D[f] == 0]
    if kind == 'dir':
        return [f for f in FLOW_ALL if D[f] is not None]
    if kind == 'cnt':
        return [c for c in CNT3 if D[c] is not None]
    if kind == 'cnt_victim':
        return ['DST_SRC_HOSTS_W', 'DST_FLOWS_W']
    raise ValueError(kind)


def sender_box_p(x, feats, size, prof):
    """Over-approximating box of all feature vectors an additive sender can produce under a profile.
    Up-only fields may grow (medium: pad 50 %, 5 extra packets, delay x3, counters x10 + 100; unlimited:
    no bound); fixed fields stay; two-way fields may take any value in their range (medium: bounded)."""
    D = PROFILES[prof]
    a, k, b, cm = (0.5, 5, 2.0, 10.0) if size == 'medium' else (1e6, 1e7, 1e6, 1e9)
    lo, hi = x.astype(np.float64).copy(), x.astype(np.float64).copy()
    I = {f: i for i, f in enumerate(feats)}
    for f, i in I.items():
        v, d = float(x[i]), D[f]
        if d == 0:
            continue
        if f in ('IN_BYTES', 'OUT_BYTES'):
            up_, dn_ = v * (1 + a) + k * 1514, v * max(0.0, 1 - a) if size == 'medium' else 0.0
        elif f in ('IN_PKTS', 'OUT_PKTS', 'NUM_PKTS_UP_TO_128_BYTES'):
            up_, dn_ = v + k, max(0.0, v - k) if size == 'medium' else 0.0
        elif f in ('LONGEST_FLOW_PKT', 'SHORTEST_FLOW_PKT'):
            up_, dn_ = 1514.0, 0.0
        elif f in ('FLOW_DURATION_MILLISECONDS', 'SRC_TO_DST_IAT_AVG'):
            up_, dn_ = v * (1 + b) + 1000 * b, 0.0
        elif f in ('CLIENT_TCP_FLAGS', 'SERVER_TCP_FLAGS'):
            up_, dn_ = 255.0, 0.0
        else:                                   # window counters (and their up-only differences)
            up_, dn_ = (v * cm + 100 if v >= 0 else v + abs(v) * cm + 100), 0.0
        hi[i] = max(v, up_)
        if d is None:
            lo[i] = min(v, dn_)
    return lo, hi


def sample_sender_p(X, feats, rng, prof, size='medium'):
    out = X.astype(np.float64).copy()
    for i in range(len(X)):
        lo, hi = sender_box_p(X[i], feats, size, prof)
        out[i] = lo + (hi - lo) * rng.random(len(feats))
    return out


class MixedForestP:
    """Fixed-field trees plus direction-constrained trees, mean score over all trees (profile-aware)."""

    def __init__(self, feats, prof, n_fixed, n_dir, depth, seed):
        D = PROFILES[prof]
        self.feats = list(feats)
        self.fix_cols = [i for i, f in enumerate(self.feats) if D[f] == 0]
        if not self.fix_cols:
            n_dir, n_fixed = n_dir + n_fixed, 0
        self.n_fixed, self.n_dir = n_fixed, n_dir
        self.fd = make_forest(n_fixed, depth, seed) if n_fixed else None
        self.dr = make_forest(n_dir, depth, seed + 1000, [D[f] for f in self.feats])

    def fit(self, X, y):
        if self.fd is not None:
            self.fd.fit(X[:, self.fix_cols], y)
        self.dr.fit(X, y)
        return self

    def predict_proba(self, X):
        s = self.n_dir * self.dr.predict_proba(X)[:, 1]
        if self.fd is not None:
            s += self.n_fixed * self.fd.predict_proba(X[:, self.fix_cols])[:, 1]
        s /= (self.n_fixed + self.n_dir)
        return np.column_stack([1 - s, s])

    def trees(self):
        out = [leaf_boxes(e) for e in self.dr.estimators_]
        if self.fd is not None:
            d = len(self.feats)
            out = [leaf_boxes_in(e, self.fix_cols, d) for e in self.fd.estimators_] + out
        return out


def robust_ceiling(Xa, Xb, feats, prof, fa_levels=(0.001, 0.01, 0.05), chunk=8000):
    """Upper bound on the share of attacks that ANY detector on these features can detect robustly
    against an unbounded additive sender while raising at most a given share of false alarms.

    A detector that is robust at attack point a must also alarm on every input the sender can reach from a,
    i.e. on every benign point b that agrees with a on fixed fields and is >= a on every up-only field
    (two-way fields are free). So the share of benign points dominating a must not exceed the false-alarm
    budget. Returns, per budget, the share of attacks that pass this necessary test."""
    D = PROFILES[prof]
    FLAGS = ('CLIENT_TCP_FLAGS', 'SERVER_TCP_FLAGS')
    up = [i for i, f in enumerate(feats) if D[f] == 1 and f not in FLAGS]
    upf = [i for i, f in enumerate(feats) if D[f] == 1 and f in FLAGS]   # reachable = bitwise superset
    fx = [i for i, f in enumerate(feats) if D[f] == 0]
    A, B = Xa.astype(np.float64), Xb.astype(np.float64)
    cnt = np.zeros(len(A))
    for s in range(0, len(B), chunk):
        b = B[s:s + chunk]
        dom = np.ones((len(A), len(b)), bool)
        for j in up:
            dom &= b[None, :, j] >= A[:, None, j]
        for j in upf:
            ai = A[:, j].astype(np.int64)[:, None]
            dom &= (b[:, j].astype(np.int64)[None, :] & ai) == ai
        for j in fx:
            dom &= b[None, :, j] == A[:, None, j]
        cnt += dom.sum(1)
    share = cnt / len(B)
    return {fa: float(np.mean(share <= fa)) for fa in fa_levels}, share


def realizable_perturb(x, feats, prof, rng, n):
    """n random perturbations that a medium additive sender can actually produce (consistent across
    fields): k added packets of random sizes, padding of existing bytes, delay, OR-ed client flags,
    m added flows from the same source (and to the same victim); under 'strict' also elicited or cut
    server replies. Returns an (n, d) array."""
    I = {f: i for i, f in enumerate(feats)}
    D = PROFILES[prof]
    X = np.repeat(x[None, :].astype(np.float64), n, axis=0)
    k = rng.integers(0, 6, n)                                  # added packets
    sizes = rng.integers(40, 1515, (n, 5)) * (np.arange(5)[None, :] < k[:, None])
    add_b = sizes.sum(1)
    pad = rng.random(n) * 0.5
    m = rng.integers(0, 11, n) * (rng.random(n) < 0.5) * np.maximum(1, x[I['SRC_FLOWS_W']] if 'SRC_FLOWS_W' in I else 1)

    def has(f):
        return f in I

    if has('IN_BYTES'):
        X[:, I['IN_BYTES']] = x[I['IN_BYTES']] * (1 + pad) + add_b
    if has('IN_PKTS'):
        X[:, I['IN_PKTS']] = x[I['IN_PKTS']] + k
    if has('LONGEST_FLOW_PKT'):
        mx = np.maximum(sizes.max(1), np.minimum(1514, x[I['LONGEST_FLOW_PKT']] * (1 + pad)))
        X[:, I['LONGEST_FLOW_PKT']] = np.maximum(x[I['LONGEST_FLOW_PKT']], mx)
    if has('SHORTEST_FLOW_PKT'):
        small = np.where(k > 0, np.where(sizes > 0, sizes, 1e9).min(1), 1e9)
        X[:, I['SHORTEST_FLOW_PKT']] = np.minimum(x[I['SHORTEST_FLOW_PKT']] * (1 + pad), small)
    dur = x[I['FLOW_DURATION_MILLISECONDS']] if has('FLOW_DURATION_MILLISECONDS') else 0.0
    newdur = dur * (1 + 2 * rng.random(n)) + 2000 * rng.random(n) * (rng.random(n) < 0.5)
    if has('FLOW_DURATION_MILLISECONDS'):
        X[:, I['FLOW_DURATION_MILLISECONDS']] = newdur
    if has('SRC_TO_DST_IAT_AVG'):
        pk = (x[I['IN_PKTS']] if has('IN_PKTS') else 1) + k
        X[:, I['SRC_TO_DST_IAT_AVG']] = newdur / np.maximum(1, pk - 1)
    if has('NUM_PKTS_UP_TO_128_BYTES'):
        X[:, I['NUM_PKTS_UP_TO_128_BYTES']] = x[I['NUM_PKTS_UP_TO_128_BYTES']] + (
            (sizes > 0) & (sizes <= 128)).sum(1)
    is_tcp = (x[I['PROTOCOL']] == 6) if has('PROTOCOL') else True
    if has('CLIENT_TCP_FLAGS') and is_tcp:
        bits = rng.integers(0, 32, n) * (rng.random(n) < 0.5)
        X[:, I['CLIENT_TCP_FLAGS']] = x[I['CLIENT_TCP_FLAGS']].astype(np.int64) | bits
    for c in ('SRC_FLOWS_W', 'DST_FLOWS_W'):
        if has(c):
            X[:, I[c]] = x[I[c]] + m
    for c in ('SRC_DST_HOSTS_W', 'SRC_DST_PORTS_W', 'DST_SRC_HOSTS_W'):
        if has(c):
            X[:, I[c]] = x[I[c]] + np.floor(m * rng.random(n))
    if prof == 'strict':
        for f in ('OUT_BYTES', 'OUT_PKTS'):
            if has(f):
                X[:, I[f]] = x[I[f]] * (0.5 + rng.random(n)) * (rng.random(n) < 0.8)
        if has('SERVER_TCP_FLAGS'):
            X[:, I['SERVER_TCP_FLAGS']] = np.where(rng.random(n) < 0.5, x[I['SERVER_TCP_FLAGS']],
                                                   x[I['SERVER_TCP_FLAGS']].astype(np.int64) & rng.integers(0, 256, n))
        if has('SRC_NOREPLY_W'):
            X[:, I['SRC_NOREPLY_W']] = np.maximum(0, x[I['SRC_NOREPLY_W']] + m - rng.integers(0, 3, n))
    elif has('SRC_NOREPLY_W'):
        X[:, I['SRC_NOREPLY_W']] = x[I['SRC_NOREPLY_W']] + np.floor(m * rng.random(n))
    return X


# ------------------------------------------------------------------ switch-sized monotone boosting
def _hgb_leaf_boxes(pred, d, scale):
    nodes = pred.nodes
    out = []

    def rec(i, lo, hi):
        nd = nodes[i]
        if nd['is_leaf']:
            out.append((lo.copy(), hi.copy(), float(nd['value']) * scale))
            return
        f, th = int(nd['feature_idx']), float(nd['num_threshold'])
        h2 = hi.copy(); h2[f] = min(h2[f], th); rec(int(nd['left']), lo, h2)     # x <= th
        l2 = lo.copy(); l2[f] = max(l2[f], th); rec(int(nd['right']), l2, hi)    # x >  th
    rec(0, np.full(d, -np.inf), np.full(d, np.inf))
    return np.array([b[0] for b in out]), np.array([b[1] for b in out]), np.array([b[2] for b in out])


class MonoBoost:
    """Gradient-boosted trees (histogram), switch-sized, with per-feature monotonic constraints from a
    profile (or none). Score = decision function = baseline + sum of leaf values. For the verifier, the
    trees are returned with leaf values scaled by the number of trees, so that their mean equals the sum,
    and thresholds are moved by the baseline (mean_threshold)."""

    def __init__(self, feats, prof, n_iter, depth, seed, constrained=True, lr=0.3):
        from sklearn.ensemble import HistGradientBoostingClassifier
        cst = [PROFILES[prof][f] or 0 for f in feats] if constrained else None
        self.m = HistGradientBoostingClassifier(max_iter=n_iter, max_depth=depth, max_leaf_nodes=31,
                                                learning_rate=lr, monotonic_cst=cst, class_weight='balanced',
                                                early_stopping=False, random_state=seed)
        self.d = len(feats)

    def fit(self, X, y):
        self.m.fit(X, y)
        return self

    def score(self, X):
        return self.m.decision_function(X)

    def predict_proba(self, X):        # interface used by run code; first column unused
        s = self.score(X)
        return np.column_stack([-s, s])

    def baseline(self):
        return float(np.ravel(self.m._baseline_prediction)[0])

    def trees(self):
        T = len(self.m._predictors)
        return [_hgb_leaf_boxes(p[0], self.d, T) for p in self.m._predictors]

    def mean_threshold(self, thr):
        return thr - self.baseline()


def robust_ceiling_v2(Xa, Xb, feats, prof, fa_levels=(0.001, 0.01, 0.05), chunk=4000, min_pkt=60, mtu=1514):
    """Ceiling with an UNDER-approximation of the sender's reachable set, so that the bound stays valid.

    Benign point b counts against attack point a only if the sender can provably turn a into b on every
    quantity the detector reads (up-only and fixed ones): fixed fields equal; client flags a bitwise superset
    (equal if not TCP); packets and bytes grow with at least min_pkt bytes per added packet plus the padding
    needed to reach b's longest packet; longest packet and duration grow; per-source flows grow, while
    distinct destinations, distinct ports, flows to the victim and no-reply flows grow by at most the
    number of added flows; distinct sources at the victim stay (one attacking host, no spoofing).
    Returns (dict fa -> share of attacks with dominated benign share <= fa, per-attack share)."""
    D = PROFILES[prof]
    I = {f: i for i, f in enumerate(feats)}
    A, B = Xa.astype(np.float64), Xb.astype(np.float64)
    cnt = np.zeros(len(A))
    fixed = [I[f] for f in feats if D[f] == 0]
    for s in range(0, len(B), chunk):
        b = B[s:s + chunk][None, :, :]
        a = A[:, None, :]
        ok = np.ones((len(A), b.shape[1]), bool)
        for j in fixed:
            ok &= b[..., j] == a[..., j]
        g = lambda f: (a[..., I[f]], b[..., I[f]])
        if 'CLIENT_TCP_FLAGS' in I:
            af, bf = g('CLIENT_TCP_FLAGS'); ai = af.astype(np.int64); bi = bf.astype(np.int64)
            tcp = (a[..., I['PROTOCOL']] == 6) if 'PROTOCOL' in I else True
            ok &= np.where(tcp, (bi & ai) == ai, bi == ai)
        if 'SERVER_TCP_FLAGS' in I and D['SERVER_TCP_FLAGS'] == 1:
            af, bf = g('SERVER_TCP_FLAGS'); ai = af.astype(np.int64); ok &= (bf.astype(np.int64) & ai) == ai
        dp = db = dl = 0.0
        if 'IN_PKTS' in I:
            ap, bp = g('IN_PKTS'); dp = bp - ap; ok &= dp >= 0
        if 'LONGEST_FLOW_PKT' in I:
            al, bl = g('LONGEST_FLOW_PKT'); dl = bl - al; ok &= dl >= 0
        if 'IN_BYTES' in I:
            ab, bb = g('IN_BYTES'); db = bb - ab; ok &= db >= min_pkt * dp + dl
        if 'FLOW_DURATION_MILLISECONDS' in I:
            ad, bd = g('FLOW_DURATION_MILLISECONDS'); ok &= bd >= ad
        for f in ('OUT_BYTES', 'OUT_PKTS'):
            if f in I and D[f] == 1:
                x0, x1 = g(f); ok &= x1 >= x0
        if 'SRC_FLOWS_W' in I:
            af_, bf_ = g('SRC_FLOWS_W'); dfl = bf_ - af_; ok &= dfl >= 0
            for f in ('SRC_DST_HOSTS_W', 'SRC_DST_PORTS_W', 'DST_FLOWS_W', 'SRC_NOREPLY_W'):
                if f in I and D[f] == 1:
                    x0, x1 = g(f); ok &= (x1 >= x0) & (x1 - x0 <= dfl)
        else:
            for f in ('SRC_DST_HOSTS_W', 'SRC_DST_PORTS_W', 'DST_FLOWS_W', 'SRC_NOREPLY_W'):
                if f in I and D[f] == 1:
                    x0, x1 = g(f); ok &= x1 == x0
        if 'DST_SRC_HOSTS_W' in I:
            x0, x1 = g('DST_SRC_HOSTS_W'); ok &= x1 == x0
        cnt += ok.sum(1)
    share = cnt / len(B)
    return {fa: float(np.mean(share <= fa)) for fa in fa_levels}, share
