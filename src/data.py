"""Data preparation and shared experiment helpers: splits, thresholds, sender boxes.

For each profile ('strict', 'trusted'), split type (time-ordered, stratified random) and seed,
train switch-sized detectors (10 trees, depth 8), set the alarm threshold for 1 % false alarms on
validation benign traffic, and measure detection, false alarms, and the share of detected attacks that
is provably robust against a medium and an unlimited additive sender (exact verifier).
"""
import csv
import gc
import json
import os
import time

import numpy as np

import common as L

FIELDS = ['dataset', 'profile', 'split', 'seed', 'method', 'detection_rate', 'false_alarm_rate',
          'certified_medium', 'certified_unlimited', 'undecided_unlimited', 'robust_detection_rate',
          'val_detection_rate', 'n_test_attacks', 'n_test_benign', 'leaves', 'thresholds', 'n_features',
          'per_family_detection', 'note']
PICK = 'ours: picked on validation'


def method_table(prof):
    fx, dr, cn, cv = (L.feats_of(prof, k) for k in ('fixed', 'dir', 'cnt', 'cnt_victim'))
    allf = L.feats_of(prof, 'all')
    return {
        'normal: flow': (allf, 'plain'),
        'normal: flow + counters': (allf + L.CNT3, 'plain'),
        'adversarial retraining: flow + counters': (allf + L.CNT3, 'adv'),
        'feature-drop: fixed fields only': (fx, 'plain'),
        'ours: directional flow': (dr, 'mono'),
        'ours: directional flow + counters': (dr + cn, 'mono'),
        'ours: directional flow + victim-side counters': (dr + cv, 'mono'),
        'ours: mixed fixed-field + directional trees': (dr + cn, 'mixed'),
    }


POOL = ['feature-drop: fixed fields only', 'ours: directional flow', 'ours: directional flow + counters',
        'ours: mixed fixed-field + directional trees']


def prepare(zpath, max_rows=4_000_000, seed=0):
    df, name = L.load_nf(zpath)
    n_full = len(df)
    df = L.add_counters(df)
    if len(df) > max_rows:
        keep = np.random.default_rng(seed).random(len(df)) < max_rows / len(df)
        df = df.loc[keep].reset_index(drop=True)
    gc.collect()
    return df, name, n_full


def _splits(n, kind, rng):
    if kind == 'time':
        c1, c2 = int(.6 * n), int(.7 * n)
        return np.arange(c1), np.arange(c1, c2), np.arange(c2, n)
    perm = rng.permutation(n)
    return perm[:int(.6 * n)], perm[int(.6 * n):int(.7 * n)], perm[int(.7 * n):]


def run_dataset(df, site, out_csv, profiles=('strict', 'trusted'), seeds=(0, 1, 2, 3, 4),
                kinds=('time', 'random'), nsamp=600, n_trees=10, depth=8):
    y = df['Label'].to_numpy().astype(int)
    fam = df['Attack'].astype(str).to_numpy()
    n = len(y)
    cols = sorted(set(L.FLOW_ALL + L.CNT3))
    Xall = df[cols].to_numpy(np.float64)
    ci = {c: i for i, c in enumerate(cols)}
    new_file = not os.path.exists(out_csv)
    with open(out_csv, 'a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for prof in profiles:
            table = method_table(prof)
            for kind in kinds:
                for seed in seeds:
                    t0 = time.time()
                    rng = np.random.default_rng(seed)
                    tr, va, te = _splits(n, kind, rng)
                    b, a = tr[y[tr] == 0], tr[y[tr] == 1]
                    trs = np.concatenate([rng.choice(b, min(200_000, len(b)), replace=False),
                                          rng.choice(a, min(200_000, len(a)), replace=False)])
                    te_att = te[y[te] == 1]
                    samp = rng.choice(te_att, min(nsamp, len(te_att)), replace=False)
                    fams = list(np.unique(fam[te_att]))
                    adv_rng = np.random.default_rng(10_000 + seed)
                    rows = {}
                    for meth, (fl, mode) in table.items():
                        X = Xall[:, [ci[f] for f in fl]]
                        Xtr, ytr = X[trs], y[trs]
                        if mode == 'adv':
                            att = np.where(ytr == 1)[0]
                            pick = adv_rng.choice(att, min(50_000, len(att)), replace=False)
                            Xtr = np.vstack([Xtr, L.sample_sender_p(Xtr[pick], fl, adv_rng, prof)])
                            ytr = np.concatenate([ytr, np.ones(len(pick), int)])
                        if mode == 'mixed':
                            m = L.MixedForestP(fl, prof, n_trees // 2, n_trees - n_trees // 2, depth, seed).fit(Xtr, ytr)
                            trees = m.trees()
                        else:
                            cst = [L.PROFILES[prof][f] for f in fl] if mode == 'mono' else None
                            m = L.make_forest(n_trees, depth, seed, cst).fit(Xtr, ytr)
                            trees = [L.leaf_boxes(e) for e in m.estimators_]
                        pv, pt = m.predict_proba(X[va])[:, 1], m.predict_proba(X[te])[:, 1]
                        thr = float(np.quantile(pv[y[va] == 0], 0.99))
                        det = pt > thr + L.EPS
                        vtpr = float((pv[y[va] == 1] > thr + L.EPS).mean())
                        tpr = float(det[y[te] == 1].mean())
                        fpr = float(det[y[te] == 0].mean())
                        cert = {'medium': [], 'unlimited': []}
                        und = 0
                        for i in samp:
                            x = X[i]
                            if not L.detected(trees, x, thr):
                                continue
                            for size in ('medium', 'unlimited'):
                                lo, hi = L.sender_box_p(x, fl, size, prof)
                                c = L.certify(trees, lo, hi, thr)
                                if c is None and size == 'unlimited':
                                    und += 1
                                cert[size].append(bool(c))
                        cm = float(np.mean(cert['medium'])) if cert['medium'] else float('nan')
                        cu = float(np.mean(cert['unlimited'])) if cert['unlimited'] else float('nan')
                        leaves, nthr = L.resources(trees)
                        famd = {f: round(float(det[(y[te] == 1) & (fam[te] == f)].mean()), 3) for f in fams}
                        row = dict(dataset=site, profile=prof, split=kind, seed=seed, method=meth,
                                   detection_rate=round(tpr, 4), false_alarm_rate=round(fpr, 5),
                                   certified_medium=round(cm, 4), certified_unlimited=round(cu, 4),
                                   undecided_unlimited=und, robust_detection_rate=round(tpr * cu, 4),
                                   val_detection_rate=round(vtpr, 4), n_test_attacks=int((y[te] == 1).sum()),
                                   n_test_benign=int((y[te] == 0).sum()), leaves=leaves, thresholds=sum(nthr),
                                   n_features=len(fl), per_family_detection=json.dumps(famd), note='')
                        rows[meth] = row
                        w.writerow(row)
                        fh.flush()
                        print(f'{site} {prof:13s} {kind:6s} s{seed} {meth:46s} caught {tpr:.3f} FA {fpr:.4f} '
                              f'cert {cm:.3f}/{cu:.3f} und {und}', flush=True)
                    # every pool member is certified for every input, so choosing on validation keeps the guarantee
                    best = max(POOL, key=lambda m_: (rows[m_]['val_detection_rate'], -POOL.index(m_)))
                    row = dict(rows[best], method=PICK, note='picked: ' + best)
                    w.writerow(row)
                    fh.flush()
                    print(f'{site} {prof:13s} {kind:6s} s{seed} {PICK:46s} caught {row["detection_rate"]:.3f} '
                          f'({best})  [{time.time() - t0:.0f}s]', flush=True)
    del Xall
    gc.collect()
