"""Main experiment: every detector per dataset, profile, split and seed, with the exact verifier and matched false alarms.
two operating points and the no-reply counter dropped.

Detectors (10 trees each; forests depth 8; boosting 10 rounds, depth <= 8, <= 31 leaves):
  baselines on all per-flow quantities + counters: RF, GB, RF adversarial retraining (random medium sender),
  GB adversarial retraining (random medium sender), GB worst-case retraining (verifier counterexamples
  against the unlimited sender, two rounds);
  GB unconstrained on exactly our inputs; feature-drop (fixed fields);
  monotone GB on per-flow inputs only (as in Abbasi et al.); monotone RF + counters;
  ours: monotone GB + counters; dominance rules (<= 64 rules, certified by construction).
Operating points: threshold at 1 % false alarms on validation benign (main), and at 1 % on test benign
(calibration-matched comparison, reported separately).
"""
import csv, json, os, time
import numpy as np
import common as L
import data as R
import bounds as B

FIELDS = ['dataset', 'profile', 'split', 'seed', 'method', 'detection_rate', 'false_alarm_rate',
          'certified_medium', 'certified_unlimited', 'undecided', 'robust', 'robust_medium',
          'det_at_testfa', 'robust_at_testfa', 'val_detection_rate', 'n_test_attacks', 'n_test_benign',
          'n_verified', 'leaves', 'thresholds', 'n_features', 'per_family_detection']


def table(prof):
    allf = L.FLOW_ALL + B.CNT4
    ours = B.inputs(prof)
    flow_ours = [f for f in ours if f not in B.CNT4]
    fixed = [f for f in L.FLOW_ALL if L.PROFILES[prof][f] == 0]
    return {
        'RF + counters': (allf, 'rf', None),
        'GB + counters': (allf, 'gb', None),
        'RF, adversarial retraining': (allf, 'rf', 'adv'),
        'GB, adversarial retraining': (allf, 'gb', 'adv'),
        'GB, worst-case retraining': (allf, 'gb', 'worst'),
        'GB, our inputs (unconstrained)': (ours, 'gb', None),
        'Feature-drop': (fixed, 'rf', None),
        'Monotone GB, per-flow (Abbasi et al.)': (flow_ours, 'mgb', None),
        'Monotone RF + counters': (ours, 'mrf', None),
        'Ours: monotone GB + counters': (ours, 'mgb', None),
        'Dominance rules': (ours, 'rules', None),
        'Counter thresholds': (B.CNT4, 'cthr', None),
    }


class Rules:
    """Alarm iff the input dominates one of k chosen training attacks (fixed inputs equal, others >=).
    Robust against an unlimited additive sender by construction (the alarm region is an up-set)."""

    def __init__(self, feats, prof, k=64):
        self.feats, self.prof, self.k = feats, prof, k

    def fit(self, Xa, Xb_val, alpha=0.01):
        nb = B.neighbours(B.over_rel, Xa, Xb_val, self.feats, self.prof)
        cap = alpha * len(Xb_val); covered = set(); chosen = []
        gain = np.array([len(x) for x in nb])
        order = list(np.argsort(gain))
        # greedy: rule with fewest new benign alarms; ties broken by how many training attacks it covers
        cov_att = B.neighbours(B.over_rel, Xa, Xa, self.feats, self.prof)
        cnt_att = np.array([len(x) for x in cov_att])
        att_cov = set()
        while len(chosen) < self.k and order:
            cand = order[:300]
            best = min(cand, key=lambda i: (len(set(nb[i].tolist()) - covered), -len(set(cov_att[i].tolist()) - att_cov)))
            c = len(set(nb[best].tolist()) - covered)
            order.remove(best)
            if len(covered) + c > cap or len(set(cov_att[best].tolist()) - att_cov) == 0:
                continue
            chosen.append(best); covered |= set(nb[best].tolist()); att_cov |= set(cov_att[best].tolist())
        self.R = Xa[chosen]
        return self

    def predict(self, X, chunk=20000):
        out = np.zeros(len(X), bool)
        if len(self.R) == 0:
            return out
        for s in range(0, len(X), chunk):
            out[s:s + chunk] = B.over_rel(self.R, X[s:s + chunk], self.feats, self.prof).any(0)
        return out


def _model(kind, fl, prof, seed, n_trees=10, depth=8):
    if kind == 'rf':
        return L.make_forest(n_trees, depth, seed)
    if kind == 'mrf':
        return L.make_forest(n_trees, depth, seed, [L.PROFILES[prof][f] for f in fl])
    if kind == 'gb':
        return L.MonoBoost(fl, prof, n_trees, depth, seed, constrained=False)
    if kind == 'mgb':
        return L.MonoBoost(fl, prof, n_trees, depth, seed, constrained=True)
    raise ValueError(kind)


def _score(m, X):
    return m.score(X) if isinstance(m, L.MonoBoost) else m.predict_proba(X)[:, 1]


def _trees_thr(m, thr):
    if isinstance(m, L.MonoBoost):
        return m.trees(), m.mean_threshold(thr)
    return [L.leaf_boxes(e) for e in m.estimators_], thr


def run_dataset(df, site, out_csv, profiles=('strict', 'trusted'), seeds=(0, 1, 2, 3, 4),
                kinds=('time', 'random'), nsamp=400, n_trees=10, depth=8):
    y = df['Label'].to_numpy().astype(int); fam = df['Attack'].astype(str).to_numpy(); n = len(y)
    cols = sorted(set(L.FLOW_ALL + B.CNT4)); Xall = df[cols].to_numpy(np.float64)
    ci = {c: i for i, c in enumerate(cols)}
    new = not os.path.exists(out_csv)
    with open(out_csv, 'a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        done = set()
        if not new:
            with open(out_csv) as fr:
                for row in csv.DictReader(fr):
                    done.add((row['dataset'], row['profile'], row['split'], int(row['seed']), row['method']))
        for prof in profiles:
            for kind in kinds:
                for seed in seeds:
                    if all((site, prof, kind, seed, mm) in done for mm in table(prof)):
                        continue
                    t0 = time.time()
                    rng = np.random.default_rng(seed)
                    tr, va, te = R._splits(n, kind, rng)
                    b, a = tr[y[tr] == 0], tr[y[tr] == 1]
                    trs = np.concatenate([rng.choice(b, min(200_000, len(b)), replace=False),
                                          rng.choice(a, min(200_000, len(a)), replace=False)])
                    te_att = te[y[te] == 1]
                    samp = rng.choice(te_att, min(nsamp, len(te_att)), replace=False)
                    fams = list(np.unique(fam[te_att]))
                    arng = np.random.default_rng(10_000 + seed)
                    for meth, (fl, kindm, adv) in table(prof).items():
                        if (site, prof, kind, seed, meth) in done:
                            continue
                        X = Xall[:, [ci[f] for f in fl]]
                        Xtr, ytr = X[trs], y[trs]
                        if kindm == 'cthr':
                            # alarm iff any counter reaches its threshold; thresholds = one common quantile of the
                            # benign values, set by bisection to 1 % false alarms (validation, then test)
                            def fit_q(Xb):
                                lo_, hi_ = 0.9, 1.0
                                for _ in range(30):
                                    q = (lo_ + hi_) / 2; th = np.quantile(Xb, q, axis=0)
                                    fa = np.mean(np.any(Xb > th, axis=1))
                                    lo_, hi_ = (q, hi_) if fa > 0.01 else (lo_, q)
                                return np.quantile(Xb, hi_, axis=0)
                            th = fit_q(X[va[y[va] == 0]]); th2 = fit_q(X[te[y[te] == 0]])
                            det = np.any(X[te] > th, axis=1); det2 = np.any(X[te] > th2, axis=1)
                            dv = np.any(X[va] > th, axis=1)
                            tpr, fpr = float(det[y[te] == 1].mean()), float(det[y[te] == 0].mean())
                            tpr2 = float(det2[y[te] == 1].mean())
                            famd = {f: round(float(det[(y[te] == 1) & (fam[te] == f)].mean()), 3) for f in fams}
                            w.writerow(dict(dataset=site, profile=prof, split=kind, seed=seed, method=meth,
                                            detection_rate=round(tpr, 4), false_alarm_rate=round(fpr, 5),
                                            certified_medium=1.0, certified_unlimited=1.0, undecided=0,
                                            robust=round(tpr, 4), robust_medium=round(tpr, 4), det_at_testfa=round(tpr2, 4),
                                            robust_at_testfa=round(tpr2, 4), val_detection_rate=round(float(dv[y[va] == 1].mean()), 4),
                                            n_test_attacks=int((y[te] == 1).sum()), n_test_benign=int((y[te] == 0).sum()),
                                            n_verified=0, leaves=len(fl), thresholds=len(fl), n_features=len(fl),
                                            per_family_detection=json.dumps(famd)))
                            fh.flush(); continue
                        if kindm == 'rules':
                            va_b = va[y[va] == 0]
                            vb = arng.choice(va_b, min(20_000, len(va_b)), replace=False)
                            ca = arng.choice(np.where(ytr == 1)[0], min(3000, int((ytr == 1).sum())), replace=False)
                            m = Rules(fl, prof).fit(Xtr[ca], X[vb])
                            det = m.predict(X[te]); dv = m.predict(X[va])
                            tb = te[y[te] == 0]; tbs = arng.choice(tb, min(20_000, len(tb)), replace=False)
                            m2 = Rules(fl, prof).fit(Xtr[ca], X[tbs]); det2 = m2.predict(X[te])
                            tpr2 = float(det2[y[te] == 1].mean())
                            tpr, fpr = float(det[y[te] == 1].mean()), float(det[y[te] == 0].mean())
                            famd = {f: round(float(det[(y[te] == 1) & (fam[te] == f)].mean()), 3) for f in fams}
                            w.writerow(dict(dataset=site, profile=prof, split=kind, seed=seed, method=meth,
                                            detection_rate=round(tpr, 4), false_alarm_rate=round(fpr, 5),
                                            certified_medium=1.0, certified_unlimited=1.0, undecided=0,
                                            robust=round(tpr, 4), robust_medium=round(tpr, 4), det_at_testfa=round(tpr2, 4),
                                            robust_at_testfa=round(tpr2, 4), val_detection_rate=round(float(dv[y[va] == 1].mean()), 4),
                                            n_test_attacks=int((y[te] == 1).sum()), n_test_benign=int((y[te] == 0).sum()),
                                            n_verified=0, leaves=len(m.R), thresholds=len(m.R) * len(fl),
                                            n_features=len(fl), per_family_detection=json.dumps(famd)))
                            fh.flush(); continue
                        if adv == 'adv':
                            att = np.where(ytr == 1)[0]
                            pick = arng.choice(att, min(50_000, len(att)), replace=False)
                            Xtr = np.vstack([Xtr, L.sample_sender_p(Xtr[pick], fl, arng, prof)])
                            ytr = np.concatenate([ytr, np.ones(len(pick), int)])
                        m = _model(kindm, fl, prof, seed, n_trees, depth).fit(Xtr, ytr)
                        if adv == 'worst':
                            for _rnd in range(2):
                                sv = _score(m, X[va]); thr0 = float(np.quantile(sv[y[va] == 0], 0.99))
                                trees, mt = _trees_thr(m, thr0)
                                att = np.where(ytr == 1)[0]
                                pick = arng.choice(att, min(1000, len(att)), replace=False)
                                wit = []
                                for i in pick:
                                    lo, hi = L.sender_box_p(Xtr[i], fl, 'unlimited', prof)
                                    hi = np.minimum(hi, np.maximum(Xtr[i] * 1e3, 1e6))   # finite witness
                                    c, wv = L.certify(trees, lo, hi, mt, budget=20_000, return_witness=True)
                                    if c is False and wv is not None:
                                        wit.append(wv)
                                if not wit:
                                    break
                                Xtr = np.vstack([Xtr, np.array(wit)]); ytr = np.concatenate([ytr, np.ones(len(wit), int)])
                                m = _model(kindm, fl, prof, seed, n_trees, depth).fit(Xtr, ytr)
                        sv, st = _score(m, X[va]), _score(m, X[te])
                        thr = float(np.quantile(sv[y[va] == 0], 0.99))
                        thr2 = float(np.quantile(st[y[te] == 0], 0.99))
                        trees, mt = _trees_thr(m, thr)
                        _, mt2 = _trees_thr(m, thr2)
                        det = st > thr + L.EPS; det2 = st > thr2 + L.EPS
                        vtpr = float((sv[y[va] == 1] > thr + L.EPS).mean())
                        tpr, fpr = float(det[y[te] == 1].mean()), float(det[y[te] == 0].mean())
                        tpr2 = float(det2[y[te] == 1].mean())
                        cm, cu, cu2, und, nv = [], [], [], 0, 0
                        for i in samp:
                            x = X[i]
                            s_x = L.forest_score(trees, x)
                            if s_x > mt + L.EPS:
                                nv += 1
                                lo, hi = L.sender_box_p(x, fl, 'medium', prof); cm.append(bool(L.certify(trees, lo, hi, mt)))
                                lo, hi = L.sender_box_p(x, fl, 'unlimited', prof); c = L.certify(trees, lo, hi, mt)
                                und += c is None; cu.append(bool(c))
                            if s_x > mt2 + L.EPS:
                                lo, hi = L.sender_box_p(x, fl, 'unlimited', prof); cu2.append(bool(L.certify(trees, lo, hi, mt2)))
                        f = lambda v: float(np.mean(v)) if v else float('nan')
                        cmv, cuv, cu2v = f(cm), f(cu), f(cu2)
                        rob = tpr * cuv if cu else tpr
                        robm = tpr * cmv if cm else tpr
                        rob2 = tpr2 * cu2v if cu2 else tpr2
                        leaves, nthr = L.resources(trees)
                        famd = {fm: round(float(det[(y[te] == 1) & (fam[te] == fm)].mean()), 3) for fm in fams}
                        w.writerow(dict(dataset=site, profile=prof, split=kind, seed=seed, method=meth,
                                        detection_rate=round(tpr, 4), false_alarm_rate=round(fpr, 5),
                                        certified_medium=round(cmv, 4), certified_unlimited=round(cuv, 4), undecided=und,
                                        robust=round(rob, 4), robust_medium=round(robm, 4), det_at_testfa=round(tpr2, 4),
                                        robust_at_testfa=round(rob2, 4), val_detection_rate=round(vtpr, 4),
                                        n_test_attacks=int((y[te] == 1).sum()), n_test_benign=int((y[te] == 0).sum()),
                                        n_verified=nv, leaves=leaves, thresholds=sum(nthr), n_features=len(fl),
                                        per_family_detection=json.dumps(famd)))
                        fh.flush()
                        print(f'{site} {prof:13s} {kind:6s} s{seed} {meth:40s} det {tpr:.3f} FA {fpr:.4f} '
                              f'rob {rob:.3f} rob@testFA {rob2:.3f} und {und}', flush=True)
                    print(f'  [{time.time() - t0:.0f}s]', flush=True)
    del Xall
