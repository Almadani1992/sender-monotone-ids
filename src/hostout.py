"""Shortcut check: leave-attacker-host-out. The attack flows of each of the largest attacker source addresses are
held out in turn (test), the attacks of the other sources and 60 % of the benign flows (time order) train the model,
10 % of the benign flows set the threshold (1 % false alarms) and the last 30 % are the test benign flows."""
import csv, os
import numpy as np
import common as L
import bounds as B


def host_summary(df, site):
    y = df['Label'].to_numpy().astype(int); src = df['src'].to_numpy()
    s, c = np.unique(src[y == 1], return_counts=True)
    o = np.argsort(-c)
    return dict(dataset=site, attack_sources=len(s), top1_share=round(c[o[0]] / c.sum(), 3),
                top5_share=round(c[o[:5]].sum() / c.sum(), 3), benign_sources=len(np.unique(src[y == 0])))


def run(df, site, out_csv, profiles=('strict', 'trusted'), max_hosts=6, min_share=0.01, seed=0):
    y = df['Label'].to_numpy().astype(int); src = df['src'].to_numpy(); n = len(y)
    ben = np.where(y == 0)[0]; nb = len(ben)
    b_tr, b_va, b_te = ben[:int(.6 * nb)], ben[int(.6 * nb):int(.7 * nb)], ben[int(.7 * nb):]
    att = np.where(y == 1)[0]
    s, c = np.unique(src[att], return_counts=True)
    o = np.argsort(-c); hosts = [h for h, k in zip(s[o], c[o]) if k / c.sum() >= min_share][:max_hosts]
    new = not os.path.exists(out_csv)
    fh = open(out_csv, 'a', newline='')
    w = csv.DictWriter(fh, fieldnames=['dataset', 'profile', 'host_rank', 'host_share', 'method', 'detection_at_1pct'])
    if new:
        w.writeheader()
    rng = np.random.default_rng(seed)
    for prof in profiles:
        ours = B.inputs(prof); noc = [f for f in ours if f not in B.CNT4]
        for r, h in enumerate(hosts):
            te_a = att[src[att] == h]; tr_a = att[src[att] != h]
            if len(tr_a) == 0:
                continue
            tr = np.concatenate([rng.choice(b_tr, min(200_000, len(b_tr)), replace=False),
                                 rng.choice(tr_a, min(200_000, len(tr_a)), replace=False)])
            for name, fl, cons in (('Ours: monotone GB + counters', ours, True), ('Monotone GB, no counters', noc, True),
                                   ('GB, same inputs as ours', ours, False)):
                X = df[fl].to_numpy(np.float64)
                m = L.MonoBoost(fl, prof, 10, 8, seed, constrained=cons).fit(X[tr], y[tr])
                thr = float(np.quantile(m.score(X[b_va]), 0.99))
                det = float((m.score(X[te_a]) > thr + L.EPS).mean())
                w.writerow(dict(dataset=site, profile=prof, host_rank=r + 1, host_share=round(len(te_a) / len(att), 3),
                                method=name, detection_at_1pct=round(det, 4)))
                fh.flush()
                print(site, prof, r + 1, name, round(det, 3), flush=True)
    fh.close()
