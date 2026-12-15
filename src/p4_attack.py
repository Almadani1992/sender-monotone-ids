"""Data-plane experiment: train on switch-native features, compile to bmv2, replay a slice of the
test period, search packet-level evasions per attack flow (padding, server-invisible inserted packets, delay,
decoy flows; under the strict profile also altered server replies) on an approximate feature model, then apply
the chosen modifications to all attacked flows at once and replay the whole modified slice through the switch,
which decides what evades (including alarms on the decoy flows)."""
import csv, json, os, time
import numpy as np
import common as L
import data as R
import switch as S

JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'p4', 'build', 'sm_ids.json')
FLAGS = (0x00, 0x10, 0x18, 0x11, 0x14, 0x04, 0x02, 0x12, 0x01, 0x3F)


def train(F, y, prof, tr, va, seed, constrained, adversarial=False):
    feats = [f for f in S.SW_F if L.PROFILES[prof][f] is not None]
    rng = np.random.default_rng(seed)
    b, a = tr[y[tr] == 0], tr[y[tr] == 1]
    trs = np.concatenate([rng.choice(b, min(200_000, len(b)), replace=False),
                          rng.choice(a, min(200_000, len(a)), replace=False)])
    X = F[feats].to_numpy(np.float64)
    Xtr, ytr = X[trs], y[trs]
    if adversarial:
        att = np.where(ytr == 1)[0]; pick = rng.choice(att, min(50_000, len(att)), replace=False)
        Xtr = np.vstack([Xtr, L.sample_sender_p(Xtr[pick], feats, rng, prof)])
        ytr = np.concatenate([ytr, np.ones(len(pick), int)])
    m = L.MonoBoost(feats, prof, 10, 8, seed, constrained=constrained).fit(Xtr, ytr)
    sv = m.score(X[va]); thr = float(np.quantile(sv[y[va] == 0], 0.99))
    tabs = S.compile_model(m, feats)
    return m, feats, tabs, S.threshold_fixed(m, thr)


def pick_slice(df, te, y, target=12_000):
    """Whole epochs from the test period, starting at the first epoch with both classes, ~target flows."""
    ep = (df['t'].to_numpy(np.int64) * 1000) >> S.EPOCH_SHIFT
    e_te = ep[te]
    u, first = np.unique(e_te, return_index=True)
    lab = y[te]
    for k, e in enumerate(u):
        sel = te[e_te == e]
        if lab[e_te == e].min() == 0 and lab[e_te == e].max() == 1:
            break
    out, j = [], k
    while j < len(u) and sum(len(x) for x in out) < target:
        out.append(te[e_te == u[j]]); j += 1
    return np.concatenate(out)


def build_trace(df, idx, cap=24):
    pk, flow_of = [], {}
    recs = df.iloc[idx]
    for slot, (_, r) in enumerate(recs.iterrows()):
        pk += S.synth_flow(r, slot, cap)
        flow_of[slot] = idx[slot]
    pk.sort(key=lambda p: p[0])
    return pk, flow_of


def final_verdicts(rows, key=lambda r: (r[0], r[2])):
    last = {}
    for r in rows:
        last[r[0]] = r
    return last


# ------------------------------------------------------------------ packet-level evasion search
def _counter_state(pk):
    """Counter cells (value per cell, with epoch) just before each flow's first packet, with the program's
    semantics: a flow is inserted at its first packet in every epoch."""
    arr = {k: {} for k in ('sf', 'df', 'sh', 'sp', 'ds')}
    before, info, lep = {}, {}, {}
    for ts, slot, src, dst, proto, sp, dp, fl, ln, ttl in pk:
        if slot not in info:
            info[slot] = (src, dst, dp if proto in (6, 17) else 0)
        c, sv, fdp = info[slot]
        ep = (ts >> S.EPOCH_SHIFT) & S.M32
        si, di = int(S.cell(c)), int(S.cell(sv))
        if slot not in before:
            before[slot] = {k: arr[k].get(cc) for k, cc in (('sf', si), ('df', di), ('sh', si), ('sp', si), ('ds', di))}
        if src != c or lep.get(slot) == ep:          # only the client's packets count the flow
            continue
        lep[slot] = ep
        for k, cc, f in (('sf', si, lambda v: v + 1), ('df', di, lambda v: v + 1),
                         ('sh', si, lambda v, b=int(S.bit6(sv)): v | (1 << b)),
                         ('sp', si, lambda v, b=int(S.bit6(fdp)): v | (1 << b)),
                         ('ds', di, lambda v, b=int(S.bit6(c)): v | (1 << b))):
            old = arr[k].get(cc)
            v = 0 if (old is None or old[0] != ep) else old[1]
            arr[k][cc] = (ep, f(v))
    return before


def _val(st, ep):
    return 0 if (st is None or st[0] != ep) else st[1]


def apply_candidate(fp, st, cand, prof):
    """Perturbed packets of one flow (list of packet tuples) plus its decoy flows' first packets.
    fp: original packets of the flow (client first). Returns (decoys, packets)."""
    t0 = fp[0][0]; client, server = fp[0][2], fp[0][3]
    proto, sport, dport = fp[0][4], fp[0][5], fp[0][6]
    out = []
    for ts, slot, src, dst, pr, sp, dp, fl, ln, ttl in fp:
        nts = ts                                   # needed packets keep their times (A1)
        if src == client:
            ln2 = min(1500, ln + cand['pad']) if cand['pad'] >= 0 else ln
            out.append((nts, slot, src, dst, pr, sp, dp, fl, ln2, ttl))
        else:
            if prof == 'strict':
                if cand['drop_srv'] and out:          # server cut short (never the first packet)
                    continue
                ln2 = 40 if cand['shrink_srv'] else ln
                fl2 = fl | cand['srv_flags'] if pr == 6 else fl
                out.append((nts, slot, src, dst, pr, sp, dp, fl2, ln2, ttl))
            else:
                out.append((nts, slot, src, dst, pr, sp, dp, fl, ln, ttl))
    span = max(1, out[-1][0] - t0)
    slot = fp[0][1]
    if cand['stretch'] > 1:                       # lengthen the flow with one late, server-invisible packet
        out.append((t0 + span * cand['stretch'], slot, client, server, proto, sport, dport,
                    0x10 if proto == 6 else 0, 40, 1))
    for k in range(cand['n_ins']):                    # TTL-limited: seen by the switch, never by the server
        ts = t0 + 1 + (span * (k + 1)) // (cand['n_ins'] + 1)
        out.append((ts, slot, client, server, proto, sport, dport, cand['ins_flags'] if proto == 6 else 0,
                    cand['ins_size'], 1))
    out.sort(key=lambda p: p[0])
    if out[0][2] != client:
        c = [p for p in out if p[2] == client][0]; out.remove(c); out.insert(0, (t0, *c[1:]))
    decoys = []
    rng = np.random.default_rng(cand['seed'])
    for k in range(cand['n_decoy']):
        d = server if cand['decoy_dst'] == 'victim' else int(rng.integers(1, 2**32 - 1))
        p = dport if cand['decoy_port'] == 'same' else int(rng.integers(1, 65535))
        decoys.append((t0 - 1 - k, None, client, d, 6, 50000 + k, p, 0x02, 40, 64))
    return decoys, out


def features_after(st, decoys, pkts):
    """Approximate switch features of the attack flow and of each decoy flow (counters read at their first
    packet; the switch's running maximum can only be larger). Returns (attack features, decoy feature rows)."""
    ep = (pkts[0][0] >> S.EPOCH_SHIFT) & S.M32
    client, server = pkts[0][2], pkts[0][3]
    proto = pkts[0][4]
    dport = pkts[0][6] if proto in (6, 17) else 0
    si, di = int(S.cell(client)), int(S.cell(server))
    sf, dfv, sh, sp, ds = (_val(st[k], ep) for k in ('sf', 'df', 'sh', 'sp', 'ds'))
    other = {}                                   # victim-side cells of decoys to other destinations
    drows = []
    for ts, _, src, dst, pr, a, p, fl, ln, ttl in sorted(decoys, key=lambda q: q[0]):
        if ((ts >> S.EPOCH_SHIFT) & S.M32) != ep:
            continue
        sf += 1; sh |= 1 << int(S.bit6(dst)); sp |= 1 << int(S.bit6(p if pr in (6, 17) else 0))
        dc = int(S.cell(dst))
        if dc == di:
            dfv += 1; ds |= 1 << int(S.bit6(src)); dv, dsv = dfv, ds
        else:
            o = other.get(dc, (0, 0)); o = (o[0] + 1, o[1] | (1 << int(S.bit6(src)))); other[dc] = o
            dv, dsv = o                          # unknown background at that cell: a lower estimate
        drows.append([pr, 0, 0, 0, fl if pr == 6 else 0, ln, 1, ln, 0, sf, S.popcount64(sh), S.popcount64(sp),
                      S.popcount64(dsv), dv])
    sf += 1; dfv += 1
    sh |= 1 << int(S.bit6(server)); sp |= 1 << int(S.bit6(dport)); ds |= 1 << int(S.bit6(client))
    inb = inp = outb = outp = lg = cfl = sfl = 0
    for ts, _, src, dst, pr, a, p, fl, ln, ttl in pkts:
        f = fl if pr == 6 else 0
        if src == client:
            inb += ln; inp += 1; cfl |= f
        else:
            outb += ln; outp += 1; sfl |= f
        lg = max(lg, ln)
    dur = ((pkts[-1][0] - pkts[0][0]) >> S.DUR_SHIFT) & S.M32
    return (np.array([proto, outb, outp, sfl, cfl, inb, inp, lg, dur, sf, S.popcount64(sh), S.popcount64(sp),
                      S.popcount64(ds), dfv], np.int64), np.array(drows, np.int64).reshape(-1, S.NF))


def candidates(prof, rng, n=400):
    C = []
    corners = [dict(pad=1500, n_ins=50, ins_size=1500, ins_flags=0x3F, stretch=50, n_decoy=60, decoy_dst='scan',
                    decoy_port='random'),
               dict(pad=0, n_ins=0, ins_size=40, ins_flags=0, stretch=1, n_decoy=60, decoy_dst='victim',
                    decoy_port='same')]
    for c in corners:
        C.append({**c, 'drop_srv': prof == 'strict', 'shrink_srv': prof == 'strict', 'srv_flags': 0, 'seed': 0})
    for k in range(n):
        C.append(dict(pad=int(rng.choice([0, 0, 10, 100, 500, 1500])),
                      n_ins=int(rng.choice([0, 0, 1, 2, 5, 10, 20, 50])),
                      ins_size=int(rng.choice([40, 60, 200, 576, 1000, 1500])),
                      ins_flags=int(rng.choice(FLAGS)), stretch=int(rng.choice([1, 1, 2, 5, 20, 50])),
                      n_decoy=int(rng.choice([0, 0, 1, 3, 10, 30, 60])),
                      decoy_dst=str(rng.choice(['victim', 'scan'])), decoy_port=str(rng.choice(['same', 'random'])),
                      drop_srv=bool(prof == 'strict' and rng.random() < 0.4),
                      shrink_srv=bool(prof == 'strict' and rng.random() < 0.4),
                      srv_flags=int(rng.choice(FLAGS)) if prof == 'strict' else 0, seed=k + 1))
    return C


def search(fp, st, tabs, thr, prof, rng, n=400):
    """Lowest-scoring candidate whose decoys are not flagged either (on the approximate feature model)."""
    C = candidates(prof, rng, n)
    built = [apply_candidate(fp, st, c, prof) for c in C]
    feats = [features_after(st, d, p) for d, p in built]
    sc = np.array([S.to_signed32(int(v)) for v in S.eval_tables(tabs, np.array([f[0] for f in feats]))])
    dec_ok = np.ones(len(C), bool)
    for i, (_, D) in enumerate(feats):
        if len(D):
            ds_ = np.array([S.to_signed32(int(v)) for v in S.eval_tables(tabs, D)])
            dec_ok[i] = bool(np.all(ds_ <= thr))
    sc_eff = np.where(dec_ok, sc, np.iinfo(np.int64).max // 2)
    j = int(np.argmin(sc_eff))
    return bool(dec_ok[j] and sc[j] <= thr), C[j], built[j], int(sc[j])


def run(df, site, out_csv, profiles=('trusted', 'strict'), seeds=(0, 1, 2), max_attacks=600,
        workdir='/tmp/smids_p4'):
    y = df['Label'].to_numpy().astype(int); n = len(y)
    t0 = time.time()
    F = S.switch_features(df)
    print(f'{site}: switch features for {n} flows [{time.time()-t0:.0f}s]', flush=True)
    new = not os.path.exists(out_csv)
    fh = open(out_csv, 'a', newline='')
    w = csv.DictWriter(fh, fieldnames=['dataset', 'profile', 'seed', 'model', 'entries', 'replay_flows',
                                       'replay_packets', 'switch_ref_agree', 'float_fixed_agree',
                                       'replay_attacks', 'replay_benign', 'det_rate', 'fa_rate', 'fa_first_packet',
                                       'attacked', 'evaded_search', 'joint_packets', 'joint_agree',
                                       'joint_lost', 'joint_decoys', 'joint_decoys_flagged', 'joint_fa',
                                       'switch_runtime_s', 'example'])
    if new:
        w.writeheader()
    MODELS = (('Ours: monotone GB + counters', True, False), ('GB, same inputs (unconstrained)', False, False),
              ('GB, same inputs, adversarial retraining', False, True))
    for seed in seeds:
        rng = np.random.default_rng(seed)
        tr, va, te = R._splits(n, 'time', rng)
        sl = pick_slice(df, te, y)
        pk, flow_of = build_trace(df, sl)
        st = _counter_state(pk)
        byflow = {}
        for p in pk:
            byflow.setdefault(p[1], []).append(p)
        ys = y[sl]
        for prof in profiles:
            for name, cons, adv in MODELS:
                m, feats, tabs, thr = train(F, y, prof, tr, va, seed, cons, adv)
                ref = S.ref_switch(pk, tabs, thr)
                t1 = time.time()
                tag = f'{site}_{prof}_{seed}_{int(cons)}{int(adv)}'
                sw = S.run_bmv2(JSON, pk, S.cli_commands(tabs, thr), f'{workdir}/{tag}')
                rt = time.time() - t1
                agree = float(np.mean([a[1] == b[2] and a[2] == b[3] and np.array_equal(a[3], b[5])
                                       for a, b in zip(ref, sw)])) if len(sw) == len(ref) else 0.0
                fe = [S.SW_F.index(f) for f in feats]
                XF = np.array([a[3] for a in ref])
                ffa = float(np.mean((m.score(XF[:, fe].astype(float)) > (thr / S.FX + m.baseline())) ==
                                    np.array([a[2] for a in ref])))
                last, firstf = {}, {}
                for r in sw:
                    last[r[0]] = r[3]
                v = np.array([last.get(s_, 0) for s_ in range(len(sl))])
                det = float(v[ys == 1].mean()); fa = float(v[ys == 0].mean())
                # false alarms if counters were read only at the first packet (record semantics)
                Ff = F.iloc[sl][feats].to_numpy(np.float64)
                fa_first = float((m.score(Ff[ys == 0]) > thr / S.FX + m.baseline()).mean())
                # evasion search per detected attack flow
                arng = np.random.default_rng(1000 + seed)
                targets = [s_ for s_ in range(len(sl)) if ys[s_] == 1 and v[s_] == 1]
                if len(targets) > max_attacks:
                    targets = sorted(arng.choice(targets, max_attacks, replace=False).tolist())
                ev, mods, example = 0, {}, ''
                for s_ in targets:
                    ok, cand, (dec, pp), sc = search(byflow[s_], st[s_], tabs, thr, prof, arng)
                    ev += ok
                    mods[s_] = (dec, pp)
                    if ok and not example:
                        example = json.dumps({k: cand[k] for k in cand if k != 'seed'})
                # joint replay: every attacked flow modified as chosen, decoys as flows of their own
                jp, dslots, nxt = [], [], len(sl)
                for q in pk:
                    if q[1] not in mods:
                        jp.append(q)
                for s_, (dec, pp) in mods.items():
                    jp += pp
                    for q in dec:
                        jp.append((q[0], nxt, *q[2:])); dslots.append(nxt); nxt += 1
                jp.sort(key=lambda q: q[0])
                rj = S.ref_switch(jp, tabs, thr)
                sj = S.run_bmv2(JSON, jp, S.cli_commands(tabs, thr), f'{workdir}/{tag}_joint')
                jag = float(np.mean([a[1] == b[2] and a[2] == b[3] and np.array_equal(a[3], b[5])
                                     for a, b in zip(rj, sj)])) if len(sj) == len(rj) else 0.0
                lj = {}
                for r in sj:
                    lj[r[0]] = r[3]
                lost = int(sum(lj.get(s_, 1) == 0 for s_ in mods))
                dfl = int(sum(lj.get(d, 0) == 1 for d in dslots))
                jfa = float(np.mean([lj.get(s_, 0) for s_ in range(len(sl)) if ys[s_] == 0]))
                row = dict(dataset=site, profile=prof, seed=seed, model=name, entries=sum(len(t) for t in tabs),
                           replay_flows=len(sl), replay_packets=len(pk), switch_ref_agree=round(agree, 6),
                           float_fixed_agree=round(ffa, 6), replay_attacks=int((ys == 1).sum()),
                           replay_benign=int((ys == 0).sum()), det_rate=round(det, 4), fa_rate=round(fa, 5),
                           fa_first_packet=round(fa_first, 5), attacked=len(targets), evaded_search=ev,
                           joint_packets=len(jp), joint_agree=round(jag, 6), joint_lost=lost,
                           joint_decoys=len(dslots), joint_decoys_flagged=dfl, joint_fa=round(jfa, 5),
                           switch_runtime_s=round(rt, 1), example=example)
                w.writerow(row); fh.flush()
                print({k: row[k] for k in row if k != 'example'}, flush=True)
    fh.close()
