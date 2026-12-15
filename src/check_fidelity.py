import os, sys, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import switch as S, common as L
rng = np.random.default_rng(1)
n = 3000
df = pd.DataFrame({'t': np.sort(rng.integers(0, 200_000, n)), 'src': rng.choice([0xC0A80001+i for i in range(30)], n),
                   'dst': rng.choice([0x0A000001+i for i in range(200)], n), 'L4_DST_PORT': rng.choice([80,443,22,53,8080,1883], n),
                   'PROTOCOL': rng.choice([6,17,1], n, p=[.7,.25,.05]).astype(float)})
df['IN_PKTS'] = rng.integers(1, 40, n).astype(float); df['OUT_PKTS'] = rng.integers(0, 40, n).astype(float)
df['IN_BYTES'] = df.IN_PKTS * rng.integers(40, 1400, n); df['OUT_BYTES'] = df.OUT_PKTS * rng.integers(40, 1400, n)
df['CLIENT_TCP_FLAGS'] = rng.integers(0, 32, n).astype(float); df['SERVER_TCP_FLAGS'] = rng.integers(0, 32, n).astype(float)
df['LONGEST_FLOW_PKT'] = rng.integers(40, 1500, n).astype(float); df['FLOW_DURATION_MILLISECONDS'] = rng.integers(0, 5000, n).astype(float)
df['Label'] = (rng.random(n) < 0.4).astype(int)
F = S.switch_features(df); FC = F[S.SW_F[9:]].to_numpy().astype(int)
for prof in sys.argv[1:]:
    feats = [f for f in S.SW_F if L.PROFILES[prof][f] is not None]
    m = L.MonoBoost(feats, prof, 10, 8, 0).fit(F[feats].to_numpy(), df.Label.to_numpy())
    tabs = S.compile_model(m, feats); thr = S.threshold_fixed(m, 0.0)
    pk = []
    for i, r in df.iterrows(): pk += S.synth_flow(r, i)
    pk.sort(key=lambda p: p[0])
    t0=time.time(); ref = S.ref_switch(pk, tabs, thr); t1=time.time()
    sw = S.run_bmv2(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'p4', 'build', 'sm_ids.json'), pk, S.cli_commands(tabs, thr), '/tmp/p4t_'+prof)
    t2=time.time()
    print(prof, len(pk), 'pkts', 'ref', round(t1-t0,1),'s', 'bmv2', round(t2-t1,1),'s', len(sw), 'out', flush=True)
    print(' score agree', sum(a[1]==b[2] for a,b in zip(ref, sw)), 'features agree', sum(np.array_equal(a[3], b[5]) for a,b in zip(ref, sw)),
          'alarm agree', sum(a[2]==b[3] for a,b in zip(ref,sw)), 'alarms', sum(a[2] for a in ref), flush=True)
    firsts = {b[0]: b[5] for b in sw if b[4]==1}
    print(' counters match flow-record switch features:', np.mean([np.array_equal(firsts[i][9:], FC[i]) for i in range(n)]))
    Xf = np.array([a[3] for a in ref]); fe = [S.SW_F.index(f) for f in feats]
    print(' float vs fixed decision agreement', np.mean((m.score(Xf[:, fe].astype(float)) > 0.0) == np.array([a[2] for a in ref])), flush=True)
