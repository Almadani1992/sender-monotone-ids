"""Tables, statistics and number macros of the paper from the per-run results.
Usage: python make_tables.py [results_dir]  (default: ../results); LaTeX output goes to results_dir/tex.
Primary comparisons use robust detection at 1 % false alarms on the test benign flows (matched false alarms)."""
import json, os
import numpy as np
import pandas as pd
from scipy import stats

import sys
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
OUT = os.path.join(RES, 'tex')
os.makedirs(OUT, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
d = pd.read_csv(os.path.join(RES, 'runs.csv'))
for c in ('robust_at_testfa', 'det_at_testfa', 'certified_medium', 'certified_unlimited'):
    d[c] = pd.to_numeric(d[c], errors='coerce')
b = pd.read_csv(os.path.join(RES, 'bounds.csv')) if os.path.exists(os.path.join(RES, 'bounds.csv')) else None
try:
    p4 = pd.read_csv(os.path.join(RES, 'p4_runs.csv'))
    p4 = p4 if len(p4) else None
except Exception:
    p4 = None
DS = ['UNSW-NB15', 'BoT-IoT', 'ToN-IoT']; SP = ['time', 'random']; PR = ['strict', 'trusted']
PLAB = {'trusted': 'Server replies trusted', 'strict': 'Server replies not trusted'}
OURS = 'Ours: monotone GB + counters'
NOCNT = 'Monotone GB, per-flow (Abbasi et al.)'
METH = ['RF + counters', 'GB + counters', 'RF, adversarial retraining', 'GB, adversarial retraining',
        'GB, worst-case retraining', 'GB, our inputs (unconstrained)', 'Feature-drop', NOCNT,
        'Monotone RF + counters', 'Dominance rules', 'Counter thresholds', OURS]
SHOW = {'GB, our inputs (unconstrained)': 'GB, same inputs as ours', NOCNT: 'Monotone GB, no counters',
        'RF, adversarial retraining': 'RF, adv.\\ retraining', 'GB, adversarial retraining': 'GB, adv.\\ retraining',
        'GB, worst-case retraining': 'GB, worst-case retraining', OURS: '\\textbf{Ours}: monotone GB + counters'}
N = {}


def cellv(p, ds, s, m, col='robust_at_testfa'):
    x = d[(d.profile == p) & (d.dataset == ds) & (d.split == s) & (d.method == m)].sort_values('seed')
    return pd.to_numeric(x[col], errors='coerce').to_numpy()


def ms(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0:
        return '--'
    return f'{100*x.mean():.1f}\\,$\\pm$\\,{100*x.std(ddof=1):.1f}' if len(x) > 1 else f'{100*x.mean():.1f}'


def m1(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return f'{100*x.mean():.1f}' if len(x) else '--'


def bnd(p, ds, s, col, inputs='flow + counters'):
    if b is None:
        return np.array([np.nan])
    x = b[(b.profile == p) & (b.dataset == ds) & (b.split == s) & (b.inputs == inputs)]
    return x[col].to_numpy(float)


def bms(x):
    x = np.asarray(x, float)
    return f'{100*x.mean():.1f}\\,$\\pm$\\,{100*x.std(ddof=1):.1f}' if len(x) > 1 else m1(x)


# ---------------------------------------------------------------- main table (matched test false alarms)
L = ['\\begin{table*}[t]', '\\centering',
     '\\caption{Robust detection (\\%) at matched false alarms: each detector\'s threshold is set to at most 1\\,\\% false alarms '
     'on the test benign flows, and a detection counts only if it is certified against the unlimited sender. Mean\\,$\\pm$\\,sd '
     'over five seeds; T: time-ordered, R: random split. Upper bound and in-sample oracle: any detector on our inputs '
     '(mean\\,$\\pm$\\,sd over three samples).}',
     '\\label{tab:main}', '\\scriptsize', '\\setlength{\\tabcolsep}{3pt}',
     '\\begin{tabular}{@{}l' + 'c' * 6 + '@{}}', '\\toprule',
     ' & \\multicolumn{2}{c}{UNSW-NB15} & \\multicolumn{2}{c}{BoT-IoT} & \\multicolumn{2}{c}{ToN-IoT}\\\\',
     '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}', 'Detector & T & R & T & R & T & R\\\\']
for p in PR:
    L += ['\\midrule', f'\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{PLAB[p]}}}}}\\\\']
    if b is not None:
        L.append('Upper bound, our inputs & ' + ' & '.join(bms(bnd(p, ds, s, 'union_upper')) for ds in DS for s in SP) + '\\\\')
        L.append('In-sample oracle, our inputs & ' + ' & '.join(bms(bnd(p, ds, s, 'oracle_lower')) for ds in DS for s in SP) + '\\\\')
        L.append('\\cmidrule(l){2-7}')
    for m in METH:
        L.append(SHOW.get(m, m) + ' & ' + ' & '.join(ms(cellv(p, ds, s, m)) for ds in DS for s in SP) + '\\\\')
L += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
open(f'{OUT}/tab_main.tex', 'w').write('\n'.join(L))

# ---------------------------------------------------------------- ours in detail (validation threshold, as deployed)
L = ['\\begin{table}[t]', '\\centering',
     '\\caption{Our detector at its validation threshold, as deployed (\\%, mean over five seeds): detection, test '
     'false alarms (FA) and robust detection; Matched: robust detection at 1\\,\\% test false alarms; Bound: upper bound.}',
     '\\label{tab:ours}', '\\footnotesize', '\\setlength{\\tabcolsep}{3pt}',
     '\\begin{tabular}{@{}llccccc@{}}', '\\toprule', 'Data & Split & Det. & FA & Robust & Matched & Bound\\\\']
for p in PR:
    L += ['\\midrule', f'\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{PLAB[p]}}}}}\\\\']
    for ds in DS:
        for s in SP:
            L.append(f"{ds if s == 'time' else ''} & {'T' if s == 'time' else 'R'} & {m1(cellv(p, ds, s, OURS, 'detection_rate'))}"
                     f" & {100*np.nanmean(cellv(p, ds, s, OURS, 'false_alarm_rate')):.2f} & {m1(cellv(p, ds, s, OURS, 'robust'))}"
                     f" & {m1(cellv(p, ds, s, OURS))} & {m1(bnd(p, ds, s, 'union_upper'))}\\\\")
L += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
open(f'{OUT}/tab_ours.tex', 'w').write('\n'.join(L))

# ---------------------------------------------------------------- paired gains per cell at matched false alarms
COMP = ['GB, adversarial retraining', 'GB, worst-case retraining', 'GB, our inputs (unconstrained)', NOCNT,
        'Monotone RF + counters', 'Dominance rules', 'Counter thresholds']
rows = []
L = ['\\begin{table*}[t]', '\\centering',
     '\\caption{Gain of our detector in robust detection at matched false alarms (points): mean paired difference over '
     'five seeds\\,$\\pm$\\,half-width of its 95\\,\\% $t$ interval, per dataset and split. Wins: cells whose interval '
     'lies above / below zero with a difference of at least 0.5 points.}', '\\label{tab:stats}', '\\scriptsize', '\\setlength{\\tabcolsep}{2.5pt}',
     '\\begin{tabular}{@{}ll' + 'c' * 7 + '@{}}', '\\toprule',
     ' & & \\multicolumn{2}{c}{UNSW-NB15} & \\multicolumn{2}{c}{BoT-IoT} & \\multicolumn{2}{c}{ToN-IoT} & \\\\',
     '\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}', 'Replies & vs. & T & R & T & R & T & R & Wins\\\\', '\\midrule']
for p in PR:
    for k, c in enumerate(COMP):
        cells, up, down, means = [], 0, 0, []
        for ds in DS:
            for s in SP:
                o, x = cellv(p, ds, s, OURS), cellv(p, ds, s, c)
                n = min(len(o), len(x)); dd = 100 * (o[:n] - x[:n]); dd = dd[~np.isnan(dd)]
                if len(dd) == 0:
                    cells.append('--'); continue
                mu = dd.mean(); means.append(mu)
                h = stats.t.ppf(0.975, len(dd) - 1) * dd.std(ddof=1) / np.sqrt(len(dd)) if len(dd) > 1 else 0.0
                up += ((mu - h) > 0) and mu >= 0.5; down += ((mu + h) < 0) and mu <= -0.5
                cells.append(f'{mu:+.1f}\\,$\\pm$\\,{h:.1f}' if h > 0 else f'{mu:+.1f}')
                rows.append(dict(profile=p, vs=c, dataset=ds, split=s, mean_gain=mu, half=h, n=len(dd)))
        lab = {'trusted': 'trusted', 'strict': 'not trusted'}[p] if k == 0 else ''
        L.append(f'{lab} & {SHOW.get(c, c)} & ' + ' & '.join(cells) + f' & {up}/{down}\\\\')
        tag = 'SH' if p == 'trusted' else 'ST'
        N[f'Gain{tag}{"abcdefg"[k]}'] = f'{np.mean(means):.1f}'
        N[f'Wins{tag}{"abcdefg"[k]}'] = f'{up}/{down}'
    if p == PR[0]:
        L.append('\\midrule')
L += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
open(f'{OUT}/tab_stats.tex', 'w').write('\n'.join(L))
pd.DataFrame(rows).to_csv(os.path.join(RES, 'cell_gains.csv'), index=False)

# ---------------------------------------------------------------- certification of baselines
L = ['\\begin{table}[t]', '\\centering',
     '\\caption{Share of detected attacks certified (\\%) at the validation threshold, against a bounded sender (pad '
     '50\\,\\%, five added packets, duration $\\times$3, counters $\\times$10) and an unlimited one; mean over datasets, '
     'splits and seeds.}', '\\label{tab:medium}', '\\footnotesize', '\\setlength{\\tabcolsep}{4pt}',
     '\\begin{tabular}{@{}lcccc@{}}', '\\toprule',
     ' & \\multicolumn{2}{c}{Not trusted} & \\multicolumn{2}{c}{Trusted}\\\\', '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}',
     'Detector & Bounded & Unlimited & Bounded & Unlimited\\\\', '\\midrule']
for m in METH[:7]:
    v = []
    for p in PR:
        x = d[(d.profile == p) & (d.method == m)]
        v += [m1(x.certified_medium), m1(x.certified_unlimited)]
    L.append(SHOW.get(m, m) + ' & ' + ' & '.join(v) + '\\\\')
L += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
open(f'{OUT}/tab_medium.tex', 'w').write('\n'.join(L))

# ---------------------------------------------------------------- footprint
L = ['\\begin{table}[t]', '\\centering', '\\caption{Model footprint (mean over runs): leaves (range-table entries) and '
     'distinct thresholds.}', '\\label{tab:footprint}', '\\footnotesize',
     '\\begin{tabular}{@{}lrr@{}}', '\\toprule', 'Detector & Leaves & Thresholds\\\\', '\\midrule']
for m in METH:
    if m == 'Counter thresholds':
        continue
    x = d[d.method == m]
    L.append(f'{SHOW.get(m, m)} & {x.leaves.mean():.0f} & {x.thresholds.mean():.0f}\\\\')
L += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
open(f'{OUT}/tab_footprint.tex', 'w').write('\n'.join(L))

# ---------------------------------------------------------------- per-family detection
fam = []
for p in PR:
    for ds in DS:
        for s in SP:
            for m in (OURS, NOCNT, 'Counter thresholds'):
                x = d[(d.profile == p) & (d.dataset == ds) & (d.split == s) & (d.method == m)]
                acc = {}
                for js in x.per_family_detection:
                    for k_, v_ in json.loads(js).items():
                        if v_ == v_:
                            acc.setdefault(k_, []).append(v_)
                for k_, v_ in acc.items():
                    fam.append(dict(profile=p, dataset=ds, split=s, method=m, family=k_, det=np.mean(v_)))
pd.DataFrame(fam).to_csv(os.path.join(RES, 'families.csv'), index=False)

# ---------------------------------------------------------------- data-plane prototype
if p4 is not None:
    L = ['\\begin{table}[t]', '\\centering',
         '\\caption{Data-plane prototype on a replayed slice of the ToN-IoT test period (bmv2; sums over three seeds). '
         'Agree: packets with identical inputs, score and alarm in switch and model (both replays). FA: false alarms '
         'on the slice, a drifting time-ordered period. Evaded: detected attack flows that the '
         'switch no longer flags after the joint replay of all chosen modifications; Decoys: decoy flows flagged.}',
         '\\label{tab:p4}', '\\footnotesize', '\\setlength{\\tabcolsep}{2pt}', '\\begin{tabular}{@{}llccccc@{}}',
         '\\toprule', 'Replies & Detector & Agree & Det. & FA & Evaded & Decoys\\\\', '\\midrule']
    for p in PR:
        for k, m in enumerate(('Ours: monotone GB + counters', 'GB, same inputs (unconstrained)',
                               'GB, same inputs, adversarial retraining')):
            x = p4[(p4.profile == p) & (p4.model == m)]
            if not len(x):
                continue
            lab = {'trusted': 'trusted', 'strict': 'not trusted'}[p] if k == 0 else ''
            nm = ['\\textbf{Ours}', 'GB, same inputs', 'GB, adv.\\ retraining'][k]
            ag = min(x.switch_ref_agree.min(), x.joint_agree.min())
            L.append(f'{lab} & {nm} & {100*ag:.1f} & {100*x.det_rate.mean():.1f} & {100*x.fa_rate.mean():.1f} '
                     f'& {int(x.joint_lost.sum())}/{int(x.attacked.sum())} & '
                     f'{int(x.joint_decoys_flagged.sum())}/{int(x.joint_decoys.sum())}\\\\')
    L += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    open(f'{OUT}/tab_p4.tex', 'w').write('\n'.join(L))
    N['PfourFlows'] = f"{int(p4.replay_flows.iloc[0]):,}".replace(',', '{,}')
    N['PfourSlicePkts'] = f"{int(p4.replay_packets.iloc[0]):,}".replace(',', '{,}')
    N['PfourPkts'] = f"{int(p4.replay_packets.sum() + p4.joint_packets.sum()):,}".replace(',', '{,}')
    N['PfourFixedDiff'] = f"{100*(1-p4.float_fixed_agree.min()):.1f}"

# ---------------------------------------------------------------- numbers
for p, tag in (('trusted', 'SH'), ('strict', 'ST')):
    for ds, dt in zip(DS, ('U', 'B', 'T')):
        for s, st in zip(SP, ('t', 'r')):
            N[f'R{tag}{dt}{st}'] = m1(cellv(p, ds, s, OURS))                       # matched FA
            N[f'V{tag}{dt}{st}'] = m1(cellv(p, ds, s, OURS, 'robust'))              # validation threshold
            N[f'A{tag}{dt}{st}'] = m1(cellv(p, ds, s, NOCNT))
            N[f'C{tag}{dt}{st}'] = m1(cellv(p, ds, s, 'Counter thresholds'))
            if b is not None:
                N[f'U{tag}{dt}{st}'] = m1(bnd(p, ds, s, 'union_upper'))
                N[f'O{tag}{dt}{st}'] = m1(bnd(p, ds, s, 'oracle_lower'))
                N[f'UF{tag}{dt}{st}'] = m1(bnd(p, ds, s, 'union_upper', 'flow'))
                N[f'OF{tag}{dt}{st}'] = m1(bnd(p, ds, s, 'oracle_lower', 'flow'))
sizes = d.groupby(['dataset', 'split']).agg(att=('n_test_attacks', 'first'), ben=('n_test_benign', 'first'))
for (ds, s), r in sizes.iterrows():
    N[f"N{ds.split('-')[0]}{s}att"] = f'{int(r.att):,}'.replace(',', '{,}')
    N[f"N{ds.split('-')[0]}{s}ben"] = f'{int(r.ben):,}'.replace(',', '{,}')
open(f'{OUT}/numbers.tex', 'w').write('\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in N.items()) + '\n')
print(open(f'{OUT}/numbers.tex').read())
