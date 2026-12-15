"""Run the experiments of the paper.

Usage:
    python run.py --data DIR --out ../results runs bounds hostout p4

DIR holds the official NetFlow-v3 zip files of UNSW-NB15, BoT-IoT and ToN-IoT (University of Queensland);
--unsw, --bot and --ton override the file names. Every stage appends to its CSV and skips finished rows,
so an interrupted run can be resumed.
"""
import argparse, gc, glob, os, time
import data as R, experiments as E, bounds as B, hostout as H, p4_attack as X


def find(data_dir, pattern):
    hits = sorted(glob.glob(os.path.join(data_dir, pattern)))
    if not hits:
        raise SystemExit(f'no file matching {pattern} in {data_dir}')
    return hits[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stages', nargs='+', choices=['runs', 'bounds', 'hostout', 'p4'])
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
    ap.add_argument('--unsw', default='*UNSW*NB15*v3*.zip')
    ap.add_argument('--bot', default='*BoT*IoT*v3*.zip')
    ap.add_argument('--ton', default='*ToN*IoT*v3*.zip')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = {'UNSW-NB15': a.unsw, 'BoT-IoT': a.bot, 'ToN-IoT': a.ton}
    for stage in a.stages:
        for site in (('ToN-IoT',) if stage == 'p4' else ('UNSW-NB15', 'BoT-IoT', 'ToN-IoT')):
            t0 = time.time()
            df, _name, n_full = R.prepare(find(a.data, files[site]))
            print(f'[{stage}] {site}: {len(df)} of {n_full} flows, {int(df.Label.sum())} attacks [{time.time()-t0:.0f}s]', flush=True)
            if stage == 'runs':
                E.run_dataset(df, site, os.path.join(a.out, 'runs.csv'))
            elif stage == 'bounds':
                B.run_bounds(df, site, os.path.join(a.out, 'bounds.csv'))
            elif stage == 'hostout':
                H.run(df, site, os.path.join(a.out, 'hostout.csv'))
            else:
                X.run(df, site, os.path.join(a.out, 'p4_runs.csv'), max_attacks=300)
            del df; gc.collect()


if __name__ == '__main__':
    main()
