"""Kaggle CPU kernel: does final A's native step read real sand right? (PLAN.md W1, decisive real-truth test)

SandSnap tiles (Zenodo 7063226, CC BY 4.0, sieved beach sands) go through EXACTLY the test-photo path:
load_scaled(crop=0) at 14 and 19.5 px/mm -> segment_multiscale(8, 2.5, 0.8, 0.25) -> cumulative_ms -> st_0.63 / st_2
(+ whole-tile cov_gt0.63 upper bound) -> per-sample mean -> Richardson to zero pixel size (final.native_sand).
Truth: lognormal (probit) fit to the 8 sieve percentiles -> F(0.2), F(0.63).
Out (/kaggle/working): native_ss.csv (tile x resolution rows), native_summary.csv (per sample), printed bias table.
Local smoke: python -P kernels/soil-sand-native/run.py smoke
"""
import glob, importlib.util, os, sys, time
import numpy as np
import pandas as pd
from multiprocessing import Pool
from scipy.stats import norm

KAGGLE = os.path.exists('/kaggle/input') and 'smoke' not in sys.argv
if KAGGLE:
    PREP = glob.glob('/kaggle/input/**/prep_run.py', recursive=True)[0]; OUT = '/kaggle/working'
else:
    PREP = 'D:/kaggle/soil/kernels/soil-sand-prep/run.py'
    OUT = os.environ.get('SOIL_SCR', 'D:/kaggle/soil/cache/smoke') + '/native_smoke'
spec = importlib.util.spec_from_file_location('prep_run', PREP); prep = importlib.util.module_from_spec(spec); spec.loader.exec_module(prep)
from common import load_scaled, X_MM  # noqa: E402  (path set up by prep_run)
from stereo import segment_multiscale, cumulative_ms  # noqa: E402

SC = (8, 2.5, 0.8, 0.25)       # same scales as the test-photo native passes (cache/stereo_{14,19.5}_test_8-2.5-0.8-0.25.pkl)
RES = (14.0, 19.5)
Q = np.array([.10, .16, .25, .50, .65, .75, .84, .90])


def job(a):
    key, path, eff = a; rows = []
    for R in RES:
        if eff < 0.98 * R:
            continue
        ppm = min(R, eff); img = load_scaled(path, eff, ppm, crop=0)
        assert abs(img.shape[1] / ppm - prep.Image.open(path).width / eff) < 0.05 * img.shape[1] / ppm  # really resampled
        gr, mf = segment_multiscale(img, ppm, SC); cum = cumulative_ms(gr, mf, SC[-1])
        d = gr[:, 0] * 0.9 if len(gr) else np.zeros(0); area = img.shape[0] * img.shape[1]
        rows.append(dict(key=key, R=R, ppm=ppm, n=len(gr), matrix=mf, ub_0p63=100 - 100 * (float(gr[d >= 0.63, 1].sum()) / area if len(gr) else 0.0),
                         **{f'st_{c:g}': v for c, v in zip(X_MM, cum)}))
    return rows


def truth(r):
    z = norm.ppf(Q); ld = np.log([r[c] for c in prep.LAB]); sig, mu = np.polyfit(z, ld, 1)
    return pd.Series({'mu': mu, 'sig': sig, 'F0p2': 100 * norm.cdf((np.log(0.2) - mu) / sig), 'F0p63': 100 * norm.cdf((np.log(0.63) - mu) / sig)})


if __name__ == '__main__':
    t0 = time.time(); os.makedirs(OUT, exist_ok=True)
    ss = prep.sandsnap_table()
    if not KAGGLE:
        ss = ss.drop_duplicates('sample').head(3)
    print(f'SandSnap: {len(ss)} tiles, {ss["sample"].nunique()} samples, {time.time() - t0:.0f}s', flush=True)
    jobs = list(zip(ss.key, ss.path, ss.eff))
    if KAGGLE:
        with Pool(os.cpu_count() or 2) as p:
            T = pd.DataFrame([r for rs in p.imap_unordered(job, jobs, chunksize=4) for r in rs])
    else:
        T = pd.DataFrame([r for j in jobs for r in job(j)])
    T = T.merge(ss[['key', 'sample', 'site', 'eff']], on='key'); T.to_csv(os.path.join(OUT, 'native_ss.csv'), index=False)
    g = T.groupby(['sample', 'R']).agg(st=('st_0.63', 'mean'), ub=('ub_0p63', 'mean'), h=('ppm', lambda x: (1 / x).mean())).unstack('R')
    g.columns = [f'{c}_{r:g}' for c, r in g.columns]
    S = ss.drop_duplicates('sample').set_index('sample')
    S = S[['site']].join(S.apply(truth, axis=1)).join(g.dropna())
    v1, v2, h1, h2 = S['st_14'], S['st_19.5'], S['h_14'], S['h_19.5']
    S['E'] = np.minimum(100, v2 + (v2 - v1) / (h1 - h2) * h2)            # final.native_sand
    S.to_csv(os.path.join(OUT, 'native_summary.csv'))
    for lab, m in [('all', S.F0p63 >= 0), ('F063<50', S.F0p63 < 50), ('50-90', S.F0p63.between(50, 90)), ('>90', S.F0p63 > 90)]:
        s = S[m]
        if len(s):
            print(f"{lab:8s} n={len(s):3d}  true F063 {s.F0p63.mean():5.1f} | bias st14 {(s.st_14 - s.F0p63).mean():6.1f}  st19.5 {(s['st_19.5'] - s.F0p63).mean():6.1f}"
                  f"  E {(s.E - s.F0p63).mean():6.1f} (MAE {(s.E - s.F0p63).abs().mean():5.1f})  ub19.5 {(s['ub_19.5'] - s.F0p63).mean():6.1f}", flush=True)
    print(f'done {time.time() - t0:.0f}s')
