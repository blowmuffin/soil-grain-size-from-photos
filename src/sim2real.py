"""Sim-to-real gate for src/synth.py (PLAN.md W2c): do synthetic tiles read like real SandSnap tiles?

Same path for both: native tile (real SandSnap photo, or synthetic rendered at the tile's own px/mm with the sample's
lognormal fit) -> 15 mm centre crop -> LANCZOS to 14 px/mm -> feats() + ws_stats() (exactly the prep-kernel code).
Readings vs sieve truth: log(ws_d50 / d50), ws_lb_0.63 - F063, ws_ub_0.63 - F063, DoG centroid.
PASS RULE (fixed before running): a renderer variant passes a reading when |median_syn - median_real| <= SD_real
(across-sample SD of the real errors); the renderer is trusted for calibration only if base passes all four.
If no variant reproduces the real watershed bias, synth is demoted to CNN augmentation (advisor, 11-26).

python -P src/sim2real.py [n_samples]   -> cache/sim2real.csv + summary (local, < 1 min for 8 samples)
"""
import glob, importlib.util, os, sys, time
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(__file__))
from synth import base_params, render, rescale  # noqa: E402
from common import CACHE  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location('prep', os.path.join(ROOT, 'kernels', 'soil-sand-prep', 'run.py'))
prep = importlib.util.module_from_spec(spec); spec.loader.exec_module(prep)
VARIANTS = {'base': {}, 'blur': dict(psf=1.3, sharpen=0.0), 'seg': dict(seg=1.0), 'big_ab': dict(kb=1.25, elong=0.6),
            'flat_look': dict(rim=0.0, mottle=0.0, cavity=0.3, ambient=0.75), 'seg+big+blur': dict(seg=1.0, kb=1.25, elong=0.6, psf=1.3)}
TILE_MM, R = 15.0, 14.0


def readings(a, d50, f063):
    x = a.astype(np.float32) / 255; f = prep.feats(x); w = prep.ws_stats(x, R)
    return dict(ld50=np.log(w.get('ws_d50', np.nan) / d50), lb=w['ws_lb_0.63'] - f063, ub=w['ws_ub_0.63'] - f063, cen=f['centroid'])


def samples(n):
    d = pd.read_csv(os.path.join(ROOT, 'external/sandsnap/usace_1024_aug_dry_set1_2_3_4_5_aug2021.csv'), encoding='utf-8').drop_duplicates('files')
    d['base'] = d['files'].map(os.path.basename)
    d = d[(d.dry == 1) & (d.mm_px > 0) & ~d.base.str.contains(r'cf\.jpe?g$', case=False, regex=True)]
    loc = {os.path.basename(p): p for p in glob.glob(os.path.join(ROOT, 'external/sandsnap/img/**/*.jp*g'), recursive=True)}
    d = d[d.base.isin(loc)].assign(eff=lambda t: 1 / t.mm_px); d = d[d.eff >= 25]
    one = d.drop_duplicates(['d16', 'd50', 'd84']).sort_values('d50')
    one = one.iloc[np.linspace(0, len(one) - 1, n).round().astype(int)]
    return [(loc[r.base], r.eff, r.d16, r.d50, r.d84) for r in one.itertuples()]


if __name__ == '__main__':
    t0 = time.time(); rows = []
    for k, (path, eff, d16, d50, d84) in enumerate(samples(int(sys.argv[1]) if len(sys.argv) > 1 else 8)):
        mu, sig = np.log(d50), max((np.log(d84) - np.log(d16)) / 2, 0.05); f063 = 100 * norm.cdf((np.log(0.63) - mu) / sig)
        im = np.asarray(Image.open(path).convert('RGB')); n = int(round(TILE_MM * eff)); y0, x0 = (im.shape[0] - n) // 2, (im.shape[1] - n) // 2
        rows.append(dict(sample=k, src='real', d50=d50, sig=sig, **readings(rescale(im[y0:y0 + n, x0:x0 + n], eff, R), d50, f063)))
        for name, kw in VARIANTS.items():
            p = base_params(); p.update(mu=mu, sig=sig, **kw)
            img, _, _ = render(p, eff, tile_mm=TILE_MM, ss=1, seed=k)
            rows.append(dict(sample=k, src=name, d50=d50, sig=sig, **readings(rescale(img, eff, R), d50, f063)))
        print(f'sample {k}: d50 {d50:.2f} sig {sig:.2f} eff {eff:.0f} px/mm  {time.time() - t0:.0f}s', flush=True)
    D = pd.DataFrame(rows); D.to_csv(os.path.join(CACHE, 'sim2real.csv'), index=False)
    real = D[D.src == 'real']; cols = ['ld50', 'lb', 'ub', 'cen']
    print(f"real: median {real[cols].median().round(2).to_dict()}  SD {real[cols].std().round(2).to_dict()}  (ld50: e^x = ws_d50/d50)")
    for name in VARIANTS:
        s = D[D.src == name][cols].median(); ok = (s - real[cols].median()).abs() <= real[cols].std()
        print(f"{name:13s} median {s.round(2).to_dict()}  pass {ok.to_dict()}")
