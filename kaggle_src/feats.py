"""Per-photo texture features at fixed physical scales -> cache/feats.pkl"""
import os, sys, time
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(__file__))
from common import photo_index, load_scaled, CACHE

SCALES = [4.5, 4.5 / 10 ** .5]          # px/mm; 1.42 = one label column coarser
SIG = [0.68, 1.35, 2.7, 5.4, 10.8, 21.6]  # px, DoG band edges
WIN = [4, 9, 18, 36]                      # px, local-contrast windows


def feats(a):
    g = a.mean(2)
    g = g / (ndi.gaussian_filter(g, 30) + 1e-3)  # illumination flattening
    bl = [ndi.gaussian_filter(g, s) for s in SIG]
    e = np.array([np.std(bl[i] - bl[i + 1]) for i in range(len(SIG) - 1)])
    p = e ** 2 / (e ** 2).sum()
    f = {f'e{i}': np.log(e[i] + 1e-6) for i in range(len(e))}
    f.update({f'p{i}': p[i] for i in range(len(e))})
    f['centroid'] = float((p * np.arange(len(e))).sum())
    for w in WIN:
        m = ndi.uniform_filter(g, w)
        sd = np.sqrt(np.clip(ndi.uniform_filter(g * g, w) - m * m, 0, None))
        f[f'ls{w}'] = np.log(sd.mean() + 1e-6)
    gx, gy = np.gradient(bl[1])
    f['grad'] = np.log(np.hypot(gx, gy).mean() + 1e-6)
    mx, mn = a.max(2), a.min(2)
    f['sat'] = float(((mx - mn) / (mx + 1e-3)).mean())
    f['val'] = float(mx.mean())
    return f


if __name__ == '__main__':
    idx = photo_index(); rows = []; t0 = time.time()
    for i, r in idx.iterrows():
        for px in SCALES:
            a = load_scaled(r.path, r.eff_ppm, px)
            rows.append(dict(path=r.path, sample=r['sample'], split=r.split, cam=r.cam, px=round(px, 2), **feats(a)))
        if i % 20 == 0:
            print(i, len(idx), f'{time.time() - t0:.0f}s', flush=True)
    F = pd.DataFrame(rows)
    F.to_pickle(os.path.join(CACHE, 'feats.pkl'))
    print(F.groupby(['split', 'px']).size(), f'done {time.time() - t0:.0f}s')
