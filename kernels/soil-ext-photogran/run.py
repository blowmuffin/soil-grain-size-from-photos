"""soil-ext-photogran (11-29): our texture features (src/feats.py, same code and scales) on the photos of the public
Kaggle copy of Montreal Photogranulometry v1.0 (thunderdizzle/photogranulometry-soil-images-psd, CC BY 4.0;
630 photos of 315 lab soils at a nominal 4.5 px/mm).  CPU only.  Output: feats_ext.pkl / .csv (one row per photo and
scale, same columns as cache/feats.pkl plus the photo's state and soil type) and a copy of samples.csv (the labels).
Ledger row 17 holds the gate for any use of it.
Local smoke test on two random images: python -P kernels/soil-ext-photogran/run.py smoke
"""
import glob, os, shutil, sys, time
from multiprocessing import Pool
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy import ndimage as ndi

SMOKE = 'smoke' in sys.argv
SCALES = [4.5, 4.5 / 10 ** .5]            # px/mm, as src/feats.py
SIG = [0.68, 1.35, 2.7, 5.4, 10.8, 21.6]  # px, DoG band edges
WIN = [4, 9, 18, 36]                      # px, local-contrast windows


def load_scaled(path, eff_ppm, px_per_mm, crop=0.18):
    """As src/common.load_scaled: RGB float32 [0,1], EXIF-oriented, central crop, resampled to px_per_mm."""
    with Image.open(path) as im0:
        im = ImageOps.exif_transpose(im0).convert('RGB')
    w, h = im.size
    im = im.crop((int(w * crop), int(h * crop), int(w * (1 - crop)), int(h * (1 - crop))))
    s = px_per_mm / eff_ppm
    im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    return np.asarray(im, np.float32) / 255


def feats(a):
    """As src/feats.feats."""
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


def one(job):
    path, r = job; out = []
    for px in SCALES:
        a = load_scaled(path, float(r['px_per_mm']), px)
        out.append(dict(path=r['file'], sample='M' + str(r['sample_id']).zfill(4), split='ext', cam='Canon R5', px=round(px, 2), state=r['state'], type=r['type'], h=a.shape[0], w=a.shape[1], **feats(a)))
    return out


if __name__ == '__main__':
    t0 = time.time()
    if SMOKE:
        IN = os.path.join(os.environ.get('SOIL_SCR', 'D:/kaggle/soil/cache/smoke'), 'photogran_smoke'); OUT = IN; os.makedirs(os.path.join(IN, 'images'), exist_ok=True)
        rng = np.random.default_rng(0)
        for k in (1, 2):
            Image.fromarray(rng.integers(0, 255, (970, 1450, 3), dtype=np.uint8)).save(os.path.join(IN, 'images', f'000{k}_x.jpg'))
        pd.DataFrame(dict(file=['0001_x.jpg', '0002_x.jpg'], sample_id=[1, 2], type='bulk', state='dry', tray=1, image_index=1, px_per_mm=4.5)).to_csv(os.path.join(IN, 'images.csv'), index=False)
    else:
        IN = os.path.dirname(glob.glob('/kaggle/input/**/images.csv', recursive=True)[0]); OUT = '/kaggle/working'
    idx = pd.read_csv(os.path.join(IN, 'images.csv'), dtype={'sample_id': str})
    jobs = [(os.path.join(IN, 'images', r['file']), r) for r in idx.to_dict('records')]
    with Pool(2 if SMOKE else 4) as p:
        rows = [x for rs in p.imap(one, jobs, chunksize=4) for x in rs]
    F = pd.DataFrame(rows); F.to_pickle(os.path.join(OUT, 'feats_ext.pkl')); F.to_csv(os.path.join(OUT, 'feats_ext.csv'), index=False)
    if os.path.exists(os.path.join(IN, 'samples.csv')) and not SMOKE:
        shutil.copy(os.path.join(IN, 'samples.csv'), os.path.join(OUT, 'samples.csv'))
    print(F.groupby(['px', 'state']).size().to_dict(), F.shape, f'done {time.time() - t0:.0f}s', flush=True)
    print(F[['h', 'w']].describe().loc[['min', 'max']].to_dict(), flush=True)
