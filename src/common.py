"""Shared plumbing: photo index, physical scale, metric, curve repair, CV groups."""
import glob, os, re, unicodedata
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get('SOIL_DATA', os.path.join(ROOT, 'data'))  # env overrides: Kaggle kernels mount data read-only elsewhere
CACHE = os.environ.get('SOIL_CACHE', os.path.join(ROOT, 'cache'))
SUBS = os.environ.get('SOIL_SUBS', os.path.join(ROOT, 'subs'))
os.makedirs(CACHE, exist_ok=True); os.makedirs(SUBS, exist_ok=True)

Y = pd.read_csv(os.path.join(DATA, 'Training_labels_updated.csv')).set_index('sample_id')
SUB = pd.read_csv(os.path.join(DATA, 'sample_submission.csv'))
PPM = pd.read_csv(os.path.join(DATA, 'ppm_updated.csv')).set_index('phone')
COLS = list(Y.columns)
X_MM = np.array([float(c) for c in COLS])
DX = np.diff(np.log10(X_MM))
TRAIN_IDS = list(Y.index)

# filename prefix -> ppm.csv phone; longest prefix must win (Motorola_Edge_60_fusion before Motorola_Edge)
CAM = {'Motorola_Edge_60_fusion': 'Motorola Edge 60 Fusion', 'Motorola_Edge': 'Motorola Edge',
       'Samsung_A52': 'Samsung A52', 'iPhone14': 'iPhone 14', 'iPhone16': 'iPhone 16', 'iPhone_16': 'iPhone 16'}


EMD_MODE = os.environ.get('EMD_MODE', 'left')


def emd(t, p):
    """Per-sample log-weighted EMD, t/p: (n, 11) in percent. Default = Kaggle's metric: left-rectangle sum
    sum_i |t_i - p_i| * (log10 d_{i+1} - log10 d_i) over the first 10 columns. Established 11-27: with this form all 66
    pairs of our 12 scored files satisfy the triangle inequality on the public set with zero slack on the tightest
    pair; the trapezoid (EMD_MODE=trapezoid, used for every CV number logged before 11-28) violates it by 0.69.
    The two differ only in the weight of the 0.002 mm column (0.50 vs 0.25) and of the 200 mm column (0 either way)."""
    e = np.abs(np.atleast_2d(t) - np.atleast_2d(p))
    if EMD_MODE == 'trapezoid':
        return ((e[:, :-1] + e[:, 1:]) / 2 * DX).sum(1)
    return (e[:, :-1] * DX).sum(1)


FIX_MODE = os.environ.get('FIX_MODE', 'iso')


def fix(p):
    """Project onto a valid curve: clip, monotone (isotonic L2 projection, or cumulative max), 100 at 200 mm."""
    p = np.clip(np.array(p, float), 0, 100)
    if FIX_MODE == 'cummax':
        p = np.maximum.accumulate(p, axis=-1)
    else:
        from sklearn.isotonic import IsotonicRegression
        flat = p.reshape(-1, p.shape[-1]); x = np.arange(p.shape[-1])
        flat = np.array([IsotonicRegression(y_min=0, y_max=100).fit_transform(x, r) for r in flat])
        p = flat.reshape(p.shape)
    p[..., -1] = 100.0
    return p


def _norm(s):
    s = unicodedata.normalize('NFC', s).lower().replace('ü', 'ue')
    return re.sub(r'[^a-z0-9]', '', s)


def photo_index():
    """One row per photo: path, sample, split, cam, eff_ppm (px/mm of the file as stored)."""
    sub_ids = {_norm(s): s for s in SUB.sample_id}
    assert len(sub_ids) == len(SUB), 'sample_submission ids collide after normalisation'
    rows = []
    for split, pat in [('train', 'Training-All_Photos_updated/*/*'), ('test', 'Test_All_Photos/*/*')]:
        for p in sorted(glob.glob(os.path.join(DATA, pat))):
            n = unicodedata.normalize('NFC', os.path.basename(p))
            cam = next(k for k in sorted(CAM, key=len, reverse=True) if n.startswith(k + '_'))
            rest = n[len(cam) + 1:]
            if split == 'train':
                s = re.sub(r'_\d+\.\w+$', '', rest)
            else:
                s = sub_ids[_norm(re.sub(r' \(\d+\)$', '', re.sub(r'\.jpe?g$', '', rest, flags=re.I)))]
            with Image.open(p) as im:
                w, h = im.size
            r = PPM.loc[CAM[cam]]
            rows.append(dict(path=p, sample=s, split=split, cam=CAM[cam],
                             eff_ppm=r.ppm * max(w, h) / max(r.width, r.height)))
    df = pd.DataFrame(rows)
    tr, te = df[df.split == 'train'], df[df.split == 'test']
    assert set(tr['sample']) == set(TRAIN_IDS), set(tr['sample']) ^ set(TRAIN_IDS)
    assert set(te['sample']) == set(SUB.sample_id), set(te['sample']) ^ set(SUB.sample_id)
    assert len(df) == 162, len(df)
    return df


def load_scaled(path, eff_ppm, px_per_mm, crop=0.18):
    """RGB float32 [0,1], EXIF-oriented, central crop, resampled to px_per_mm."""
    with Image.open(path) as im0:
        im = ImageOps.exif_transpose(im0).convert('RGB')
    w, h = im.size
    im = im.crop((int(w * crop), int(h * crop), int(w * (1 - crop)), int(h * (1 - crop))))
    s = px_per_mm / eff_ppm
    im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    return np.asarray(im, np.float32) / 255


# sampling locations, Soranzo et al. (2025) Data in Brief 60:111631, Table 1 (15 sites)
LOCATIONS = {'F827': 'Zistersdorf', 'G190': 'Aichdorf', 'H030': 'Wien', 'H037': 'StCorona', 'H038': 'StCorona',
             'H126': 'Wimpassing', 'H181': 'Ybbs', 'H183': 'Ybbs', 'H366': 'Steinakirchen', 'H367': 'Steinakirchen',
             'H368': 'Steinakirchen', 'H371': 'Steinakirchen', 'H372': 'Steinakirchen', 'H374': 'Steinakirchen',
             'H405': 'Hagsdorf', 'H493': 'Gajuri', 'H516': 'Omding', 'H549': 'Gottsdorf', 'H615': 'Poechlarn',
             'H616': 'Simbach', 'H617': 'Simbach', 'H637': 'Krems', 'H666': 'Heiligenkreuz', 'H668': 'Heiligenkreuz'}


def site_groups():
    assert set(LOCATIONS) == set(TRAIN_IDS)
    return dict(LOCATIONS)


def check_submission(df):
    assert list(df.columns) == list(SUB.columns), df.columns
    assert list(df.sample_id) == list(SUB.sample_id)
    v = df[COLS].values
    assert np.isfinite(v).all() and (v >= 0).all() and (v <= 100).all()
    assert (np.diff(v, axis=1) >= 0).all(), 'not monotone'
    assert (v[:, -1] == 100).all()
    return True


if __name__ == '__main__':
    idx = photo_index()
    print(idx.groupby(['split', 'cam']).agg(n=('path', 'size'), ppm=('eff_ppm', 'mean')))
    print('test photos per id:', idx[idx.split == 'test'].groupby('sample').size().to_dict())
    yv = Y.values
    print('uniform baseline EMD on train:', emd(yv, np.tile(np.linspace(100 / 11, 100, 11), (len(yv), 1))).mean().round(2))
    loo = np.array([emd(yv[i], np.delete(yv, i, 0).mean(0))[0] for i in range(len(yv))])
    print('LOO mean-curve EMD:', loo.mean().round(2), '| LOO median-curve:',
          np.mean([emd(yv[i], np.median(np.delete(yv, i, 0), 0))[0] for i in range(len(yv))]).round(2))
    print('sites:', len(set(site_groups().values())))
    t = fix(np.tile(SUB[COLS].values[:1] + 50, (len(SUB), 1))); d = SUB.copy(); d[COLS] = t
    assert check_submission(d)
    assert abs(emd(np.zeros(11), np.full(11, 100.))[0] - 100 * np.log10(1e5)) < 1e-9  # max = 500
    print('ok')
