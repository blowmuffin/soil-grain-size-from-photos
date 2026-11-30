"""Kaggle CPU kernel: SandSnap (Zenodo 7063226, CC BY 4.0, sieved beach sands) + competition photos -> tiles,
texture features and watershed readings at common physical scales, all through the same code path.

Outputs (/kaggle/working): tiles/<R>/<key>.jpg, meta_ss.csv (SandSnap labels), meta_comp.csv (competition windows),
feats.csv (one row per key x R). Local smoke test: python -P kernels/soil-sand-prep/run.py smoke
"""
import glob, hashlib, json, os, shutil, sys, time, urllib.request, zipfile
import numpy as np
import pandas as pd
from multiprocessing import Pool
from PIL import Image

SMOKE = 'smoke' in sys.argv
KAGGLE = os.path.exists('/kaggle/input') and not SMOKE


def first(patterns):
    for p in patterns:
        hits = glob.glob(p, recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError(patterns)


if KAGGLE:
    os.environ['SOIL_DATA'] = os.path.dirname(first(['/kaggle/input/*/Training_labels_updated.csv',
                                                     '/kaggle/input/*/*/Training_labels_updated.csv',
                                                     '/kaggle/input/**/Training_labels_updated.csv']))
    os.environ['SOIL_CACHE'] = '/tmp/cache'; os.environ['SOIL_SUBS'] = '/tmp/subs'
    SRC = os.path.dirname(first(['/kaggle/input/*/stereo.py', '/kaggle/input/**/stereo.py']))
    OUT, TMP = '/kaggle/working', '/tmp/ss_dl'
else:
    SRC = 'D:/kaggle/soil/src'
    OUT = os.environ.get('SOIL_SCR', 'D:/kaggle/soil/cache/smoke') + '/prep_smoke'
    TMP = 'D:/kaggle/soil/external/sandsnap'
sys.path.insert(0, SRC)
from common import photo_index, load_scaled  # noqa: E402
from feats import feats  # noqa: E402
from stereo import segment_multiscale  # noqa: E402

RES = [14.0, 10.0, 4.5]      # px/mm; test photos are 13.94 / 19.5 native, train 4.55-4.6 (H374 12.5)
TILE_MM = 29.0               # competition windows ~ median SandSnap tile field (1024 px / 35 px/mm)
LAB = ['d10', 'd16', 'd25', 'd50', 'd65', 'd75', 'd84', 'd90']
REC = 'https://zenodo.org/api/records/7063226'


def download(f, tmp, tries=3):
    p = os.path.join(tmp, f['key']); algo, want = f['checksum'].split(':')
    for t in range(tries):
        try:
            h = hashlib.new(algo)
            with urllib.request.urlopen(f['links']['self'], timeout=900) as r, open(p, 'wb') as fh:
                for b in iter(lambda: r.read(1 << 20), b''):
                    h.update(b); fh.write(b)
            assert h.hexdigest() == want, f"checksum mismatch {f['key']}"
            return p
        except Exception as e:  # network hiccup: retry, then give up loudly
            print('retry', f['key'], t, repr(e), flush=True); time.sleep(10 * (t + 1))
    raise RuntimeError(f"download failed: {f['key']}")


def sandsnap_table():
    """Dry, non-flipped SandSnap tiles with sieve percentiles; images extracted by basename only (no zip-slip)."""
    os.makedirs(TMP, exist_ok=True)
    if KAGGLE:
        files = {f['key']: f for f in json.load(urllib.request.urlopen(REC, timeout=120))['files']}
        csv = download(files['usace_1024_aug_dry_set1_2_3_4_5_aug2021.csv'], TMP)
    else:
        csv = os.path.join(TMP, 'usace_1024_aug_dry_set1_2_3_4_5_aug2021.csv')
    d = pd.read_csv(csv, encoding='utf-8').drop_duplicates('files')
    d['site'] = d['files'].str.split('/').str[1]; d['base'] = d['files'].map(os.path.basename)
    d = d[(d.dry == 1) & (d.mm_px > 0) & ~d.base.str.contains(r'cf\.jpe?g$', case=False, regex=True)].copy()
    d['eff'] = 1 / d['mm_px']   # tiles are unresized 1024 px chunks of the photo (chunk_imagery.py) -> scale = mm_px
    d['sample'] = pd.factorize(d[LAB].round(5).astype(str).agg('|'.join, axis=1))[0]
    if KAGGLE:
        for site in sorted(d.site.unique()):
            f = files.get(f'{site}.zip')
            if f is None:
                print('no zip for site', site, flush=True); continue
            z = download(f, TMP); want = set(d.base[d.site == site]); os.makedirs(os.path.join(TMP, 'ss', site), exist_ok=True)
            with zipfile.ZipFile(z) as zf:
                for m in zf.infolist():
                    b = os.path.basename(m.filename)
                    if b in want:
                        with zf.open(m) as a, open(os.path.join(TMP, 'ss', site, b), 'wb') as o:
                            shutil.copyfileobj(a, o)
            os.remove(z); print(site, 'ok', flush=True)
        d['path'] = [os.path.join(TMP, 'ss', s, b) for s, b in zip(d.site, d.base)]
    else:
        loc = {(p.replace('\\', '/').split('/img/')[1].split('/')[0], os.path.basename(p)): p
               for p in glob.glob(os.path.join(TMP, 'img', '**', '*.*'), recursive=True)}
        d['path'] = [loc.get((s, b), '') for s, b in zip(d.site, d.base)]
    d = d[d.path.map(lambda p: bool(p) and os.path.exists(p))].reset_index(drop=True)
    d['key'] = 'ss' + d.index.astype(str)
    return d


def ws_stats(a, ppm):
    """Watershed readings: renormalised (lb, lower bound on fineness) and whole-tile (ub, upper bound) % finer."""
    gr, mf = segment_multiscale(a, ppm, (2.5, 0.8, 0.25))
    area = a.shape[0] * a.shape[1]; d = gr[:, 0] * 0.9 if len(gr) else np.zeros(0); ar = gr[:, 1] if len(gr) else np.zeros(0)
    tot = ar.sum(); s = {}
    for x in (0.25, 0.35, 0.5, 0.63, 0.8, 1.0, 1.4, 2.0):
        s[f'ws_lb_{x:g}'] = 100 * (mf + (1 - mf) * (ar[d < x].sum() / tot if tot > 0 else 1.0))
        s[f'ws_ub_{x:g}'] = 100 * (1 - ar[d >= x].sum() / area)
    if tot > 0:
        o = np.argsort(d); cw = np.cumsum(ar[o]) / tot
        s['ws_d50'] = float(d[o][min(np.searchsorted(cw, .5), len(d) - 1)])
    s.update(ws_n_per_mm2=len(gr) / (area / ppm ** 2), ws_gcov=tot / area, ws_matrix=mf)
    return s


def emit(key, R, a, rows):
    """Save one tile at R px/mm and add its feature row (watershed only at 14 px/mm, where sand grains resolve)."""
    os.makedirs(os.path.join(OUT, 'tiles', f'{R:g}'), exist_ok=True)
    Image.fromarray(a).save(os.path.join(OUT, 'tiles', f'{R:g}', f'{key}.jpg'), quality=95)
    x = a.astype(np.float32) / 255; r = dict(key=key, R=R, h=a.shape[0], w=a.shape[1], **feats(x))
    if R == 14.0:
        r.update(ws_stats(x, R))
    rows.append(r)


def proc_ss(job):
    key, path, eff = job; rows = []
    with Image.open(path) as im0:
        im = im0.convert('RGB')
    for R in RES:
        if eff < 0.98 * R:  # never upsample
            continue
        s = R / eff
        a = np.asarray(im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS))
        assert abs(a.shape[1] / im.width - s) < 0.01, (a.shape, im.size, s)  # really resampled (stereo.py lesson)
        emit(key, R, a, rows)
    return rows


def proc_comp(job):
    path, eff, base = job; rows, meta = [], []
    for R in RES:
        if eff < 0.98 * R:
            continue
        a = (load_scaled(path, eff, min(R, eff)) * 255).round().astype(np.uint8); T = int(round(TILE_MM * R))
        for i in range(a.shape[0] // T):
            for j in range(a.shape[1] // T):
                k = f'{base}_{R:g}_{i}_{j}'
                emit(k, R, a[i * T:(i + 1) * T, j * T:(j + 1) * T], rows); meta.append(dict(key=k, R=R, path=path))
    return rows, meta


if __name__ == '__main__':
    t0 = time.time(); os.makedirs(OUT, exist_ok=True)
    ss = sandsnap_table()
    print(f'SandSnap: {len(ss)} tiles, {ss["sample"].nunique()} sieved samples, {ss.site.nunique()} sites, {time.time() - t0:.0f}s', flush=True)
    idx = photo_index(); idx['base'] = 'c' + idx.index.astype(str)
    jobs_ss = list(zip(ss.key, ss.path, ss.eff)); jobs_c = list(zip(idx.path, idx.eff_ppm, idx.base))
    if SMOKE:
        one = ss.drop_duplicates('sample').head(8); jobs_ss = list(zip(one.key, one.path, one.eff)); jobs_c = [j for j in jobs_c if 'Test' in j[0]][:1] + [j for j in jobs_c if 'Training' in j[0]][:1]
    with Pool(os.cpu_count() or 2) as p:
        F = [r for rs in p.map(proc_ss, jobs_ss, chunksize=4) for r in rs]
        cres = p.map(proc_comp, jobs_c, chunksize=1)
    F += [r for rs, _ in cres for r in rs]
    M = pd.DataFrame([m for _, ms in cres for m in ms]).merge(idx[['path', 'sample', 'split', 'cam', 'eff_ppm']], on='path')
    pd.DataFrame(F).to_csv(os.path.join(OUT, 'feats.csv'), index=False)
    ss.drop(columns=['path']).to_csv(os.path.join(OUT, 'meta_ss.csv'), index=False)
    M.to_csv(os.path.join(OUT, 'meta_comp.csv'), index=False)
    print(pd.DataFrame(F).groupby('R').size().to_dict(), '| comp windows:', M.groupby(['split', 'R']).size().to_dict(),
          f'| done {time.time() - t0:.0f}s', flush=True)
