"""Kaggle GPU kernel: zero-shot stone masks on every competition photo with Segment Anything (facebook/sam-vit-huge,
Apache-2.0, no training, no labels). Our watershed sees no stone > 20 mm on any soil (EXPERIMENTS 'Gravel tail rules');
this kernel only MEASURES: one row per mask (size, shape, score). All rules are fitted later on the train soils
(src/stones.py). Photos are resampled to R px/mm (default 3: a 20 mm stone is 60 px), whole frame.

Outputs (/kaggle/working): masks.csv (per mask), photos.csv (per photo), overlay_*.jpg (a few sanity pictures).
Local check of the statistics code only (no model): python -P kernels/soil-stones-sam/run.py smoke
"""
import glob, os, sys, time
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from skimage.measure import regionprops

SMOKE = 'smoke' in sys.argv
KAGGLE = os.path.exists('/kaggle/input') and not SMOKE
R = 3.0
Image.MAX_IMAGE_PIXELS = None


def first(patterns):
    for p in patterns:
        hits = glob.glob(p, recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError(patterns)


def mask_stats(masks, scores, gray):
    """Per-mask geometry in pixels. frac_cov = share of the mask covered by smaller masks (a matrix region that
    contains many stones has a high value, a single stone a low one)."""
    order = np.argsort([m.sum() for m in masks]); H, W = gray.shape
    covered = np.zeros((H, W), bool); rows = []
    for i in order:
        m = np.asarray(masks[i], bool); a = int(m.sum())
        if a < 9:
            continue
        p = regionprops(m.astype(np.uint8))[0]; y0, x0, y1, x1 = p.bbox; g = gray[m]
        rows.append(dict(area=a, minor=p.minor_axis_length, major=p.major_axis_length, solidity=p.solidity,
                         extent=p.extent, cy=p.centroid[0], cx=p.centroid[1], y0=y0, x0=x0, y1=y1, x1=x1,
                         border=int(y0 == 0 or x0 == 0 or y1 == H or x1 == W), score=float(scores[i]),
                         frac_cov=float((covered & m).sum() / a), g_mean=float(g.mean()), g_std=float(g.std())))
        covered |= m
    return rows, covered


if SMOKE:
    rng = np.random.default_rng(0); yy, xx = np.mgrid[:300, :400]; gray = rng.random((300, 400)).astype(np.float32)
    disc = lambda cy, cx, r: (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
    ms = [disc(150, 200, 120), disc(120, 180, 30), disc(200, 260, 20), disc(40, 40, 15)]
    rows, cov = mask_stats(ms, [0.9, 0.95, 0.97, 0.99], gray); d = pd.DataFrame(rows)
    print(d[['area', 'minor', 'major', 'solidity', 'border', 'frac_cov']].round(2).to_string())
    assert abs(d.minor.iloc[0] - 30) < 1.5 and d.frac_cov.iloc[-1] > 0.08 and d.frac_cov.iloc[0] == 0, 'stats self-check failed'
    print('smoke ok'); sys.exit()

if KAGGLE:
    os.environ['SOIL_DATA'] = os.path.dirname(first(['/kaggle/input/*/Training_labels_updated.csv', '/kaggle/input/*/*/Training_labels_updated.csv',
                                                     '/kaggle/input/**/Training_labels_updated.csv']))
    os.environ['SOIL_CACHE'] = '/tmp/cache'; os.environ['SOIL_SUBS'] = '/tmp/subs'
    sys.path.insert(0, os.path.dirname(first(['/kaggle/input/*/stereo.py', '/kaggle/input/**/stereo.py']))); OUT = '/kaggle/working'
else:
    sys.path.insert(0, 'D:/kaggle/soil/src'); OUT = 'D:/kaggle/soil/cache/kaggle_sam'
os.makedirs(OUT, exist_ok=True)
from common import photo_index  # noqa: E402
import torch  # noqa: E402
from transformers import pipeline  # noqa: E402

I = photo_index().reset_index(drop=True)
print('photos', len(I), '| cuda', torch.cuda.is_available(), flush=True)
gen = pipeline('mask-generation', model='facebook/sam-vit-huge', device=0 if torch.cuda.is_available() else -1)
SHOW = {'HPC_Testfeld Lidl WHV', 'HPC_Muenster_BS6_9_0-10m', 'HPC_Audorfring', 'H374', 'H516', 'H637', 'H181', 'H037'}
shown, allrows, prow, t0 = set(), [], [], time.time()
for k, r in I.iterrows():
    try:
        im = ImageOps.exif_transpose(Image.open(r.path)).convert('RGB'); s = R / r.eff_ppm
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
        out = gen(im, points_per_batch=64, points_per_crop=32, pred_iou_thresh=0.86, stability_score_thresh=0.90)
        masks = [np.asarray(m, bool) for m in out['masks']]; scores = [float(x) for x in out['scores']]
        gray = np.asarray(im.convert('L'), np.float32) / 255
        rows, cov = mask_stats(masks, scores, gray)
        for q in rows:
            q.update(photo=k, sample=r['sample'], split=r.split, cam=r.cam)
        allrows += rows
        prow.append(dict(photo=k, path=os.path.basename(r.path), sample=r['sample'], split=r.split, cam=r.cam, eff_ppm=r.eff_ppm, R=R,
                         H=im.height, W=im.width, n_masks=len(rows), cov_any=float(cov.mean())))
        if r['sample'] in SHOW and r['sample'] not in shown:
            shown.add(r['sample']); ov = np.asarray(im, np.float32).copy(); rng = np.random.default_rng(1)
            for m in sorted(masks, key=lambda m: -m.sum()):
                if m.sum() >= (10 * R) ** 2 * 0.6:      # roughly > 10 mm
                    ov[m] = 0.45 * ov[m] + 0.55 * rng.integers(40, 255, 3)
            Image.fromarray(ov.astype(np.uint8)).save(f"{OUT}/overlay_{r['sample'].replace(' ', '_')}.jpg", quality=80)
    except Exception as e:  # keep going: one bad photo must not lose the run
        print('FAILED', k, r.path, repr(e)[:200], flush=True)
    if k % 20 == 19 or k == len(I) - 1:
        pd.DataFrame(allrows).to_csv(f'{OUT}/masks.csv', index=False); pd.DataFrame(prow).to_csv(f'{OUT}/photos.csv', index=False)
        print(f'{k + 1}/{len(I)} photos, {len(allrows)} masks, {time.time() - t0:.0f} s', flush=True)
print('done')
