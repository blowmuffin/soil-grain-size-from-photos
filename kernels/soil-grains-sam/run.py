"""Kaggle GPU kernel: can zero-shot Segment Anything (facebook/sam-vit-huge, Apache-2.0) measure single sand grains,
and with them the SORTING of a sand? The CNN reads d50 well but sorting poorly (r 0.47), and sorting is the open axis.
Same input for both sides: the 14 px/mm tiles of soil-sand-prep (SandSnap sieved sands = calibration with sieve truth;
competition test windows = application). Centre crop of CROP_MM, upsampled to 1024 px, dense point grid.
This kernel only MEASURES: per crop, histograms of the grain minor axis (mm, log bins) under 2 mask filters and
3 weightings (count, area, area x minor). All fitting happens later in src/grains.py, grouped by SandSnap site.

Outputs: grains.npz (hist [crop, filter, weight, bin], edges), crops.csv, sample_masks.csv (raw masks of a few crops).
Local check of the statistics code only: python -P kernels/soil-grains-sam/run.py smoke
"""
import glob, os, sys, time
import numpy as np
import pandas as pd
from PIL import Image
from skimage.measure import regionprops

SMOKE = 'smoke' in sys.argv
CROP_MM, RT, UP = 12.0, 14.0, 1024
EDGES = np.logspace(np.log10(0.04), np.log10(4.0), 49)
BUDGET_S = 105 * 60     # stop cleanly before the 2 h mark; crops are in a seeded random order so a partial run is balanced
N_SS, N_TEST = 5, 20    # tiles per SandSnap sample / windows per test soil


def first(patterns):
    for p in patterns:
        hits = glob.glob(p, recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError(patterns)


def mask_rows(masks, scores):
    order = np.argsort([m.sum() for m in masks]); H, W = masks[0].shape
    covered = np.zeros((H, W), bool); rows = []
    for i in order:
        m = np.asarray(masks[i], bool); a = int(m.sum())
        if a < 12:
            continue
        p = regionprops(m.astype(np.uint8))[0]; y0, x0, y1, x1 = p.bbox
        rows.append((a, p.minor_axis_length, p.major_axis_length, p.solidity, int(y0 == 0 or x0 == 0 or y1 == H or x1 == W),
                     float(scores[i]), float((covered & m).sum() / a)))
        covered |= m
    return np.array(rows, float).reshape(-1, 7), float(covered.mean())


def hists(rows, mm_px, npx):
    """[filter, weight, bin]: filter 0 loose, 1 strict; weight 0 count, 1 area, 2 area x minor (volume-like)."""
    out = np.zeros((2, 3, len(EDGES) - 1))
    if not len(rows):
        return out
    a, mi, ma, sol, bd, sc, fc = rows.T; d = mi * mm_px
    f0 = (bd == 0) & (fc <= 0.5); f1 = f0 & (sol >= 0.85) & (fc <= 0.25) & (a <= 0.05 * npx)
    for i, f in enumerate((f0, f1)):
        for j, w in enumerate((np.ones_like(a), a, a * mi)):
            out[i, j] = np.histogram(d[f], EDGES, weights=w[f])[0]
    return out


if SMOKE:
    yy, xx = np.mgrid[:400, :400]; disc = lambda cy, cx, r: (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
    ms = [disc(200, 200, 150)] + [disc(60 + 70 * i, 60 + 70 * j, 12 + 2 * i) for i in range(4) for j in range(4)]
    rows, cov = mask_rows(ms, [0.9] * len(ms)); h = hists(rows, 12.0 / 400, 400 * 400)
    print('masks', len(rows), 'cov %.2f' % cov, '| strict count', h[1, 0].sum(), '| loose count', h[0, 0].sum())
    assert h[1, 0].sum() == 16 and h[0, 0].sum() == 16, 'the big background mask must be rejected, the 16 grains kept'
    c = np.sqrt(EDGES[1:] * EDGES[:-1]); print('count-weighted mean minor mm %.3f (true 0.72-1.08)' % (h[1, 0] * c).sum().__truediv__(16)); print('smoke ok'); sys.exit()

IN = os.path.dirname(first(['/kaggle/input/soil-sand-prep/meta_ss.csv', '/kaggle/input/*/meta_ss.csv', '/kaggle/input/**/meta_ss.csv']))
OUT = '/kaggle/working'
import torch  # noqa: E402
from transformers import pipeline  # noqa: E402

ss = pd.read_csv(f'{IN}/meta_ss.csv'); mc = pd.read_csv(f'{IN}/meta_comp.csv')
ss = ss[[os.path.exists(f'{IN}/tiles/{RT:g}/{k}.jpg') for k in ss.key]]
rng = np.random.default_rng(0)
ss = ss.groupby('sample', group_keys=False).apply(lambda g: g.sample(min(N_SS, len(g)), random_state=0))
te = mc[(mc.R == RT) & (mc.split == 'test')]
te = te.groupby('sample', group_keys=False).apply(lambda g: g.sample(min(N_TEST, len(g)), random_state=0))
J = pd.concat([ss.assign(src='ss')[['key', 'sample', 'src']].astype({'sample': str}), te.assign(src='test')[['key', 'sample', 'src']]], ignore_index=True)
J = J.sample(frac=1, random_state=0).reset_index(drop=True)
print('crops', len(J), J.src.value_counts().to_dict(), '| cuda', torch.cuda.is_available(), flush=True)
gen = pipeline('mask-generation', model='facebook/sam-vit-huge', device=0 if torch.cuda.is_available() else -1)
H, meta, raw, t0 = [], [], [], time.time(); c = int(round(CROP_MM * RT)); mm_px = CROP_MM / UP


def save():
    np.savez_compressed(f'{OUT}/grains.npz', hist=np.array(H), edges=EDGES); pd.DataFrame(meta).to_csv(f'{OUT}/crops.csv', index=False)
    if raw:
        pd.concat(raw).to_csv(f'{OUT}/sample_masks.csv', index=False)


for k, r in J.iterrows():
    try:
        im = Image.open(f'{IN}/tiles/{RT:g}/{r.key}.jpg').convert('RGB'); w, h = im.size; x0, y0 = (w - c) // 2, (h - c) // 2
        im = im.crop((x0, y0, x0 + c, y0 + c)).resize((UP, UP), Image.BICUBIC)
        out = gen(im, points_per_batch=128, points_per_crop=48, pred_iou_thresh=0.86, stability_score_thresh=0.90)
        rows, cov = mask_rows([np.asarray(m, bool) for m in out['masks']], [float(x) for x in out['scores']])
        H.append(hists(rows, mm_px, UP * UP)); meta.append(dict(key=r.key, sample=r['sample'], src=r.src, n=len(rows), cov=cov))
        if len(raw) < 40:
            raw.append(pd.DataFrame(rows, columns=['area', 'minor', 'major', 'solidity', 'border', 'score', 'frac_cov']).assign(key=r.key, src=r.src))
        if k < 6:
            im.save(f'{OUT}/crop_{k}_{r.src}.jpg', quality=85)
    except Exception as e:
        print('FAILED', k, r.key, repr(e)[:200], flush=True)
    if k % 25 == 24 or k == len(J) - 1:
        save(); print(f'{k + 1}/{len(J)} crops, {(time.time() - t0) / (k + 1):.1f} s/crop', flush=True)
    if time.time() - t0 > BUDGET_S:
        print('time budget reached, stopping cleanly'); break
save(); print('done')
