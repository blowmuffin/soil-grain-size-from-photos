"""Grain stereology: segment visible grains, area share by size ~ mass share (Delesse).

Segmentation functions ported from sadamtorres, "Soil PSD - Physics, Not Deep Learning" (Kaggle, Apache 2.0):
multi-scale watershed, coarse grains first, candidates rejected when their inner fine texture is as high as
their surroundings (a sand patch posing as a grain). Unsegmented smooth area = fine matrix.
Run: python -P src/stereo.py <px_per_mm> [train|test|all] [scales_mm comma list]  -> cache/stereo_<px>_<split>.pkl
"""
import os, sys, time
import numpy as np
import pandas as pd
import cv2
from scipy import ndimage as ndi
from skimage.segmentation import watershed
from skimage.morphology import h_maxima
from skimage.measure import regionprops
from multiprocessing import Pool
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from common import photo_index, load_scaled, CACHE, X_MM


def segment_grains(img, ppm, dmin_mm, contrast_thr=0.06, solidity_thr=0.6):
    g = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gn = g / (cv2.GaussianBlur(g, (0, 0), 20 * ppm / 4) + 1e-3)
    gs = cv2.GaussianBlur(gn, (0, 0), max(0.3 * dmin_mm * ppm / 2, 0.6)); loc = cv2.GaussianBlur(gs, (0, 0), 2 * dmin_mm * ppm)
    rmin = max(dmin_mm * ppm / 2, 1.0); bright = ndi.binary_opening(gs > loc, iterations=max(1, int(rmin / 2)))
    dist = ndi.distance_transform_edt(bright); markers, n = ndi.label(h_maxima(dist, max(0.5 * rmin, 0.5)) & (dist >= rmin))
    if n == 0:
        return None
    labk = watershed(-dist, markers, mask=bright); ids = np.arange(1, n + 1)
    dil = ndi.grey_dilation(labk, size=5); outer = (labk == 0) & (dil > 0)
    contrast = ndi.mean(gs, labk, ids) - np.nan_to_num(ndi.mean(np.where(outer, gs, np.nan), dil, ids), nan=1.0)
    keep = np.zeros(n + 1, bool)
    for rp in regionprops(labk):
        if rp.solidity >= solidity_thr and contrast[rp.label - 1] >= contrast_thr and 2 * np.sqrt(rp.area / np.pi) / ppm >= dmin_mm:
            keep[rp.label] = True
    return np.where(keep[labk], labk, 0)


def hf_energy(img, ppm, scale_mm):
    g = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gn = g / (cv2.GaussianBlur(g, (0, 0), 20 * ppm / 4) + 1e-3)
    hf = gn - cv2.GaussianBlur(gn, (0, 0), max(scale_mm * ppm / 4, 0.6))
    return cv2.GaussianBlur(hf * hf, (0, 0), max(scale_mm * ppm / 2, 1.0)) ** 0.5


def segment_multiscale(img, ppm, scales_mm=(8, 2.5, 0.8, 0.25), hf_ratio=0.6):
    H, W_ = img.shape[:2]; free = np.ones((H, W_), bool); grains = []; accepted = np.zeros((H, W_), np.int32); nid = 0
    for si, dmin in enumerate(scales_mm):
        coarse = dmin >= 0.8
        labk = segment_grains(img, ppm, dmin, contrast_thr=0.10 if coarse else 0.05, solidity_thr=0.82 if coarse else 0.6)
        if labk is None:
            continue
        hf = hf_energy(img, ppm, dmin / 4); ids = np.unique(labk); ids = ids[ids > 0]
        if len(ids) == 0:
            continue
        area_all = ndi.sum(np.ones_like(labk), labk, ids); area_free = ndi.sum(free.astype(np.uint8), labk, ids); hf_in = ndi.mean(hf, labk, ids)
        dil = ndi.grey_dilation(labk, size=int(max(3, 0.5 * dmin * ppm)) | 1); ring = (labk == 0) & (dil > 0)
        hf_out = np.nan_to_num(ndi.mean(np.where(ring, hf, np.nan), dil, ids), nan=np.inf)
        dmax = scales_mm[si - 1] * 2.5 if si else 1e9
        for k, i in enumerate(ids):
            if area_free[k] < 0.8 * area_all[k]:
                continue
            d = 2 * np.sqrt(area_all[k] / np.pi) / ppm
            if d < dmin or d > dmax:
                continue
            if si < len(scales_mm) - 1 and hf_in[k] > hf_ratio * hf_out[k]:
                continue
            m = labk == i; nid += 1; accepted[m] = nid; grains.append((d, area_all[k])); free &= ~ndi.binary_dilation(m, iterations=2)
    grains = np.array(grains).reshape(-1, 2); gfin = scales_mm[-1]; hf = hf_energy(img, ppm, gfin)
    near = ndi.binary_dilation(accepted > 0, iterations=int(max(2, 1.5 * gfin * ppm)))
    smooth = hf < np.percentile(hf[accepted > 0], 30) if (accepted > 0).any() else np.ones_like(free)
    return grains, (free & ~near & smooth).mean()


def cumulative_ms(grains, matrix_frac, dmin_mm, shape_factor=0.9):
    """% finer at each support point >= dmin (area-weighted, matrix counted as finer than everything)."""
    d = grains[:, 0] * shape_factor; a = grains[:, 1]; tot = a.sum(); cum = np.full(len(X_MM), np.nan)
    for k, s in enumerate(X_MM):
        if s >= dmin_mm:
            cum[k] = 100 * (matrix_frac + (1 - matrix_frac) * (a[d < s].sum() / tot if tot > 0 else 1.0))
    cum[-1] = 100
    return cum


def tiles(img, ppm, tile_mm, n_tiles):
    H, W_ = img.shape[:2]; T = int(tile_mm * ppm)
    ys = np.linspace(0, max(H - T, 0), max(1, H // T)).astype(int); xs = np.linspace(0, max(W_ - T, 0), max(1, W_ // T)).astype(int)
    return [img[y:y + T, x:x + T] for y, x in [(y, x) for y in ys for x in xs][:n_tiles]]


def one(args):
    path, eff, sample, split, cam, ppm, scales, tile_mm, n_tiles = args
    img = load_scaled(path, eff, ppm); rows = []
    for ti, t in enumerate(tiles(img, ppm, tile_mm, n_tiles)):
        gr, mf = segment_multiscale(t, ppm, scales); cum = cumulative_ms(gr, mf, scales[-1])
        area = t.shape[0] * t.shape[1]; d = gr[:, 0] * 0.9 if len(gr) else np.zeros(0)
        # whole-tile area shares (Delesse with unsegmented area counted as finer): 100 - 100*cov_gt0.63 is an upper bound
        # on % < 0.63 mm, while st_0.63 (renormalised over segmented grains + matrix) is a lower bound
        cov = {f'cov_gt{s}': float(gr[d >= s, 1].sum() / area) if len(gr) else 0.0 for s in (0.63, 2.0, 6.3, 20.0)}
        gcov = float(gr[:, 1].sum() / area) if len(gr) else 0.0
        rows.append(dict(path=path, sample=sample, split=split, cam=cam, ppm=ppm, tile=ti, n=len(gr), matrix=mf, gcov=gcov, **cov,
                         **{f'st_{c:g}': v for c, v in zip(X_MM, cum)}))
    return rows


if __name__ == '__main__':
    ppm = float(sys.argv[1]); which = sys.argv[2] if len(sys.argv) > 2 else 'all'
    scales = tuple(float(s) for s in sys.argv[3].split(',')) if len(sys.argv) > 3 else (8, 2.5)
    idx = photo_index(); idx = idx if which == 'all' else idx[idx.split == which]
    tile_mm = 80 if min(scales) >= 2 else 40
    jobs = [(r.path, r.eff_ppm, r['sample'], r.split, r.cam, min(ppm, r.eff_ppm), scales, tile_mm, 6) for _, r in idx.iterrows()]
    # self-check: the photo must really be resampled to the target scale (an earlier tuple passed the target as eff -> no resize)
    j = max(jobs, key=lambda j: j[1]); im = load_scaled(j[0], j[1], j[5])
    with Image.open(j[0]) as raw:
        w0 = max(raw.size)
    assert abs(max(im.shape[:2]) / (0.64 * w0) - j[5] / j[1]) < 0.02, (im.shape, w0, j[1], j[5])
    t0 = time.time()
    with Pool(6) as p:
        res = p.map(one, jobs, chunksize=1)
    S = pd.DataFrame([r for rs in res for r in rs])
    out = os.path.join(CACHE, f"stereo_{ppm:g}_{which}_{'-'.join(f'{s:g}' for s in scales)}.pkl")
    S.to_pickle(out); print(S.shape, f'{time.time() - t0:.0f}s ->', out)
