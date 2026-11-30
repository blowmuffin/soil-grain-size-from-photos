"""v5 (kernels/soil-sand-cnn5, 11-27): sensitivity check of v4's mixture design. Mixture probability 0.7 (was 0.5), blocks
0.6-4.5 mm (was 1-3 mm), area share 0.15-0.85 (was 0.3-0.7), seed 1. If v4 and v5 agree on the test sands, the mixture
route does not hinge on these choices.

v4 (kernels/soil-sand-cnn4, 11-27): v3 plus MIXTURE augmentation. Half of the training crops are block mosaics of two
different SandSnap sands (blocks of 1-3 mm); the label is the percentile set of the area-weighted mixture of their two
log-normal sieve curves. SandSnap beach sands are well sorted (sigma 0.16-0.49); the lab sands are not (0.55). This
teaches the network real-texture examples of poorly sorted sand whose median is finer than its coarse grains suggest,
and gives the sigma head a wider range. Checks: grouped CV on pure SandSnap samples (must not get worse), then the
reading of KK 2-3 against the own-score read (d50 0.348, sigma 0.545) as a diagnostic.

v3 (kernels/soil-sand-cnn3, 11-27): same as soil-sand-cnn v2 plus (a) scale augmentation with the label moved by
ln(zoom) (physically exact; widens the d50 range and counters shrinkage to the middle), (b) stronger photo-style
augmentation (blur, unsharp mask, contrast curve). Question: does the lab-photo coarse bias on KK 2-3 (reads 0.54 mm,
own-score read 0.35) come from the model (then this moves it) or from the sand surface (then it stays)?

Kaggle GPU kernel: CNN on SandSnap sieved sands (tiles from soil-sand-prep) -> lognormal grain-size curve of the
sand (mu = ln d50, sigma), grouped CV against a constant baseline, then predictions for the competition windows.

At R = 14 / 10 px/mm the model predicts the test sands; at R = 4.5 it is also applied to the 24 training soils
(same lab setup as test) as a transfer check against their sieve labels.
Local smoke test: python -P kernels/soil-sand-cnn/train.py smoke
"""
import glob, json, os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from scipy import ndimage as ndi
from scipy.stats import norm
from sklearn.model_selection import GroupKFold

SMOKE = 'smoke' in sys.argv
SCR = os.environ.get('SOIL_SCR', 'D:/kaggle/soil/cache/smoke')


def first(patterns):
    for p in patterns:
        hits = glob.glob(p, recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError(patterns)


if SMOKE:
    IN, OUT, LABELS = f'{SCR}/prep_smoke', f'{SCR}/cnn_smoke', 'D:/kaggle/soil/data/Training_labels_updated.csv'
else:
    IN = os.path.dirname(first(['/kaggle/input/soil-sand-prep/meta_ss.csv', '/kaggle/input/*/meta_ss.csv', '/kaggle/input/**/meta_ss.csv']))
    OUT = '/kaggle/working'
    LABELS = first(['/kaggle/input/*/Training_labels_updated.csv', '/kaggle/input/**/Training_labels_updated.csv'])
os.makedirs(OUT, exist_ok=True)
try:
    sys.path.insert(0, 'D:/kaggle/soil/src' if SMOKE else os.path.dirname(first(['/kaggle/input/**/synth.py'])))
    import synth as SYNTH
except Exception as e:  # synthetic grid is optional
    print('no synth:', repr(e)); SYNTH = None
DEV = 'cuda' if torch.cuda.is_available() and not SMOKE else 'cpu'
LAB = ['d10', 'd16', 'd25', 'd50', 'd65', 'd75', 'd84', 'd90']
ZP = norm.ppf(np.array([10, 16, 25, 50, 65, 75, 84, 90]) / 100)
CFG = dict(res=(14.0,), zooms=(0.7, 1.4), arch='resnet18', epochs=1 if SMOKE else 18, bs=32, lr=3e-4, wd=1e-4, folds=2 if SMOKE else 5, crop_mm=16.0, seed=1)
PTS = np.array([0.063, 0.2, 0.63, 2.0])
torch.manual_seed(CFG['seed']); np.random.seed(CFG['seed'])


def prep(path, zoom=1.0):
    """Grey, illumination-flattened (as feats.py), z-scored: removes colour / exposure differences between domains.
    path: file or PIL image; zoom != 1 resamples first (LANCZOS) for the scale-response test."""
    im = (path if isinstance(path, Image.Image) else Image.open(path)).convert('L')
    if zoom != 1.0:
        im = im.resize((round(im.width * zoom), round(im.height * zoom)), Image.LANCZOS)
    a = np.asarray(im, np.float32)
    a = a / (ndi.gaussian_filter(a, 30) + 1e-3)
    return ((a - a.mean()) / (a.std() + 1e-6)).astype(np.float32)


def model(mu0, sig0):
    m = torchvision.models.resnet18(weights=None if SMOKE else 'IMAGENET1K_V1')
    m.fc = nn.Linear(m.fc.in_features, 2)
    with torch.no_grad():  # start at the training mean curve
        m.fc.weight.mul_(0.01); m.fc.bias.copy_(torch.tensor([mu0, np.log(np.expm1(max(sig0 - 0.05, 1e-3)))]))
    return m.to(DEV)


def head(out):
    return out[:, 0], nn.functional.softplus(out[:, 1]) + 0.05


def crops(a, C, train):
    H, W = a.shape
    if train:
        z = float(np.exp(np.random.uniform(np.log(0.7), np.log(1.4)))); Cs = int(min(H, W, round(C / z))); z = C / Cs   # zoom: grains look z x larger
        y, x = np.random.randint(0, H - Cs + 1), np.random.randint(0, W - Cs + 1); c = a[y:y + Cs, x:x + Cs]
        if Cs != C:
            c = np.asarray(Image.fromarray(np.ascontiguousarray(c)).resize((C, C), Image.BICUBIC), np.float32)
        if np.random.rand() < .5: c = c[:, ::-1]
        c = np.rot90(c, np.random.randint(4))
        u = np.random.rand()
        if u < .45: c = ndi.gaussian_filter(c, np.random.uniform(0.3, 1.8))
        elif u < .70: c = c + np.random.uniform(0.5, 1.5) * (c - ndi.gaussian_filter(c, 1.0))
        if np.random.rand() < .5: c = np.sign(c) * np.abs(c) ** np.random.uniform(0.7, 1.4)
        c = c * np.random.uniform(0.8, 1.25) + np.random.normal(0, 0.05, c.shape)
        return [(c - c.mean()) / (c.std() + 1e-6)], float(np.log(z))
    ys = np.linspace(0, H - C, 3).astype(int); xs = np.linspace(0, W - C, 3).astype(int)
    return [a[y:y + C, x:x + C] for y in ys for x in xs]


LNG = np.linspace(np.log(0.02), np.log(6.0), 600); PQ = np.array([10, 16, 25, 50, 65, 75, 84, 90]) / 100


def mix_item(X, Y, i, C):
    """One training item: plain crop of sample i, or (p = 0.5) a block mosaic with another sample and the mixture label."""
    (c1,), z1 = crops(X[i], C, True); y = Y[i, 2:] + z1
    if np.random.rand() < 0.7:
        j = np.random.randint(len(X)); (c2,), z2 = crops(X[j], C, True)
        b = np.random.randint(8, 64); n = C // b + 1
        m = np.kron(np.random.rand(n, n) < np.random.uniform(0.15, 0.85), np.ones((b, b), bool))[:C, :C]
        p = float(m.mean()); c = np.where(m, c1, c2); c1 = (c - c.mean()) / (c.std() + 1e-6)
        cdf = p * norm.cdf((LNG - (Y[i, 0] + z1)) / Y[i, 1]) + (1 - p) * norm.cdf((LNG - (Y[j, 0] + z2)) / Y[j, 1])
        y = np.interp(PQ, cdf, LNG)
    return c1, y


def batch(cs):
    return torch.from_numpy(np.stack([np.ascontiguousarray(c) for c in cs])[:, None].repeat(3, 1)).float().to(DEV)


def fit(X, Y, C):
    mu0, sig0 = Y[:, 0].mean(), Y[:, 1].mean(); m = model(mu0, sig0)
    opt = torch.optim.AdamW(m.parameters(), lr=CFG['lr'], weight_decay=CFG['wd'])
    steps = CFG['epochs'] * max(1, len(X) // CFG['bs']); sch = torch.optim.lr_scheduler.OneCycleLR(opt, CFG['lr'], total_steps=steps)
    z = torch.tensor(ZP, dtype=torch.float32, device=DEV); scaler = torch.amp.GradScaler(enabled=DEV == 'cuda'); m.train()
    for _ in range(steps):
        ii = np.random.randint(0, len(X), CFG['bs'])
        cz = [mix_item(X, Y, i, C) for i in ii]; xb = batch([c[0] for c in cz])
        yb = torch.tensor(np.array([c[1] for c in cz]), dtype=torch.float32, device=DEV)  # ln percentiles (zoom-shifted, mixtures)
        with torch.autocast(DEV, enabled=DEV == 'cuda'):
            mu, sg = head(m(xb).float())
        loss = (mu[:, None] + sg[:, None] * z - yb).abs().mean()
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
    return m.eval()


@torch.no_grad()
def predict(m, X, C):
    out = []
    for a in X:
        cs = crops(a, C, False); cs = cs + [c[:, ::-1] for c in cs]
        mu, sg = head(m(batch([(c - c.mean()) / (c.std() + 1e-6) for c in cs])).float())
        out.append((mu.mean().item(), sg.mean().item()))
    return np.array(out)


def Fx(mu, sg, x):
    return 100 * norm.cdf((np.log(x)[None, :] - np.asarray(mu)[:, None]) / np.asarray(sg)[:, None])


def sand_emd(t, p):  # log-weighted EMD over 0.063-2 mm (the sand part of the metric)
    e = np.abs(t - p); dx = np.diff(np.log10(PTS))
    return ((e[:, :-1] + e[:, 1:]) / 2 * dx).sum(1)


if __name__ == '__main__':
    t0 = time.time()
    ss = pd.read_csv(f'{IN}/meta_ss.csv'); fe = pd.read_csv(f'{IN}/feats.csv'); comp = pd.read_csv(f'{IN}/meta_comp.csv')
    lnq = np.log(ss[LAB].values.astype(float)); fit_ = np.array([np.polyfit(ZP, r, 1) for r in lnq])   # ln d = mu + sigma z
    ss['mu'], ss['sig'] = fit_[:, 1], fit_[:, 0]
    ss['grp'] = np.where(ss.site.str.startswith('tiles_'), 's' + ss['sample'].astype(str), ss.site)  # set1 folder = 66 samples
    Ylab = pd.read_csv(LABELS).set_index('sample_id')
    res, metrics, zoom_rows = [], {}, []
    for R in CFG['res']:
        C = int(round(CFG['crop_mm'] * R)); fr = fe[fe.R == R]
        d = ss.merge(fr[['key', 'h', 'w']], on='key'); d = d[(d.h >= C) & (d.w >= C)].reset_index(drop=True)
        if d['sample'].nunique() < 4:
            continue
        X = [prep(f'{IN}/tiles/{R:g}/{k}.jpg') for k in d.key]
        Y = np.column_stack([d.mu, d.sig, np.log(d[LAB].values.astype(float))])
        oof = np.zeros((len(d), 2)); base = np.zeros((len(d), 2)); models = []
        for f, (tr, va) in enumerate(GroupKFold(CFG['folds']).split(X, groups=d.grp)):
            m = fit([X[i] for i in tr], Y[tr], C); models.append(m)
            oof[va] = predict(m, [X[i] for i in va], C)
            torch.save(m.state_dict(), f'{OUT}/cnn_R{R:g}_fold{f}.pt')
            for z in CFG['zooms']:   # scale response on held-out tiles: ideal d(mu) = ln z
                ok = [i for i in va if min(d.h[i], d.w[i]) * z >= C]
                zoom_rows.extend(dict(key=d.key[i], src='ss', R=R, zoom=z, mu_p=v[0], mu_p1=oof[i, 0]) for i, v in
                                 zip(ok, predict(m, [prep(f'{IN}/tiles/{R:g}/{d.key[i]}.jpg', z) for i in ok], C)))
            sm = d.iloc[tr].groupby('sample')[['mu', 'sig']].first().mean()   # constant: mean training sample
            base[va] = sm.values
            print(f'R={R:g} fold {f}: {len(tr)} tr / {len(va)} va tiles, {time.time() - t0:.0f}s', flush=True)
        d['mu_p'], d['sig_p'], d['mu_c'], d['sig_c'] = oof[:, 0], oof[:, 1], base[:, 0], base[:, 1]
        S = d.groupby('sample').agg(mu=('mu', 'first'), sig=('sig', 'first'), mu_p=('mu_p', 'mean'), sig_p=('sig_p', 'mean'),
                                    mu_c=('mu_c', 'mean'), sig_c=('sig_c', 'mean'))
        T, P, B = Fx(S.mu, S.sig, PTS), Fx(S.mu_p, S.sig_p, PTS), Fx(S.mu_c, S.sig_c, PTS)
        metrics[f'{R:g}'] = dict(n_samples=len(S), n_tiles=len(d), mae_ln_d50=float((S.mu_p - S.mu).abs().mean()),
                                 mae_ln_d50_const=float((S.mu_c - S.mu).abs().mean()), r_mu=float(np.corrcoef(S.mu, S.mu_p)[0, 1]),
                                 sand_emd=float(sand_emd(T, P).mean()), sand_emd_const=float(sand_emd(T, B).mean()),
                                 mae_F063=float(np.abs(T[:, 2] - P[:, 2]).mean()), mae_F063_const=float(np.abs(T[:, 2] - B[:, 2]).mean()),
                                 mae_F02=float(np.abs(T[:, 1] - P[:, 1]).mean()), mae_F02_const=float(np.abs(T[:, 1] - B[:, 1]).mean()))
        print(R, json.dumps(metrics[f'{R:g}']), flush=True)
        d.drop(columns=['grp']).to_csv(f'{OUT}/oof_{R:g}.csv', index=False)
        # competition windows at this R: average of the fold models
        cw = comp[comp.R == R].merge(fe[fe.R == R][['key', 'h', 'w']], on='key'); cw = cw[(cw.h >= C) & (cw.w >= C)].reset_index(drop=True)
        if len(cw):
            Xc = [prep(f'{IN}/tiles/{R:g}/{k}.jpg') for k in cw.key]
            pc = np.mean([predict(m, Xc, C) for m in models], 0); cw['mu_p'], cw['sig_p'] = pc[:, 0], pc[:, 1]
            res.append(cw)
            te = cw[cw.split == 'test'].reset_index(drop=True)
            for z in CFG['zooms']:
                ok = [i for i in range(len(te)) if min(te.h[i], te.w[i]) * z >= C]
                pz = np.mean([predict(m, [prep(f'{IN}/tiles/{R:g}/{te.key[i]}.jpg', z) for i in ok], C) for m in models], 0)
                zoom_rows.extend(dict(key=te.key[i], sample=te['sample'][i], src='test', R=R, zoom=z, mu_p=v[0], mu_p1=te.mu_p[i]) for i, v in zip(ok, pz))
            if SYNTH is not None:   # differential sorting response on synthetic tiles (renderer fails the texture centroid)
                rows = []
                for d50 in (0.2, 0.25, 0.3, 0.4, 0.5):
                    for sg in (0.33, 0.56):
                        for seed in range(1 if SMOKE else 4):
                            q = SYNTH.base_params(); q.update(mu=np.log(d50), sig=sg, seg=1.0, kb=1.25, elong=0.6, psf=1.3)
                            img, _, _ = SYNTH.render(q, 35.0, tile_mm=17.0 if SMOKE else 29.0, ss=1, seed=seed)
                            v = np.mean([predict(m, [prep(Image.fromarray(SYNTH.rescale(img, 35.0, R)))], C)[0] for m in models], 0)
                            rows.append(dict(R=R, d50=d50, sig=sg, seed=seed, mu_p=v[0], sig_p=v[1]))
                pd.DataFrame(rows).to_csv(f'{OUT}/synth_pred_{R:g}.csv', index=False)
                print('synth', pd.DataFrame(rows).groupby(['d50', 'sig'])[['mu_p', 'sig_p']].mean().round(3).to_dict(), flush=True)
            tr_ = cw[cw.split == 'train'].groupby('sample')[['mu_p', 'sig_p']].mean()
            if len(tr_):  # transfer check on lab photos: sand fraction (fines removed) at 0.2 / 0.63 mm vs sieve labels
                lab = Ylab.loc[tr_.index]; f063 = lab['0.063'].values[:, None]
                Ts = 100 * (lab[['0.2', '0.63']].values - f063) / (100 - f063).clip(1e-6)
                Ps = Fx(tr_.mu_p, tr_.sig_p, np.array([0.2, 0.63])); sandy = (lab['2'] >= 80).values
                metrics[f'{R:g}_train_transfer'] = dict(n=int(sandy.sum()), mae_Fs02=float(np.abs(Ts - Ps)[sandy, 0].mean()),
                                                        mae_Fs063=float(np.abs(Ts - Ps)[sandy, 1].mean()),
                                                        per_soil={s: [round(float(a), 1) for a in (*Ts[i], *Ps[i])] for i, s in enumerate(tr_.index) if sandy[i]})
                print('transfer', json.dumps(metrics[f'{R:g}_train_transfer']), flush=True)
    if res:
        pd.concat(res).to_csv(f'{OUT}/comp_pred.csv', index=False)
    if zoom_rows:
        Zr = pd.DataFrame(zoom_rows); Zr.to_csv(f'{OUT}/zoom.csv', index=False)
        Zr['slope'] = (Zr.mu_p - Zr.mu_p1) / np.log(Zr.zoom)
        print('zoom slope (ideal 1):', Zr.groupby(['src', 'zoom']).slope.median().round(2).to_dict(), flush=True)
    json.dump(dict(cfg=CFG, metrics=metrics), open(f'{OUT}/metrics.json', 'w'), indent=1)
    print(f'done {time.time() - t0:.0f}s', flush=True)
