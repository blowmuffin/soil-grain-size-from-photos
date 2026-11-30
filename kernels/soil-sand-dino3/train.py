"""soil-sand-dino3 (11-28): same as soil-sand-dino with the ViT-L/14 backbone: a third backbone for the DINO family (SandSnap CV: ViT-S 0.126, ViT-B 0.118) and a third reading of KK 2-2 / 2-3.

soil-sand-dino (11-27): a second, independent model family for the sand d50.
Frozen DINOv2 ViT-S/14 features (CLS + mean patch token) of 16 mm crops at 14 px/mm -> ridge on ln d50, trained on
SandSnap sieved sands with scale augmentation (crop resampled by z, label moved by ln z), GroupKFold by site.
Nothing is fine-tuned, so its errors are not those of the ResNet regressions (soil-sand-cnn*). Question: does a
different family also read KK 2-2 / KK 2-3 coarse (CNN ensemble 0.49 / 0.60 mm) and BS6-3 near 0.35?
Outputs as the CNN kernels: oof_14.csv, comp_pred.csv (mu_p; sig_p = training mean), zoom.csv, metrics.json.
Local smoke test (random ResNet-18 features instead of DINOv2, no download): python -P kernels/soil-sand-dino/train.py smoke
"""
import glob, json, os, sys, time
import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image
from scipy.stats import norm
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SMOKE = 'smoke' in sys.argv
SCR = os.environ.get('SOIL_SCR', 'D:/kaggle/soil/cache/smoke')


def first(patterns):
    for p in patterns:
        hits = glob.glob(p, recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError(patterns)


if SMOKE:
    IN, OUT = f'{SCR}/prep_smoke', f'{SCR}/dino_smoke'
else:
    IN = os.path.dirname(first(['/kaggle/input/soil-sand-prep/meta_ss.csv', '/kaggle/input/*/meta_ss.csv', '/kaggle/input/**/meta_ss.csv'])); OUT = '/kaggle/working'
os.makedirs(OUT, exist_ok=True)
DEV = 'cuda' if torch.cuda.is_available() and not SMOKE else 'cpu'
LAB = ['d10', 'd16', 'd25', 'd50', 'd65', 'd75', 'd84', 'd90']
ZP = norm.ppf(np.array([10, 16, 25, 50, 65, 75, 84, 90]) / 100)
CFG = dict(R=14.0, crop_mm=16.0, zooms_train=(0.7, 0.84, 1.0, 1.19, 1.4), zooms_test=(0.7, 1.4), folds=2 if SMOKE else 5, arch='resnet18-random' if SMOKE else 'dinov2_vitl14')
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
torch.manual_seed(0); np.random.seed(0)

if SMOKE:
    net = torchvision.models.resnet18(weights=None); net.fc = torch.nn.Identity()

    def embed(x):
        return net(x)
else:
    net = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14')

    def embed(x):
        o = net.forward_features(x); return torch.cat([o['x_norm_clstoken'], o['x_norm_patchtokens'].mean(1)], 1)
net = net.to(DEV).eval()


def load(path):
    return np.asarray(Image.open(path).convert('L'), np.float32) / 255.0


def grid(a, C, zoom=1.0):
    """3 x 3 crops; zoom z: take a C / z window and resample it to C (grains look z times larger)."""
    Cs = int(round(C / zoom)); H, W = a.shape
    if min(H, W) < Cs:
        return []
    out = []
    for y in np.linspace(0, H - Cs, 3).astype(int):
        for x in np.linspace(0, W - Cs, 3).astype(int):
            c = a[y:y + Cs, x:x + Cs]
            if Cs != C:
                c = np.asarray(Image.fromarray((c * 255).astype(np.uint8)).resize((C, C), Image.BICUBIC), np.float32) / 255.0
            out.append(c)
    return out


@torch.no_grad()
def feats(cs):
    if not cs:
        return None
    x = np.stack(cs)[:, None].repeat(3, 1); x = (x - MEAN[None, :, None, None]) / STD[None, :, None, None]
    f = [embed(torch.from_numpy(x[i:i + 32]).float().to(DEV)).float().cpu().numpy() for i in range(0, len(x), 32)]
    return np.concatenate(f).mean(0)        # one vector per tile and zoom


def mk():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 4, 13)))


if __name__ == '__main__':
    t0 = time.time(); R = CFG['R']; C = int(round(CFG['crop_mm'] * R))
    ss = pd.read_csv(f'{IN}/meta_ss.csv'); fe = pd.read_csv(f'{IN}/feats.csv'); comp = pd.read_csv(f'{IN}/meta_comp.csv')
    lnq = np.log(ss[LAB].values.astype(float)); ft = np.array([np.polyfit(ZP, r, 1) for r in lnq]); ss['mu'], ss['sig'] = ft[:, 1], ft[:, 0]
    ss['grp'] = np.where(ss.site.str.startswith('tiles_'), 's' + ss['sample'].astype(str), ss.site)
    d = ss.merge(fe[fe.R == R][['key', 'h', 'w']], on='key'); d = d[(d.h >= C) & (d.w >= C)].reset_index(drop=True)
    Z = sorted(set(CFG['zooms_train']) | set(CFG['zooms_test'])); F = {}
    for i, k in enumerate(d.key):
        a = load(f'{IN}/tiles/{R:g}/{k}.jpg')
        for z in Z:
            v = feats(grid(a, C, z))
            if v is not None:
                F[(i, z)] = v
    print(f'features: {len(F)} tile-zoom vectors, dim {len(next(iter(F.values())))}, {time.time() - t0:.0f}s', flush=True)

    def table(idx, zooms):
        keys = [(i, z) for i in idx for z in zooms if (i, z) in F]
        return np.stack([F[k] for k in keys]), np.array([d.mu[i] + np.log(z) for i, z in keys])

    oof = np.zeros(len(d)); base = np.zeros(len(d)); zoom_rows = []
    for f, (tr, va) in enumerate(GroupKFold(CFG['folds']).split(d, groups=d.grp)):
        Xtr, ytr = table(tr, CFG['zooms_train']); m = mk().fit(Xtr, ytr)
        oof[va] = m.predict(np.stack([F[(i, 1.0)] for i in va])); base[va] = d.iloc[tr].groupby('sample').mu.first().mean()
        for z in CFG['zooms_test']:
            ok = [i for i in va if (i, z) in F]
            if ok:
                zoom_rows.extend(dict(key=d.key[i], src='ss', R=R, zoom=z, mu_p=p, mu_p1=oof[i]) for i, p in zip(ok, m.predict(np.stack([F[(i, z)] for i in ok]))))
        print(f'fold {f}: {len(tr)} / {len(va)} tiles, alpha {m[-1].alpha_:.0f}, {time.time() - t0:.0f}s', flush=True)
    d['mu_p'], d['sig_p'], d['mu_c'] = oof, d.sig.mean(), base
    S = d.groupby('sample').agg(mu=('mu', 'first'), mu_p=('mu_p', 'mean'), mu_c=('mu_c', 'mean'))
    metrics = dict(n_samples=len(S), n_tiles=len(d), mae_ln_d50=float((S.mu_p - S.mu).abs().mean()), mae_ln_d50_const=float((S.mu_c - S.mu).abs().mean()),
                   r_mu=float(np.corrcoef(S.mu, S.mu_p)[0, 1]), slope=float(np.polyfit(S.mu, S.mu_p, 1)[0]))
    print(json.dumps(metrics), flush=True); d.drop(columns=['grp']).to_csv(f'{OUT}/oof_{R:g}.csv', index=False)
    Xall, yall = table(range(len(d)), CFG['zooms_train']); M = mk().fit(Xall, yall)
    cw = comp[comp.R == R].merge(fe[fe.R == R][['key', 'h', 'w']], on='key'); cw = cw[(cw.h >= C) & (cw.w >= C)].reset_index(drop=True)
    if len(cw):
        G = {}
        for i, k in enumerate(cw.key):
            a = load(f'{IN}/tiles/{R:g}/{k}.jpg')
            for z in (1.0,) + tuple(CFG['zooms_test']):
                v = feats(grid(a, C, z))
                if v is not None:
                    G[(i, z)] = v
        cw['mu_p'] = M.predict(np.stack([G[(i, 1.0)] for i in range(len(cw))])); cw['sig_p'] = d.sig.mean()
        cw.to_csv(f'{OUT}/comp_pred.csv', index=False)
        for z in CFG['zooms_test']:
            ok = [i for i in range(len(cw)) if (i, z) in G and cw.split[i] == 'test']
            if ok:
                zoom_rows.extend(dict(key=cw.key[i], sample=cw['sample'][i], src='test', R=R, zoom=z, mu_p=p, mu_p1=cw.mu_p[i]) for i, p in zip(ok, M.predict(np.stack([G[(i, z)] for i in ok]))))
        te = cw[cw.split == 'test'].groupby('sample').mu_p.median()
        print('test d50:', np.exp(te).round(3).to_dict(), flush=True)
    if zoom_rows:
        Zr = pd.DataFrame(zoom_rows); Zr.to_csv(f'{OUT}/zoom.csv', index=False); Zr['slope'] = (Zr.mu_p - Zr.mu_p1) / np.log(Zr.zoom)
        print('zoom slope (ideal 1):', Zr.groupby(['src', 'zoom']).slope.median().round(2).to_dict(), flush=True)
    json.dump(dict(cfg=CFG, metrics={f'{R:g}': metrics}), open(f'{OUT}/metrics.json', 'w'), indent=1)
    print(f'done {time.time() - t0:.0f}s', flush=True)
