"""soil-sand-dinofeat (11-29): the frozen DINOv2 features of soil-sand-dino (ViT-S/14) and soil-sand-dino2 (ViT-B/14),
written to disk, so that the ridge on top of them can be studied locally (insight sweep of 11-28, finding CM-4: the
ridge strength is chosen by leave-one-row-out over near-duplicate rows).  Same tiles, crops, zooms and feature
definition as those two kernels; it also repeats their fit as a cross-check (oof and comp_pred per backbone).

Outputs per backbone a: ss_<a>.npy  (SandSnap tiles x zooms x dim, NaN where the tile is too small for that zoom),
comp_<a>.npy (competition tiles x zooms x dim), oof_14_<a>.csv, comp_pred_<a>.csv; shared: ss_index.csv,
comp_index.csv, zooms.json, metrics.json.
Local smoke test (random ResNet-18 features, no download): python -P kernels/soil-sand-dinofeat/train.py smoke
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
    IN, OUT = f'{SCR}/prep_smoke', f'{SCR}/dinofeat_smoke'
else:
    IN = os.path.dirname(first(['/kaggle/input/soil-sand-prep/meta_ss.csv', '/kaggle/input/*/meta_ss.csv', '/kaggle/input/**/meta_ss.csv'])); OUT = '/kaggle/working'
os.makedirs(OUT, exist_ok=True)
DEV = 'cuda' if torch.cuda.is_available() and not SMOKE else 'cpu'
LAB = ['d10', 'd16', 'd25', 'd50', 'd65', 'd75', 'd84', 'd90']
ZP = norm.ppf(np.array([10, 16, 25, 50, 65, 75, 84, 90]) / 100)
CFG = dict(R=14.0, crop_mm=16.0, zooms_train=(0.7, 0.84, 1.0, 1.19, 1.4), zooms_test=(0.7, 1.4), folds=2 if SMOKE else 5,
           archs=('resnet18-random',) if SMOKE else ('dinov2_vits14', 'dinov2_vitb14'))
ZS = sorted(set(CFG['zooms_train']) | set(CFG['zooms_test'])); ZC = (1.0,) + tuple(CFG['zooms_test'])
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def get_embed(arch):
    if SMOKE:
        net = torchvision.models.resnet18(weights=None); net.fc = torch.nn.Identity(); net = net.to(DEV).eval()
        return lambda x: net(x)
    net = torch.hub.load('facebookresearch/dinov2', arch).to(DEV).eval()

    def embed(x):
        o = net.forward_features(x); return torch.cat([o['x_norm_clstoken'], o['x_norm_patchtokens'].mean(1)], 1)
    return embed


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
def feats(cs, embed):
    if not cs:
        return None
    x = np.stack(cs)[:, None].repeat(3, 1); x = (x - MEAN[None, :, None, None]) / STD[None, :, None, None]
    f = [embed(torch.from_numpy(x[i:i + 32]).float().to(DEV)).float().cpu().numpy() for i in range(0, len(x), 32)]
    return np.concatenate(f).mean(0)        # one vector per tile and zoom


def mk():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 4, 13)))


def cube(keys, zooms, C, embed):
    A = None
    for i, k in enumerate(keys):
        a = load(f'{IN}/tiles/{CFG["R"]:g}/{k}.jpg')
        for j, z in enumerate(zooms):
            v = feats(grid(a, C, z), embed)
            if v is not None:
                if A is None:
                    A = np.full((len(keys), len(zooms), len(v)), np.nan, np.float32)
                A[i, j] = v
    return A


if __name__ == '__main__':
    t0 = time.time(); R = CFG['R']; C = int(round(CFG['crop_mm'] * R)); allm = {}
    ss = pd.read_csv(f'{IN}/meta_ss.csv'); fe = pd.read_csv(f'{IN}/feats.csv'); comp = pd.read_csv(f'{IN}/meta_comp.csv')
    lnq = np.log(ss[LAB].values.astype(float)); ft = np.array([np.polyfit(ZP, r, 1) for r in lnq]); ss['mu'], ss['sig'] = ft[:, 1], ft[:, 0]
    ss['grp'] = np.where(ss.site.str.startswith('tiles_'), 's' + ss['sample'].astype(str), ss.site)
    d = ss.merge(fe[fe.R == R][['key', 'h', 'w']], on='key'); d = d[(d.h >= C) & (d.w >= C)].reset_index(drop=True)
    cw = comp[comp.R == R].merge(fe[fe.R == R][['key', 'h', 'w']], on='key'); cw = cw[(cw.h >= C) & (cw.w >= C)].reset_index(drop=True)
    d.to_csv(f'{OUT}/ss_index.csv', index=False); cw.to_csv(f'{OUT}/comp_index.csv', index=False)
    json.dump(dict(ss=ZS, comp=list(ZC), cfg=CFG), open(f'{OUT}/zooms.json', 'w'))
    zt = [ZS.index(z) for z in CFG['zooms_train']]; z1 = ZS.index(1.0)
    for arch in CFG['archs']:
        torch.manual_seed(0); np.random.seed(0); embed = get_embed(arch)
        A = cube(d.key, ZS, C, embed); np.save(f'{OUT}/ss_{arch}.npy', A)
        print(f'{arch}: SandSnap cube {A.shape}, {int(np.isfinite(A[:, :, 0]).sum())} vectors, {time.time() - t0:.0f}s', flush=True)

        def table(idx):
            k = [(i, j) for i in idx for j in zt if np.isfinite(A[i, j, 0])]
            return np.stack([A[i, j] for i, j in k]), np.array([d.mu[i] + np.log(ZS[j]) for i, j in k])
        oof = np.zeros(len(d)); alphas = []
        for f, (tr, va) in enumerate(GroupKFold(CFG['folds']).split(d, groups=d.grp)):
            m = mk().fit(*table(tr)); oof[va] = m.predict(A[va, z1]); alphas.append(float(m[-1].alpha_))
        o = d.assign(mu_p=oof); S = o.groupby('sample').agg(mu=('mu', 'first'), mu_p=('mu_p', 'mean'))
        allm[arch] = dict(n_samples=len(S), n_tiles=len(d), mae_ln_d50=float((S.mu_p - S.mu).abs().mean()), alphas=alphas)
        print(arch, json.dumps(allm[arch]), flush=True); o.drop(columns=['grp']).to_csv(f'{OUT}/oof_14_{arch}.csv', index=False)
        if len(cw):
            B = cube(cw.key, ZC, C, embed); np.save(f'{OUT}/comp_{arch}.npy', B)
            M = mk().fit(*table(range(len(d)))); c2 = cw.assign(mu_p=M.predict(B[:, 0])); c2.to_csv(f'{OUT}/comp_pred_{arch}.csv', index=False)
            allm[arch]['alpha_all'] = float(M[-1].alpha_)
            print(f'{arch}: competition cube {B.shape}, alpha {M[-1].alpha_:.0f}; test d50:', np.exp(c2[c2.split == 'test'].groupby('sample').mu_p.median()).round(3).to_dict(), flush=True)
        del embed
        if DEV == 'cuda':
            torch.cuda.empty_cache()
    json.dump(dict(cfg=CFG, metrics=allm), open(f'{OUT}/metrics.json', 'w'), indent=1)
    print(f'done {time.time() - t0:.0f}s', flush=True)
