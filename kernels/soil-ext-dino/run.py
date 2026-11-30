"""soil-ext-dino (11-29): frozen DINOv2 ViT-S/14 features of whole photos, for the non-sand branch (ledger row 19).
Photos: the competition's (train and test) and the public Kaggle copy of Montreal Photogranulometry v1.0
(thunderdizzle/photogranulometry-soil-images-psd, CC BY 4.0).  Each photo: central crop as src/common.load_scaled,
grey level, resampled to 4.5 and 1.42 px/mm, a regular grid of at most 12 tiles of 224 x 224 px, embedding = class token
+ mean patch token, averaged over the tiles.  CPU only.  Output: feats_dino.pkl (one row per photo and scale).
Local smoke test (random ResNet-18 instead of DINOv2, three competition photos): python -P kernels/soil-ext-dino/run.py smoke
"""
import glob, os, sys, time
import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image, ImageOps

SMOKE = 'smoke' in sys.argv
KAGGLE = os.path.exists('/kaggle/input') and not SMOKE
SCALES = [4.5, 4.5 / 10 ** .5]; C = 224; MAXT = 12
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def first(patterns):
    for p in patterns:
        hits = glob.glob(p, recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError(patterns)


if KAGGLE:
    os.environ['SOIL_DATA'] = os.path.dirname(first(['/kaggle/input/*/Training_labels_updated.csv', '/kaggle/input/*/*/Training_labels_updated.csv', '/kaggle/input/**/Training_labels_updated.csv']))
    os.environ['SOIL_CACHE'] = '/tmp/cache'; os.environ['SOIL_SUBS'] = '/tmp/subs'
    SRC = os.path.dirname(first(['/kaggle/input/*/stereo.py', '/kaggle/input/**/stereo.py'])); OUT = '/kaggle/working'
else:
    SRC = 'D:/kaggle/soil/src'; OUT = os.path.join(os.environ.get('SOIL_SCR', 'D:/kaggle/soil/cache/smoke'), 'ext_dino_smoke')
os.makedirs(OUT, exist_ok=True); sys.path.insert(0, SRC)
from common import photo_index  # noqa: E402

torch.set_num_threads(4); torch.manual_seed(0)
if SMOKE:
    net = torchvision.models.resnet18(weights=None); net.fc = torch.nn.Identity(); net.eval()
    embed = lambda x: net(x)
else:
    net = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14').eval()

    def embed(x):
        o = net.forward_features(x); return torch.cat([o['x_norm_clstoken'], o['x_norm_patchtokens'].mean(1)], 1)


def load_gray(path, eff_ppm, px, crop=0.18):
    """Central crop and rescale as common.load_scaled, then grey level in [0, 1]."""
    with Image.open(path) as im0:
        im = ImageOps.exif_transpose(im0).convert('L')
    w, h = im.size; im = im.crop((int(w * crop), int(h * crop), int(w * (1 - crop)), int(h * (1 - crop)))); s = px / eff_ppm
    im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    if min(im.size) < C:   # a photo smaller than one tile at this scale: enlarge to one tile's height
        k = C / min(im.size); im = im.resize((max(C, round(im.width * k)), max(C, round(im.height * k))), Image.BICUBIC)
    return np.asarray(im, np.float32) / 255


def tiles(a):
    H, W = a.shape; ny, nx = max(1, H // C), max(1, W // C)
    while ny * nx > MAXT:
        if nx >= ny:
            nx -= 1
        else:
            ny -= 1
    ys = np.linspace(0, H - C, ny).astype(int) if ny > 1 else [(H - C) // 2]; xs = np.linspace(0, W - C, nx).astype(int) if nx > 1 else [(W - C) // 2]
    return [a[y:y + C, x:x + C] for y in ys for x in xs]


@torch.no_grad()
def vec(a):
    t = np.stack(tiles(a))[:, None].repeat(3, 1); t = (t - MEAN[None, :, None, None]) / STD[None, :, None, None]
    return np.concatenate([embed(torch.from_numpy(t[i:i + 16]).float()).numpy() for i in range(0, len(t), 16)]).mean(0), len(t)


if __name__ == '__main__':
    t0 = time.time(); idx = photo_index()[['path', 'sample', 'split', 'cam', 'eff_ppm']]
    if SMOKE:
        idx = idx.groupby('split').head(2)
    else:
        IN = os.path.dirname(first(['/kaggle/input/**/images.csv'])); im = pd.read_csv(os.path.join(IN, 'images.csv'), dtype={'sample_id': str})
        ext = pd.DataFrame(dict(path=[os.path.join(IN, 'images', f) for f in im.file], sample='M' + im.sample_id.str.zfill(4), split='ext', cam='Canon R5', eff_ppm=im.px_per_mm.astype(float)))
        idx = pd.concat([idx, ext], ignore_index=True)
    rows = []
    for i, r in enumerate(idx.to_dict('records')):
        for px in SCALES:
            v, n = vec(load_gray(r['path'], r['eff_ppm'], px))
            rows.append(dict(path=os.path.basename(r['path']) if r['split'] == 'ext' else r['path'], sample=r['sample'], split=r['split'], cam=r['cam'], px=round(px, 2), n_tiles=n, **{f'f{k}': float(x) for k, x in enumerate(v)}))
        if i % 50 == 0:
            print(i, len(idx), f'{time.time() - t0:.0f}s', flush=True)
    F = pd.DataFrame(rows); F.to_pickle(os.path.join(OUT, 'feats_dino.pkl'))
    print(F.groupby(['split', 'px']).agg(n=('path', 'size'), tiles=('n_tiles', 'mean')).round(1).to_dict(), F.shape, f'done {time.time() - t0:.0f}s', flush=True)
