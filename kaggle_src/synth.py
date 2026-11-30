"""Synthetic sand photos with a known grain-size curve (PLAN.md, W2).

Physics: grains are sampled BY MASS from the target curve (lognormal sand + fines) and dropped at random heights in a
slab; the photo sees the top surface (max height field), so coarse grains protrude and fines fill in.
Grain shape: sieve size = intermediate (b) axis x kb; long axis a = b (1 + elong); thickness c = b * flat; angular
outline (random low harmonics); flat-topped height profile (c/2) q^prof. Grains lie flat, so the photo shows a x b,
i.e. projected size > sieve size, as in real sand. Surface segregation (seg): coarse grains ride on top,
fines sink, so the photo over-represents coarse grains vs the bulk sieve curve (seg=0: no segregation).
Look: RGB mineral palette (clear/grey quartz, white, tan feldspar, dark heavy minerals), bright translucent rims,
Lambert + specular shading, cavity occlusion; camera: supersampled render -> PSF -> area downsample to the target
px/mm -> sharpening -> noise -> JPEG. Ground truth = the bulk curve (% finer by mass at the 11 sieve sizes); grains
below one render pixel stay in the truth and are drawn as matrix texture.

python -P src/synth.py  -> self-check + preview PNGs in the scratchpad
"""
import io
import numpy as np
import torch
import torch.nn.functional as Fnn
from PIL import Image
from scipy.stats import norm

PTS = np.array([0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2, 6.3, 20, 63, 200])
PALETTE = np.array([[0.62, 0.62, 0.62],   # clear/grey quartz (looks grey on a dark-ish bed)
                    [0.86, 0.85, 0.82],   # white/milky quartz
                    [0.80, 0.66, 0.50],   # tan feldspar / iron-stained
                    [0.20, 0.20, 0.22]], np.float32)  # dark heavy minerals


def truth_curve(mu, sig, fines):
    """% finer by mass: fines (log-uniform 0.002-0.063 mm) + lognormal sand (ln d50 = mu, spread sig)."""
    ff = np.clip(np.log(PTS / 0.002) / np.log(0.063 / 0.002), 0, 1)
    c = 100 * (fines * ff + (1 - fines) * norm.cdf((np.log(PTS) - mu) / sig))
    c[-1] = 100.0
    return np.maximum.accumulate(c)


def sample_params(rng):
    """Domain-randomised scene: sand curve, grain shape, colours, light, camera."""
    pd_, pt = rng.uniform(0, 0.12), rng.uniform(0, 0.35); pw = rng.uniform(0, 1 - pd_ - pt)
    return dict(mu=np.log(rng.uniform(0.09, 1.3)), sig=rng.uniform(0.18, 0.95), fines=rng.choice([0.0, rng.uniform(0, 0.10)]),
                kb=rng.uniform(1.0, 1.25), elong=rng.uniform(0.1, 0.6), flat=rng.uniform(0.5, 0.9), prof=rng.uniform(0.25, 0.6),
                angular=rng.uniform(0.02, 0.12), seg=rng.uniform(0.0, 1.5), rim=rng.uniform(0.0, 0.35), mottle=rng.uniform(0.0, 0.15),
                pal=np.array([1 - pd_ - pt - pw, pw, pt, pd_]), wb=rng.uniform(0.92, 1.08, 3),
                elev=rng.uniform(35, 88), azim=rng.uniform(0, 360), ambient=rng.uniform(0.3, 0.7), spec=rng.uniform(0, 0.2),
                cavity=rng.uniform(0.4, 1.6), psf=rng.uniform(0.35, 1.1), sharpen=rng.uniform(0, 0.9),
                noise=rng.uniform(0.003, 0.02), jpeg=int(rng.integers(72, 96)), gain=rng.uniform(0.85, 1.15))


def _stencils(Rb, p, rng, nvar=6):
    """nvar random grain footprints with middle-axis radius Rb px: (dy, dx, cap height px, q in (0,1])."""
    out = []
    for _ in range(nvar):
        Ra = Rb * (1 + p['elong'] * rng.uniform(0.3, 1.0)); th = rng.uniform(0, np.pi)
        r = int(np.ceil(Ra * (1 + 3 * p['angular']))); yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
        u = (xx * np.cos(th) + yy * np.sin(th)) / Ra; v = (-xx * np.sin(th) + yy * np.cos(th)) / max(Rb, 0.5)
        phi = np.arctan2(v, u); k = np.arange(2, 6)
        rad = 1 + ((p['angular'] * rng.normal(size=4) / np.sqrt(k - 1))[:, None, None] * np.cos(k[:, None, None] * phi + rng.uniform(0, 2 * np.pi, 4)[:, None, None])).sum(0)
        q = 1 - (u * u + v * v) / np.maximum(rad, 0.3) ** 2
        m = q > 0
        if not m.any():
            m[r, r] = True; q[r, r] = 1.0
        out.append(tuple(torch.from_numpy(a) for a in (yy[m].astype(np.int64), xx[m].astype(np.int64),
                                                        (p['flat'] * Rb * q[m] ** p['prof']).astype(np.float32), q[m].astype(np.float32))))
    return out


def base_params():
    """Mid-range scene for one-knob-at-a-time sweeps (sim-to-real check)."""
    return dict(mu=np.log(0.3), sig=0.4, fines=0.0, kb=1.1, elong=0.35, flat=0.7, prof=0.4, angular=0.07, seg=0.0, rim=0.2,
                mottle=0.07, pal=np.array([0.55, 0.25, 0.15, 0.05]), wb=np.ones(3), elev=60, azim=45, ambient=0.5, spec=0.1,
                cavity=1.0, psf=0.7, sharpen=0.3, noise=0.01, jpeg=88, gain=1.0)


def rescale(img, eff, R):
    """Downsample a native tile (eff px/mm) to R px/mm with the same LANCZOS path as the SandSnap tiles (proc_ss)."""
    im = Image.fromarray(img); s = R / eff
    return np.asarray(im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS))


def render(p, ppm, tile_mm=29.0, ss=2, seed=0, dev='cpu', max_writes=30_000_000):
    """Return (uint8 RGB tile at ppm px/mm, truth % finer at PTS, info). Render the native photo at >= 30 px/mm (ss=1)
    and downsample with rescale(): grains under one render pixel are not drawn, so never render directly at 4.5 px/mm."""
    rng = np.random.default_rng(seed); rp = ppm * ss
    W = int(round(tile_mm * ppm)) * ss; mu, sig = p['mu'], p['sig']
    dmin, dmax = 1.0 / rp, min(12.0, np.exp(mu + 3.2 * sig))       # sieve mm; below 1 render px -> matrix
    H = 3.0 * np.exp(mu + 2.0 * sig)                                 # slab depth (mm) >> surface roughness
    pad = int(np.ceil(dmax * p['kb'] * (1 + p['elong']) * rp / 2)) + 2; Wp = W + 2 * pad
    Z = torch.full((Wp * Wp,), -1e9, device=dev); ID = torch.zeros(Wp * Wp, dtype=torch.int32, device=dev)
    Q = torch.ones(Wp * Wp, device=dev)
    edges = np.exp(np.linspace(np.log(max(dmin, 1e-4)), np.log(dmax), 28))
    vsolid = 0.6 * (Wp / rp) ** 2 * H                               # mm^3 of grains in the slab
    gid, col, drawn, expect = 0, [PALETTE[0]], 0.0, 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        dm = np.sqrt(lo * hi); mass = (1 - p['fines']) * (norm.cdf((np.log(hi) - mu) / sig) - norm.cdf((np.log(lo) - mu) / sig))
        b = dm * p['kb']; vol = np.pi / 6 * b * (1 + 0.65 * p['elong']) * b * b * p['flat']   # mean a = b (1 + 0.65 elong)
        n = rng.poisson(vsolid * mass / vol); drawn += n * vol; expect += vsolid * mass
        if n == 0:
            continue
        st = _stencils(b * rp / 2, p, rng); K = max(len(s[0]) for s in st)
        cy = rng.uniform(0, Wp, n); cx = rng.uniform(0, Wp, n); cz = H * rp * rng.uniform(0, 1, n) ** np.clip(np.exp(-p['seg'] * np.log(dm / np.exp(mu))), 0.05, 20)  # seg>0: coarse on top
        c = PALETTE[rng.choice(4, n, p=p['pal'])] * rng.normal(1, 0.08, (n, 1)) * rng.normal(1, 0.03, (n, 3))
        col.extend(np.clip(c, 0.02, 0.98)); var = rng.integers(0, len(st), n); step = max(1, max_writes // K)
        for c0 in range(0, n, step):
            for v in range(len(st)):
                sel = np.nonzero(var[c0:c0 + step] == v)[0] + c0
                if len(sel) == 0:
                    continue
                oy, ox, hz, qq = (t.to(dev) for t in st[v])
                y = torch.as_tensor(cy[sel], device=dev).round().long()[:, None] + oy[None]
                x = torch.as_tensor(cx[sel], device=dev).round().long()[:, None] + ox[None]
                h = torch.as_tensor(cz[sel], device=dev, dtype=torch.float32)[:, None] + hz[None]
                ok = (y >= 0) & (y < Wp) & (x >= 0) & (x < Wp)
                idx = (y * Wp + x)[ok]; hv = h[ok]
                Z.scatter_reduce_(0, idx, hv, 'amax')
                win = hv >= Z[idx]; iw = idx[win]
                ID[iw] = torch.as_tensor(sel + gid + 1, device=dev, dtype=torch.int32)[:, None].expand_as(h)[ok][win]
                Q[iw] = qq[None].expand_as(h)[ok][win]
        gid += n
    Z = Z.view(Wp, Wp); ID = ID.view(Wp, Wp); Q = Q.view(Wp, Wp)
    bare = Z < -1e8; Z[bare] = 0.0; Q[bare] = 1.0                    # matrix floor where no grain was drawn
    A = torch.as_tensor(np.array(col, np.float32), device=dev)[ID.long()].permute(2, 0, 1)    # 3 x Wp x Wp
    g = torch.Generator(device='cpu').manual_seed(seed)
    tex = torch.randn((1, 1, Wp, Wp), generator=g).to(dev)
    low = Fnn.avg_pool2d(tex, 7, 1, 3, count_include_pad=False)[0, 0] / 0.14                    # mottling inside grains
    A = A * (1 + p['mottle'] * low) * (1 + p['rim'] * torch.exp(-Q / 0.12)) * (1 + 0.15 * p['fines'] * tex[0, 0])
    gy, gx = torch.gradient(Z); gx, gy = gx.clamp(-4, 4), gy.clamp(-4, 4)
    nz = 1 / torch.sqrt(1 + gx ** 2 + gy ** 2); e, az = np.radians(p['elev']), np.radians(p['azim'])
    L = (np.cos(e) * np.cos(az), np.cos(e) * np.sin(az), np.sin(e))
    diff = ((-gx * L[0] - gy * L[1] + L[2]) * nz).clamp(min=0)
    s = max(1.0, 0.5 * np.exp(mu) * rp); k = int(2 * round(2 * s) + 1)
    blur = Fnn.avg_pool2d(Z[None, None], k, 1, k // 2, count_include_pad=False)[0, 0]
    occ = (1 - p['cavity'] * (blur - Z).clamp(min=0) / max(s, 1.0)).clamp(0.25, 1)   # cavities between grains go dark
    hv = torch.tensor([L[0], L[1], L[2] + 1.0]); hv = hv / hv.norm()
    spec = p['spec'] * ((-gx * hv[0] - gy * hv[1] + hv[2]) * nz).clamp(min=0) ** 30
    I = A * ((p['ambient'] + (1 - p['ambient']) * diff) * occ)[None] + spec[None]
    I = (I * torch.as_tensor(p['wb'], dtype=torch.float32, device=dev)[:, None, None])[:, pad:pad + W, pad:pad + W][:, None]
    r = max(1, int(3 * p['psf'] * ss)); xs = torch.arange(-r, r + 1, dtype=torch.float32, device=dev)
    kern = torch.exp(-xs ** 2 / (2 * (p['psf'] * ss) ** 2)); kern = kern / kern.sum()
    I = Fnn.conv2d(Fnn.conv2d(Fnn.pad(I, (r, r, r, r), mode='reflect'), kern.view(1, 1, 1, -1)), kern.view(1, 1, -1, 1))
    I = Fnn.avg_pool2d(I, ss)                                         # camera pixel = area average (3 x 1 x W x W)
    if p['sharpen'] > 0:
        b3 = Fnn.avg_pool2d(Fnn.pad(I, (1, 1, 1, 1), mode='reflect'), 3, 1); I = I + p['sharpen'] * (I - b3)
    I = (p['gain'] * I[:, 0]).clamp(0, 1) ** (1 / 2.2)
    I = I + p['noise'] * torch.randn(I.shape, generator=g).to(dev)
    a8 = (I.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    buf = io.BytesIO(); Image.fromarray(a8).save(buf, 'JPEG', quality=p['jpeg']); buf.seek(0)
    return np.asarray(Image.open(buf).convert('RGB')), truth_curve(mu, sig, p['fines']), dict(drawn_frac=drawn / max(expect, 1e-12), n_grains=gid)


if __name__ == '__main__':
    import time
    out = os.environ.get('SOIL_SCR', 'D:/kaggle/soil/cache/smoke')
    rng = np.random.default_rng(1)
    for i, (d50, sg) in enumerate([(0.30, 0.35), (0.60, 0.6), (0.15, 0.4)]):
        p = sample_params(rng); p.update(mu=np.log(d50), sig=sg)
        t0 = time.time(); img, t, info = render(p, 35.0, tile_mm=12.0, ss=1, seed=i)   # native photo, then downsample
        assert img.shape == (420, 420, 3) and np.all(np.diff(t) >= 0) and t[-1] == 100, img.shape
        assert 0.9 < info['drawn_frac'] < 1.1, info                    # grains drawn carry the target mass (Poisson)
        lo = {R: rescale(img, 35.0, R) for R in (19.5, 14.0, 4.5)}
        assert lo[4.5].shape[0] == round(12 * 4.5) and lo[14.0].shape[0] == 168
        Image.fromarray(img).resize((640, 640), Image.NEAREST).save(f'{out}/synth_{i}.png')
        print(f'd50={d50} sig={sg}: {info["n_grains"]} grains, drawn {info["drawn_frac"]:.3f}, {time.time() - t0:.1f}s, truth 0.2/0.63/2 = {t[4]:.0f}/{t[5]:.0f}/{t[6]:.0f}')
