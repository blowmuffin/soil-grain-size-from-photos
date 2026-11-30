"""Gate check for the ViT-L kernel (soil-sand-dino3; PREDICTIONS.md row 10, amended 11-28 08:10 IST after debate 1 and
BEFORE the kernel's output was fetched or read). Diagnostic only: reads cache/kaggle_dino*/ and cache/kaggle_cnn*/,
writes cache/dino3_gate.csv. Changes no build file.
python -P research/scripts_2026-11-28/dino3_gate.py
Gate (all four must hold; every parameter is fixed here, nothing is tuned after the result):
  a) ViT-L alone: SandSnap grouped-CV MAE of ln d50 <= 0.118
  b) mean of ViT-S, ViT-B, ViT-L <= 0.112 (two backbones: 0.116)
  c) the gain is beyond noise: paired bootstrap over sites (4000 draws, seed 0) of MAE(three) - MAE(two),
     upper end of the 90 % interval < 0
  d) the pair is not weakened (form d2 of debate 1, the Fable seat's statistic): on 20 000 private-like sets drawn from
     SandSnap (2 sites x 3 samples, sites with equal chance, seed 0) the mean of min(loss of the CNN-family file,
     loss of the DINO-family file) does not rise when the DINO family gets the third backbone:  d2 <= 0
Printed for information only (not part of the gate): how much the gap between the two families' readings shrinks on the
two sand-routed test soils where they differ most.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, 'src')
from common import CACHE

D2 = ['dino', 'dino2']; D3 = D2 + ['dino3']; CNN = ['cnn', 'cnn3', 'cnn4', 'cnn5', 'cnn6', 'cnn7']; PTS = 39.0 / 7
if not os.path.exists(os.path.join(CACHE, 'kaggle_dino3', 'oof_14.csv')):
    sys.exit('cache/kaggle_dino3/oof_14.csv is missing: the kernel output has not been fetched')
oof = lambda v: pd.read_csv(os.path.join(CACHE, f'kaggle_{v}', 'oof_14.csv'))
med = pd.DataFrame({v: oof(v).groupby('sample').mu_p.median() for v in D3 + CNN})
g0 = oof('cnn3').groupby('sample').agg(mu=('mu', 'first'), site=('site', 'first'))
D = med.join(g0).dropna(); y = D.mu.values; sites = D.site.values
A = {'ViT-S': np.abs(D.dino.values - y), 'ViT-B': np.abs(D.dino2.values - y), 'ViT-L': np.abs(D.dino3.values - y),
     'two': np.abs(D[D2].mean(axis=1).values - y), 'three': np.abs(D[D3].mean(axis=1).values - y), 'cnn': np.abs(D[CNN].mean(axis=1).values - y)}

# c) paired bootstrap over sites
rng = np.random.default_rng(0); us = np.unique(sites); idx = {s: np.where(sites == s)[0] for s in us}; diff = []
for _ in range(4000):
    pick = np.concatenate([idx[s] for s in rng.choice(us, len(us))]); diff.append(A['three'][pick].mean() - A['two'][pick].mean())
lo, hi = np.percentile(diff, [5, 95])

# d) best-of-two loss on private-like sets (same construction as research/notes/debate_2026-11-28/fable_r2_gate.py)
code = pd.factorize(sites)[0]; n = code.max() + 1; order = np.argsort(code, kind='stable'); cnt = np.bincount(code, minlength=n); off = np.cumsum(cnt) - cnt
def draw(site_ids, N, r):
    m = len(site_ids); p1 = r.integers(0, m, N); p2 = (p1 + r.integers(1, m, N)) % m; out = []
    for p in (p1, p2):
        s = site_ids[p]; out.append(order[off[s][:, None] + np.floor(r.random((N, 3)) * cnt[s][:, None]).astype(int)])
    return np.concatenate(out, axis=1)
pair = lambda k, P: np.minimum(A['cnn'][P].sum(axis=1), A[k][P].sum(axis=1)).mean()
P0 = draw(np.arange(n), 20000, np.random.default_rng(0)); d2 = (pair('three', P0) - pair('two', P0)) * PTS
r1 = np.random.default_rng(1); bs = np.array([(lambda P: pair('three', P) - pair('two', P))(draw(r1.integers(0, n, n), 4000, r1)) for _ in range(300)]) * PTS
dlo, dhi = np.percentile(bs, [5, 95])

# readings of the sand-routed test soils (the router's list, not names)
RT = pd.read_csv(os.path.join(CACHE, 'route_test.csv')).set_index('sample'); sands = RT.index[RT.sand == 1]
def test_read(v):
    c = pd.read_csv(os.path.join(CACHE, f'kaggle_{v}', 'comp_pred.csv')); c = c[(c.split == 'test') & (c.R == 14.0)]
    return c.groupby('sample').mu_p.median().reindex(sands)
T = pd.DataFrame({v: test_read(v) for v in D3 + CNN})
T['cnn_family'] = T[CNN].mean(axis=1); T['dino_two'] = T[D2].mean(axis=1); T['dino_three'] = T[D3].mean(axis=1)
gap2 = (T.dino_two - T.cnn_family).abs(); gap3 = (T.dino_three - T.cnn_family).abs(); top = gap2.sort_values().index[-2:]
shrink = 1 - gap3[top].sum() / gap2[top].sum()

a = A['ViT-L'].mean() <= 0.118; b = A['three'].mean() <= 0.112; c = hi < 0; d = d2 <= 0
print(f'n = {len(D)} samples, {len(us)} sites (sizes {cnt.min()}-{cnt.max()})')
print('MAE ln d50: ' + ' | '.join(f'{k} {v.mean():.4f}' for k, v in A.items()))
print(f'c) paired site bootstrap, MAE(three) - MAE(two): mean {np.mean(diff):+.4f}, 90 % interval {lo:+.4f} to {hi:+.4f}')
print(f'd) best-of-two loss on private-like sets: current pair {pair("two", P0) * PTS:.2f} points, with three backbones {pair("three", P0) * PTS:.2f}; d2 = {d2:+.3f} (90 % interval {dlo:+.3f} to {dhi:+.3f})')
print(f'info: gap to the CNN family on the two most-disputed sands: {gap2[top].sum():.3f} ln -> {gap3[top].sum():.3f} ln (shrinks by {100 * shrink:.0f} %)')
print(f'GATE: a) alone <= 0.118: {a} | b) three <= 0.112: {b} | c) beyond noise: {c} | d) pair not weakened: {d}  ->  {"PASS" if a and b and c and d else "FAIL"}')
show = T[['dino', 'dino2', 'dino3', 'dino_two', 'dino_three', 'cnn_family']].round(3)
show['mm_two'] = np.exp(T.dino_two).round(3); show['mm_three'] = np.exp(T.dino_three).round(3); show['mm_cnn'] = np.exp(T.cnn_family).round(3)
print('ln d50 of the sand-routed test soils:'); print(show.to_string())
show.to_csv(os.path.join(CACHE, 'dino3_gate.csv'))
