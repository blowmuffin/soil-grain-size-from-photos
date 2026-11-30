"""Brainstorm of 11-29, fourth round.  Two ideas on SandSnap out-of-fold readings (diagnostic, read-only):
(1) per sand, trust the family whose tiles agree better: does the tile-to-tile spread of a family's reading predict its
    error, and does "take the family with the smaller spread" or an inverse-variance mean beat both families?
(2) the pairs not yet simulated: the mean of both families in one slot with one family in the other.
Loss of a pair on a set of six samples = the smaller of its two files' mean |reading - truth| (ln d50).
python -P research/scripts_2026-11-29/switch_and_pairs.py
"""
import os
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); CACHE = os.path.join(ROOT, 'cache')
CNN = ['cnn', 'cnn3', 'cnn4', 'cnn5', 'cnn6', 'cnn7']; DIN = ['dino', 'dino2']; PTS = 39 * 6 / 7
oof = {v: pd.read_csv(os.path.join(CACHE, f'kaggle_{v}', 'oof_14.csv')).set_index('key') for v in CNN + DIN}
keys = sorted(set.intersection(*[set(o.index) for o in oof.values()])); base = oof['cnn3'].loc[keys]
T = pd.DataFrame({'sample': base['sample'].values, 'mu': base.mu.values, 'c': np.mean([oof[v].loc[keys].mu_p.values for v in CNN], axis=0), 'd': np.mean([oof[v].loc[keys].mu_p.values for v in DIN], axis=0)})
G = T.groupby('sample'); S = pd.DataFrame({'y': G.mu.first(), 'c': G.c.median(), 'd': G.d.median(), 'sc': G.c.std(), 'sd': G.d.std(), 'n': G.size()}).dropna()
y, c, d = S.y.values, S.c.values, S.d.values; ec, ed = np.abs(c - y), np.abs(d - y); e2 = (c + d) / 2
print(f'{len(S)} samples, {int(S.n.median())} tiles each (median) | error: CNN {ec.mean():.4f}, DINO {ed.mean():.4f}, mean of both {np.abs(e2 - y).mean():.4f}')
print(f'does the tile spread predict the error?  CNN: r(spread, |error|) = {np.corrcoef(S.sc, ec)[0, 1]:+.2f} | DINO: {np.corrcoef(S.sd, ed)[0, 1]:+.2f} | r(spread CNN - spread DINO, |err CNN| - |err DINO|) = {np.corrcoef(S.sc - S.sd, ec - ed)[0, 1]:+.2f}')
sw = np.where(S.sc.values <= S.sd.values, c, d); wc, wd = 1 / S.sc.values ** 2, 1 / S.sd.values ** 2; iv = (wc * c + wd * d) / (wc + wd); orc = np.where(ec <= ed, c, d)
rng = np.random.default_rng(0)
def ci(a, b):   # paired bootstrap over samples of mean(a) - mean(b)
    x = a - b; bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(4000)]; return np.percentile(bs, [5, 95])
for name, r in (('family with the smaller tile spread', sw), ('inverse-variance mean', iv), ('oracle: the better family per sample (not available)', orc)):
    e = np.abs(r - y); lo, hi = ci(e, np.abs(e2 - y))
    print(f'  {name:52s} error {e.mean():.4f} | against the mean of both: {e.mean() - np.abs(e2 - y).mean():+.4f} (90 % {lo:+.4f} to {hi:+.4f}) | picks CNN on {100 * np.mean(r == c):.0f} %')
N = 20000; P = np.array([rng.choice(len(y), 6, replace=False) for _ in range(N)])
def pair(a, b): return np.minimum(np.abs(a[P] - y[P]).mean(axis=1), np.abs(b[P] - y[P]).mean(axis=1)).mean()
cur = pair(c, d); print('pairs, loss in ln per sand and gain over the current pair in private points:')
for name, (a, b) in {'current: CNN | DINO': (c, d), 'mean of both | DINO': (e2, d), 'mean of both | CNN': (e2, c), 'switch | DINO': (sw, d), 'switch | CNN': (sw, c), 'inverse-variance | DINO': (iv, d), 'inverse-variance | CNN': (iv, c)}.items():
    print(f'  {name:26s} {pair(a, b):.4f}  {(cur - pair(a, b)) * PTS:+.3f}')
