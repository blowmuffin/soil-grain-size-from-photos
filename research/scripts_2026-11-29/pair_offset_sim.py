"""Brainstorm of 11-29, idea "build the pair for best-of-two": the final score is the better of two files, so two
files that sit on opposite sides of the reading can beat two copies of the best single reading.  Does a deliberate
offset between the two files' sand d50 help, and by how much?  Diagnostic on SandSnap out-of-fold readings only.

A set = 6 samples (the private set has six sands).  Loss of a file on a set = mean |reading - truth| in ln d50;
loss of a pair = the smaller of its two files' losses.  1 ln on every private sand = 39 EMD x 6 / 7 = 33.4 private points.
Pairs: the current one (CNN family, DINO family), one file twice, and pairs with a common offset +-d in ln.
Also with a bias shared by all six readings of a set (lab photos are another domain; SD 0.05 and 0.10 ln, an assumption).
Uncertainty: bootstrap over the 108 samples.   python -P research/scripts_2026-11-29/pair_offset_sim.py
"""
import os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); CACHE = os.path.join(ROOT, 'cache')
CNN = ['cnn', 'cnn3', 'cnn4', 'cnn5', 'cnn6', 'cnn7']; DIN = ['dino', 'dino2']; PTS = 39 * 6 / 7
oof = lambda v: pd.read_csv(os.path.join(CACHE, f'kaggle_{v}', 'oof_14.csv'))
med = pd.DataFrame({v: oof(v).groupby('sample').mu_p.median() for v in CNN + DIN}); g0 = oof('cnn3').groupby('sample').agg(mu=('mu', 'first'))
D = med.join(g0).dropna(); y = D.mu.values; c = D[CNN].mean(axis=1).values; d = D[DIN].mean(axis=1).values; e2 = (c + d) / 2
print(f'{len(y)} samples | signed error (reading - truth): CNN {np.mean(c - y):+.3f}, DINO {np.mean(d - y):+.3f} | CNN - DINO: mean {np.mean(c - d):+.3f}, SD {np.std(c - d):.3f} | error SD: CNN {np.std(c - y):.3f}, DINO {np.std(d - y):.3f}, mean of both {np.std(e2 - y):.3f}')
DELTAS = (0.03, 0.05, 0.075, 0.10, 0.15)
def pairs(c, d, e2):
    P = {'current: CNN | DINO': (c, d), 'one file: CNN': (c, c), 'one file: DINO': (d, d), 'one file: mean of both': (e2, e2)}
    for k in DELTAS:
        P[f'mean of both +-{k}'] = (e2 + k, e2 - k); P[f'CNN+{k} | DINO-{k}'] = (c + k, d - k); P[f'CNN-{k} | DINO+{k}'] = (c - k, d + k); P[f'DINO +-{k}'] = (d + k, d - k); P[f'CNN +-{k}'] = (c + k, c - k)
    return P
def run(y, c, d, e2, S, shared):
    out = {}
    for name, (a, b) in pairs(c, d, e2).items():
        la = np.abs(a[S] + shared - y[S]).mean(axis=1); lb = np.abs(b[S] + shared - y[S]).mean(axis=1); out[name] = np.minimum(la, lb).mean()
    return pd.Series(out)
rng = np.random.default_rng(0); N = 20000; S = np.array([rng.choice(len(y), 6, replace=False) for _ in range(N)]); res = {}
for lab, sd in (('no shared bias', 0.0), ('shared bias SD 0.05', 0.05), ('shared bias SD 0.10', 0.10)):
    sh = rng.normal(0, sd, (N, 1)) if sd else 0.0; r = run(y, c, d, e2, S, sh); res[lab] = r
R = pd.DataFrame(res); G = (R.loc['current: CNN | DINO'] - R) * PTS   # gain over the current pair in private points
# bootstrap over samples for the case without shared bias
B = []
for _ in range(200):
    ix = rng.integers(0, len(y), len(y)); Sb = np.array([rng.choice(len(y), 6, replace=False) for _ in range(3000)]); r = run(y[ix], c[ix], d[ix], e2[ix], Sb, 0.0); B.append((r['current: CNN | DINO'] - r) * PTS)
B = pd.DataFrame(B); T = pd.DataFrame({'loss ln (no shared bias)': R['no shared bias'], 'gain pts': G['no shared bias'], 'lo90': B.quantile(0.05), 'hi90': B.quantile(0.95), 'gain pts, shared 0.05': G['shared bias SD 0.05'], 'gain pts, shared 0.10': G['shared bias SD 0.10']})
pd.set_option('display.width', 220); pd.set_option('display.max_rows', 60)
print('gain = private points won over the current pair (positive = better), sets of 6 SandSnap samples:'); print(T.round(3).sort_values('gain pts', ascending=False).to_string())
st = pd.read_csv(os.path.join(CACHE, 'stack_d50_test.csv'), encoding='utf-8').set_index('sample'); RT = pd.read_csv(os.path.join(CACHE, 'route_test.csv'), encoding='utf-8').set_index('sample'); sands = list(RT.index[RT.sand == 1])
x = st.loc[sands, 'ens'] - st.loc[sands, 'dino']; print('test sands, CNN - DINO reading in ln:', x.round(3).to_dict(), '| mean %+.3f' % x.mean())
T.to_csv(os.path.join(CACHE, 'pair_offset_sim.csv'))
