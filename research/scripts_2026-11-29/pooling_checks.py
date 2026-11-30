"""Brainstorm of 11-29 (user: "what more can we do to win"): does pooling across the sand-routed soils help?
Idea: the seven sand-routed test soils come from two sites, so their true values may lie closer together than the
readings do; a James-Stein (empirical-Bayes) estimate shrinks each reading towards the common mean by an amount
computed from the readings themselves and the reader's noise variance (from cross-validation).  No label, no score.
(a) sand d50: SandSnap out-of-fold readings, sets built like the private sands (2 sites x 3 samples, as in
    dino3_gate.py) and, for contrast, 6 random samples.  Noise variance = out-of-fold error variance of the family.
(b) the sand rows' 2 mm value: the pipeline's out-of-fold value on the train soils routed as sand, pooled the same way.
Read-only on cache/ and subs/.   python -P research/scripts_2026-11-29/pooling_checks.py
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, pandas as pd
CACHE = os.path.join(ROOT, 'cache'); rng = np.random.default_rng(0)
CNN = ['cnn', 'cnn3', 'cnn4', 'cnn5', 'cnn6', 'cnn7']; DIN = ['dino', 'dino2']
oof = lambda v: pd.read_csv(os.path.join(CACHE, f'kaggle_{v}', 'oof_14.csv'))
med = pd.DataFrame({v: oof(v).groupby('sample').mu_p.median() for v in CNN + DIN}); g0 = oof('cnn3').groupby('sample').agg(mu=('mu', 'first'), site=('site', 'first'))
D = med.join(g0).dropna(); y = D.mu.values; R = {'CNN family': D[CNN].mean(axis=1).values, 'DINO family': D[DIN].mean(axis=1).values}


def js(x, s2, k0=3):
    """Positive-part James-Stein towards the mean of x; s2 = noise variance of one reading."""
    d = x - x.mean(axis=-1, keepdims=True); S = (d ** 2).sum(axis=-1, keepdims=True); B = np.clip((x.shape[-1] - k0) * s2 / np.maximum(S, 1e-12), 0, 1)
    return x.mean(axis=-1, keepdims=True) + (1 - B) * d, B


sites = D.site.values; code = pd.factorize(sites)[0]; n = code.max() + 1; idx = [np.where(code == c)[0] for c in range(n)]; big = [c for c in range(n) if len(idx[c]) >= 3]
def draw_sites(N):
    out = []
    for _ in range(N):
        a, b = rng.choice(big, 2, replace=False); out.append(np.concatenate([rng.choice(idx[a], 3, replace=False), rng.choice(idx[b], 3, replace=False)]))
    return np.array(out)
P_site = draw_sites(20000); P_rand = np.array([rng.choice(len(y), 6, replace=False) for _ in range(20000)])
print(f'(a) sand d50 on SandSnap out-of-fold readings: {len(y)} samples, {n} sites, {len(big)} sites with at least 3 samples')
for name, r in R.items():
    s2 = float(np.var(r - y))
    for lab, P in (('2 sites x 3 samples', P_site), ('6 random samples', P_rand)):
        raw = np.abs(r[P] - y[P]).mean(axis=1); z, B = js(r[P], s2); sh = np.abs(z - y[P]).mean(axis=1); d = raw - sh
        pool = np.abs(r[P].mean(axis=1, keepdims=True) - y[P]).mean(axis=1)
        print(f'  {name:11s} {lab:20s} noise SD {np.sqrt(s2):.3f} | MAE raw {raw.mean():.4f}, shrunk {sh.mean():.4f}, fully pooled {pool.mean():.4f} | gain {d.mean():+.4f} ln ({100 * d.mean() / raw.mean():+.1f} %), better in {100 * (d > 0).mean():.0f} % of sets, mean shrink {B.mean():.2f}, spread of truth in a set (SD) {y[P].std(axis=1).mean():.3f}')
st = pd.read_csv(os.path.join(CACHE, 'stack_d50_test.csv'), encoding='utf-8').set_index('sample'); RT = pd.read_csv(os.path.join(CACHE, 'route_test.csv'), encoding='utf-8').set_index('sample'); sands = list(RT.index[RT.sand == 1])
T = pd.DataFrame(index=sands)
for name, col, r in (('CNN', 'ens', R['CNN family']), ('DINO', 'dino', R['DINO family'])):
    x = st.loc[sands, col].values.astype(float); z, B = js(x[None], float(np.var(r - y))); T[name + ' now'] = np.exp(x); T[name + ' shrunk'] = np.exp(z[0]); T[name + ' move ln'] = z[0] - x
    print(f'  test sands, {name}: shrink factor {B[0, 0]:.2f}, common mean {np.exp(x.mean()):.3f} mm, spread of the readings (SD ln) {x.std():.3f}, total movement {np.abs(z[0] - x).sum():.3f} ln')
pd.set_option('display.width', 220); print(T.round(3).to_string())

# (b) the 2 mm value of sand-routed train soils
from final import TRAIN_IDS, Y, SANDY, CFG, design, oof_one, stereo_table, sand_tail
F = pd.read_pickle(os.path.join(CACHE, 'feats.pkl')); P14 = oof_one(design(F, [1.42], False), {s: s for s in TRAIN_IDS}); St = stereo_table(os.path.join(CACHE, 'stereo_4.5_all_8-2.5.pkl'))
sd = [s for s in TRAIN_IDS if P14.at[s, '2'] >= SANDY]; Q = sand_tail(P14.copy(), sd, Y[Y['2'] >= SANDY], CFG['tail'], St)
p2 = Q.loc[sd, '2'].values.astype(float); t2 = Y.loc[sd, '2'].values.astype(float); true_sand = t2 >= SANDY
print(f'(b) 2 mm value, train soils routed as sand: {len(sd)} ({int(true_sand.sum())} truly sandy; the others are the known misroutes)')
print(pd.DataFrame({'pipeline 2 mm': p2, 'label 2 mm': t2}, index=sd).round(1).T.to_string())
for lab, m in (('all routed', np.ones(len(sd), bool)), ('truly sandy only', true_sand)):
    e = p2[m] - t2[m]; s2 = float(np.var(e)); z, B = js(p2[m][None], s2)
    print(f'  {lab:17s} error of the rule: mean {e.mean():+.2f}, SD {e.std():.2f}, MAE {np.abs(e).mean():.2f} | pooled by James-Stein (shrink {B[0, 0]:.2f}): MAE {np.abs(z[0] - t2[m]).mean():.2f} | fully pooled: MAE {np.abs(p2[m].mean() - t2[m]).mean():.2f} | spread of the labels (SD) {t2[m].std():.2f}, of the readings {p2[m].std():.2f}')
fin = pd.read_csv(os.path.join(ROOT, 'subs', 'final_w4_s0.56_ens_c0.2,0.63_top_ffclean_g2w0_s20sam_c63_grfine.csv')).set_index('sample_id')
print('  the seven sand-routed test rows, 2 mm value:', fin.loc[sands, '2'].round(1).to_dict())
