"""Ledger row 19: the same test as ext_nonsand.py (ledger row 17) with frozen DINOv2 ViT-S features of whole photos
(kernel soil-ext-dino) in place of the texture features.  Does the non-sand branch improve?  Measured on the gravel-routed TRAIN soils, each held out.
Model: one ridge per column in logit space on per-photo texture features (our TEX set at 4.5 and 1.42 px/mm), strength
chosen by GroupKFold over soils inside the training data; photo predictions averaged per soil, isotonic repair; then the
finals' rules for the coarse tail (6.3 mm stone-cover rule with its train bias, 20 mm minor-axis stone line, 63 mm cap).
Variants, in the order fixed in the ledger:  v1 external + the other train soils, features standardised per source;
v2 the train soils alone.
Read-only on cache/, external/ and subs/.   python -P research/scripts_2026-11-29/ext_nonsand_dino.py  -> cache/ext_nonsand_dino.csv
"""
import os, sys, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from final import CACHE, COLS, TRAIN_IDS, Y, SANDY, CFG, SUB, design, oof_one, stereo_table, gravel_tail, cover63, fix, emd
from baseline import TEX, logit, expit
from stones import stone_table
warnings.filterwarnings('ignore')
SC = [4.5, 1.42]; GRID = [10, 30, 100, 300, 1000, 3000, 10000, 30000]; C10 = COLS[:10]
Fc = pd.read_pickle(os.path.join(CACHE, 'feats.pkl')); FD = pd.read_pickle(os.path.join(CACHE, 'kaggle_extdino', 'feats_dino.pkl')); DF = [c for c in FD.columns if c[0] == 'f' and c[1:].isdigit()]
def wide(F):
    parts = [F[F.px == px].set_index('path')[DF].add_suffix(f'@{px}') for px in SC]; return F[F.px == SC[0]].set_index('path')[['sample', 'split', 'cam']].join(pd.concat(parts, axis=1))
Xc = wide(FD[FD.split != 'ext']); Xe = wide(FD[FD.split == 'ext']); FE = [c for c in Xc.columns if '@' in c]
S = pd.read_csv(os.path.join(ROOT, 'external', 'photogranulometry', 'samples.csv'), dtype={'sample_id': str})
Ye = S.set_index('M' + S.sample_id.str.zfill(4))[[f'grid_{c}mm' for c in COLS]]; Ye.columns = COLS
print(f'external: {len(Xe)} photos of {Xe["sample"].nunique()} soils, labels per column:', Ye[C10].notna().sum().to_dict())
tr, te = Xc[Xc.split == 'train'], Xc[Xc.split == 'test']


def zs(A, ref):
    m, s = ref[FE].mean(), ref[FE].std().replace(0, 1); B = A.copy(); B[FE] = (A[FE] - m) / s; return B


def fit_predict(Xtr, ytr, gtr, Xte):
    """Per-column ridge with the strength chosen by GroupKFold over soils; returns % predictions (n_te, 10)."""
    out = np.zeros((len(Xte), 10))
    for j, c in enumerate(C10):
        ok = np.isfinite(ytr[:, j]); A, t, g = Xtr[ok], logit(ytr[ok, j]), gtr[ok]; best, ba = 1e9, 30
        for a in GRID:
            e = 0.0
            for i1, i2 in GroupKFold(5).split(A, groups=g):
                e += np.abs(Ridge(alpha=a).fit(A[i1], t[i1]).predict(A[i2]) - t[i2]).sum()
            if e < best:
                best, ba = e, a
        out[:, j] = expit(Ridge(alpha=ba).fit(A, t).predict(Xte))
    return out


def rows_for(Xtr_parts, target):
    """Train on the listed (frame, labels) parts, predict the photos of `target`; one repaired row per soil."""
    Xtr = np.vstack([p[FE].values for p, _ in Xtr_parts]); ytr = np.vstack([lab.loc[p['sample'], C10].values.astype(float) for p, lab in Xtr_parts]); gtr = np.concatenate([p['sample'].values for p, _ in Xtr_parts])
    P = fit_predict(Xtr, ytr, gtr, target[FE].values); d = pd.DataFrame(np.column_stack([P, np.full(len(P), 100.)]), index=target['sample'].values, columns=COLS).groupby(level=0).mean()
    return pd.DataFrame(fix(d.values), index=d.index, columns=COLS)


VAR = {'v1 ext + train, per-source z': True, 'v2 train alone': False}
def variant(name, held, target):
    rest = tr[~tr['sample'].isin(held)]; e, r, t = zs(Xe, Xe), zs(rest, tr), zs(target, tr)
    return rows_for(([(e, Ye)] if VAR[name] else []) + [(r, Y)], t)


G = {s: s for s in TRAIN_IDS}; P14 = oof_one(design(Fc, [1.42], False), G); P45 = oof_one(design(Fc, [4.5], False), G)
St = stereo_table(os.path.join(CACHE, 'stereo_4.5_all_8-2.5.pkl')); Sm = 100 * stone_table()[0]; gr = [s for s in TRAIN_IDS if P14.at[s, '2'] < SANDY]
NEW = {v: pd.concat([variant(v, [s], tr[tr['sample'] == s]) for s in TRAIN_IDS]).loc[TRAIN_IDS] for v in VAR}   # every train soil predicted without itself


def tail(P, s):
    """The finals' coarse-tail rules on base rows P (held-out rows of all train soils), for soil s."""
    gv = [t for t in gr if t != s]; cb = float((cover63(P, gv, St) - Y.loc[gv, '6.3']).mean())
    q = gravel_tail(P.loc[[s]], [s], St, CFG['gw'], CFG['gmode'], cb, 0.0).loc[s].astype(float)
    k = np.polyfit(Sm.loc[gv, 'A20'], 100 - Y.loc[gv, '20'], 1); q['20'] = float(np.clip(100 - (k[0] * Sm.at[s, 'A20'] + k[1]), 0, 100)); q['63'] = min(q['63'], 100 - Sm.at[s, 'A63'])
    return pd.Series(fix(q[COLS].values[None])[0], index=COLS)


res = {'current route': pd.Series({s: emd(Y.loc[[s], COLS].values, tail(P45, s).values[None])[0] for s in gr})}
for v in VAR:
    res[v] = pd.Series({s: emd(Y.loc[[s], COLS].values, tail(NEW[v], s).values[None])[0] for s in gr}); res[v + ' (ridge row alone)'] = pd.Series(emd(Y.loc[gr, COLS].values, NEW[v].loc[gr].values), index=gr)
E = pd.DataFrame(res); pd.set_option('display.width', 250); cur = E['current route']
print(f'--- {len(gr)} gravel-routed train soils, each held out; mean EMD, wins against the current route, mean signed error at 0.63 and 2 mm of the base rows')
for c in E:
    b = NEW[c.split(' (')[0]].loc[gr] if c != 'current route' else P45.loc[gr]
    print(f'  {c:44s} {E[c].mean():6.2f}   wins {int((E[c] < cur - 1e-9).sum()):2d} of {len(gr)}   worst loss {(E[c] - cur).max():5.1f}   bias 0.63 mm {float((b["0.63"] - Y.loc[gr, "0.63"]).mean()):+5.1f}, 2 mm {float((b["2"] - Y.loc[gr, "2"]).mean()):+5.1f}')
gate = next((v for v in VAR if E[v].mean() <= 20.0 and (E[v] < cur - 1e-9).sum() >= 7), None)
print('GATE (first variant in order with mean <= 20.0 and at least 7 wins):', gate or 'none passes')
print(E.round(1).to_string())
sd = [s for s in TRAIN_IDS if s not in gr]; print('for information, the sand-routed train soils, ridge rows alone:', {c: round(float(emd(Y.loc[sd, COLS].values, (NEW[c] if c in NEW else P45).loc[sd].values).mean()), 2) for c in ['current route'] + list(VAR)})
RT = pd.read_csv(os.path.join(CACHE, 'route_test.csv'), encoding='utf-8').set_index('sample'); ns = [s for s in SUB.sample_id if RT.at[s, 'sand'] == 0]
fin = pd.read_csv(os.path.join(ROOT, 'subs', 'final_w4_s0.56_ens_c0.2,0.63_top_ffclean_g2w0_s20sam_c63_grfine.csv')).set_index('sample_id')
print('--- test non-sand base rows (before the tail rules) under each variant, % finer at 0.063 / 0.2 / 0.63 / 2 / 6.3 mm; the finals have:'); print(fin.loc[ns, ['0.063', '0.2', '0.63', '2', '6.3']].round(1).to_string())
for v in VAR:
    T = variant(v, [], te[te['sample'].isin(ns)]).loc[ns]; print(v); print(T[['0.063', '0.2', '0.63', '2', '6.3']].round(1).to_string()); T.to_csv(os.path.join(CACHE, 'ext_nonsand_dino_test_' + v[:2] + '.csv'))
E.to_csv(os.path.join(CACHE, 'ext_nonsand_dino.csv'))
