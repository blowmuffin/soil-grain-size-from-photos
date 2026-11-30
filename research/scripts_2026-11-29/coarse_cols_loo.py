"""Unverified insights NB-3 / NB-5 (insight sweep of 11-28): is there a train-supported alternative for the 6.3 mm and
20 mm columns of the non-sand rows?  Read-only on cache/ and subs/.

Leave-one-out on the train soils the router sends down the non-sand route, on the finals' base (4.5 px/mm ridge, no
cover line at 2 mm, 63 mm capped by the cobble share).  Everything is fitted without the held-out soil.
  6.3 mm: rule  = stone-cover ratio minus its train bias (the finals)      ridge = the ridge's own value
          sam   = Segment-Anything stone line, minor axis                  long  = the same line, long axis
          m_rr  = mean(rule, ridge)                                        m_rs  = mean(rule, sam)
  20 mm : sam   = stone line, minor axis (the finals)                      long  = stone line, long axis
          m_sl  = mean(sam, long)                                          rule  = log-linear between 6.3 and 63 mm + bias
Then the same recipes on the three test non-sands (values only; the public re-fit is a diagnostic, grade R).
python -P research/scripts_2026-11-29/coarse_cols_loo.py   -> cache/coarse_cols_loo.csv
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, pandas as pd
from final import CACHE, COLS, TRAIN_IDS, Y, SANDY, CFG, SUB, design, oof_one, stereo_table, gravel_tail, gravel_biases, cover63, fix, emd, fitpred, per_sample
from stones import stone_table

PUBNS = ['HPC_Audorfring', 'HPC_Muenster_BS6_9_0-10m']; LIDL = 'HPC_Testfeld Lidl WHV'; PUB = ['HPC_Airbus BS6-3'] + PUBNS
F = pd.read_pickle(os.path.join(CACHE, 'feats.pkl')); G = {s: s for s in TRAIN_IDS}
X14, X45 = design(F, [1.42], False), design(F, [4.5], False)
P14, P45 = oof_one(X14, G), oof_one(X45, G)
St = stereo_table(os.path.join(CACHE, 'stereo_4.5_all_8-2.5.pkl'))
Sm, Sl = 100 * stone_table()[0], 100 * stone_table(axis='major')[0]
gr = [s for s in TRAIN_IDS if P14.at[s, '2'] < SANDY]
R63 = ('rule', 'ridge', 'sam', 'long', 'm_rr', 'm_rs'); R20 = ('sam', 'long', 'm_sl', 'rule')


def line(S, a, col, fit_ids, ids):
    k = np.polyfit(S.loc[fit_ids, a], 100 - Y.loc[fit_ids, col], 1)
    return (100 - (k[0] * S.loc[ids, a] + k[1])).clip(0, 100)


def recipes(P, ids, fit_ids, cb, b20):
    """All rows for soils ids: P = ridge rows (4.5 px/mm), lines and biases fitted on fit_ids."""
    base = gravel_tail(P.loc[ids], ids, St, CFG['gw'], CFG['gmode'], cb, b20)
    v63 = dict(rule=base['6.3'], ridge=P.loc[ids, '6.3'], sam=line(Sm, 'A6.3', '6.3', fit_ids, ids), long=line(Sl, 'A6.3', '6.3', fit_ids, ids))
    v63['m_rr'] = (v63['rule'] + v63['ridge']) / 2; v63['m_rs'] = (v63['rule'] + v63['sam']) / 2
    v20 = dict(sam=line(Sm, 'A20', '20', fit_ids, ids), long=line(Sl, 'A20', '20', fit_ids, ids), rule=base['20'])
    v20['m_sl'] = (v20['sam'] + v20['long']) / 2
    out = {}
    for a in R63:
        for b in R20:
            Q = base.copy().astype(float); Q['6.3'] = v63[a]
            Q['20'] = v20[b] if b != 'rule' else Q['6.3'] + (Q['63'] - Q['6.3']) * ((np.log10(20) - np.log10(6.3)) / (np.log10(63) - np.log10(6.3))) + b20
            Q['63'] = np.minimum(Q['63'], 100 - Sm.loc[ids, 'A63']); Q[COLS] = fix(Q[COLS].values); out[(a, b)] = Q[COLS]
    return out


E, C63, C20 = {}, {}, {}
for s in gr:
    rest = [t for t in TRAIN_IDS if t != s]; gv = [t for t in rest if P14.at[t, '2'] < SANDY]
    cb = float((cover63(P45, gv, St) - Y.loc[gv, '6.3']).mean()); b20 = gravel_biases(P45, St, rest)[1]
    for k, Q in recipes(P45, [s], gv, cb, b20).items():
        E.setdefault(k, {})[s] = float(emd(Y.loc[[s], COLS].values, Q.values)[0])
        C63.setdefault(k[0], {})[s] = float(Q.at[s, '6.3'] - Y.at[s, '6.3']); C20.setdefault(k[1], {})[s] = float(Q.at[s, '20'] - Y.at[s, '20'])
E = pd.DataFrame(E); ref = E[('rule', 'sam')]; rng = np.random.default_rng(0); pd.set_option('display.width', 250)
rows = []
for k in E:
    d = (ref - E[k]).values; bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
    rows.append(dict(c63=k[0], c20=k[1], loo_emd=E[k].mean(), gain=d.mean(), lo90=np.percentile(bs, 5), hi90=np.percentile(bs, 95), wins=int((d > 1e-9).sum()), worst_loss=-d.min()))
T = pd.DataFrame(rows).set_index(['c63', 'c20'])
print(f'--- train, leave-one-out, {len(gr)} soils on the non-sand route; gain = EMD of the finals recipe (rule, sam) minus this recipe, with a 90 % soil-bootstrap interval')
print(T.round(2).to_string())
print('--- signed error and mean absolute error per column (first recipe of each kind)')
print(pd.DataFrame({'6.3 mm: ' + a: pd.Series(dict(bias=np.mean(list(C63[a].values())), mae=np.mean(np.abs(list(C63[a].values()))))) for a in R63}).round(2).to_string())
print(pd.DataFrame({'20 mm: ' + b: pd.Series(dict(bias=np.mean(list(C20[b].values())), mae=np.mean(np.abs(list(C20[b].values()))))) for b in R20}).round(2).to_string())

# the three test non-sands under the same recipes (lines and biases from all routed train soils)
tr, te = X45[X45.split == 'train'], X45[X45.split == 'test']; Pt = per_sample(te, fitpred(tr, te, 30)).loc[SUB.sample_id]
RT = pd.read_csv(os.path.join(CACHE, 'route_test.csv'), encoding='utf-8').set_index('sample'); ns = [s for s in SUB.sample_id if RT.at[s, 'sand'] == 0]
cb = float((cover63(P45, gr, St) - Y.loc[gr, '6.3']).mean()); b20 = gravel_biases(P45, St, TRAIN_IDS)[1]
RC = recipes(Pt, ns, gr, cb, b20)
fin = pd.read_csv(os.path.join(ROOT, 'subs', 'final_w4_s0.56_ens_c0.2,0.63_top_ffclean_g2w0_s20sam_c63_grfine.csv')).set_index('sample_id')
print('--- check: the (rule, sam) recipe against the non-sand rows of the candidate final (max abs difference):', float(np.abs(RC[('rule', 'sam')].values - fin.loc[ns, COLS].values).max().round(3)))
TR = np.load(os.path.join(CACHE, 'public_refit2_truths.npy')); out = []
for k, Q in RC.items():
    r = dict(c63=k[0], c20=k[1])
    for s in ns:
        tagn = 'Lidl' if s == LIDL else s.split('_')[1][:5]
        r[tagn + ' 6.3'] = Q.at[s, '6.3']; r[tagn + ' 20'] = Q.at[s, '20']
    r['Lidl moved'] = float(emd(fin.loc[[LIDL], COLS].values, Q.loc[[LIDL]].values)[0])
    pe = np.array([sum(emd(t[1 + j][None], Q.loc[[s]].values)[0] - emd(t[1 + j][None], fin.loc[[s], COLS].values)[0] for j, s in enumerate(PUBNS)) for t in TR]) / 3
    r['refit public change'] = pe.mean(); r['lo'] = pe.min(); r['hi'] = pe.max(); out.append(r)
O = pd.DataFrame(out).set_index(['c63', 'c20'])
print('--- test non-sands: values at 6.3 and 20 mm; distance of the Lidl row from the finals row (EMD; /7 = private points); public change predicted by the re-fit (points, + = worse; grade R)')
print(O.round(1).to_string())
T.join(O).to_csv(os.path.join(CACHE, 'coarse_cols_loo.csv'))
print('per-soil EMD, finals recipe against (m_rr, sam), (rule, long), (m_rr, long):')
print(pd.DataFrame({'finals': ref, 'm_rr/sam': E[('m_rr', 'sam')], 'rule/long': E[('rule', 'long')], 'm_rr/long': E[('m_rr', 'long')], 'label 6.3': Y.loc[gr, '6.3'], 'label 20': Y.loc[gr, '20'], 'A20 minor': Sm.loc[gr, 'A20'], 'A20 long': Sl.loc[gr, 'A20']}).round(1).to_string())
