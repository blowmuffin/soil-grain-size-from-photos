"""Ledger row 15 (insight NB-5): does the long-axis stone line extrapolate better than the minor-axis line at 20 mm?
Fit both lines without the three routed train soils that have the largest long-axis stone share, predict those three.
Also: where the test non-sands sit against the train range.  Read-only.  python -P research/scripts_2026-11-29/s20_extrapolation.py
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, pandas as pd
from final import CACHE, TRAIN_IDS, Y, SANDY, SUB, design, oof_one
from stones import stone_table

F = pd.read_pickle(os.path.join(CACHE, 'feats.pkl')); P14 = oof_one(design(F, [1.42], False), {s: s for s in TRAIN_IDS})
gr = [s for s in TRAIN_IDS if P14.at[s, '2'] < SANDY]; Sm, Sl = 100 * stone_table()[0], 100 * stone_table(axis='major')[0]
y = 100 - Y.loc[gr, '20']; pd.set_option('display.width', 220)


def pred(S, fit, ids):
    k = np.polyfit(S.loc[fit, 'A20'], y.loc[fit], 1); return k[0] * S.loc[ids, 'A20'] + k[1], k


for name, order in (('largest long-axis share', Sl.loc[gr, 'A20']), ('largest minor-axis share', Sm.loc[gr, 'A20']), ('largest label share > 20 mm', y)):
    for k in (3, 2, 1):
        top = list(order.sort_values(ascending=False).index[:k]); rest = [s for s in gr if s not in top]
        pm, km = pred(Sm, rest, top); pl, kl = pred(Sl, rest, top)
        T = pd.DataFrame({'true >20': y.loc[top], 'minor line': pm, 'long line': pl}); T['|err| minor'] = (T['minor line'] - T['true >20']).abs(); T['|err| long'] = (T['long line'] - T['true >20']).abs()
        print(f'--- held out: {k} with the {name}; long better on {(T["|err| long"] < T["|err| minor"]).sum()} of {k}; mean |err| minor {T["|err| minor"].mean():.2f}, long {T["|err| long"].mean():.2f}; slopes {km[0]:.2f} / {kl[0]:.2f}')
        if k == 3:
            print(T.round(1).to_string())
RT = pd.read_csv(os.path.join(CACHE, 'route_test.csv'), encoding='utf-8').set_index('sample'); ns = [s for s in SUB.sample_id if RT.at[s, 'sand'] == 0]
km, kl = np.polyfit(Sm.loc[gr, 'A20'], y, 1), np.polyfit(Sl.loc[gr, 'A20'], y, 1)
print('--- all 11: minor line slope %.2f intercept %.2f (r %.2f) | long line slope %.2f intercept %.2f (r %.2f)' % (km[0], km[1], np.corrcoef(Sm.loc[gr, 'A20'], y)[0, 1], kl[0], kl[1], np.corrcoef(Sl.loc[gr, 'A20'], y)[0, 1]))
print('train range: A20 minor %.1f to %.1f, A20 long %.1f to %.1f, label share > 20 mm %.1f to %.1f' % (Sm.loc[gr, 'A20'].min(), Sm.loc[gr, 'A20'].max(), Sl.loc[gr, 'A20'].min(), Sl.loc[gr, 'A20'].max(), y.min(), y.max()))
print(pd.DataFrame({'A20 minor': Sm.loc[ns, 'A20'], 'A20 long': Sl.loc[ns, 'A20'], 'A63 minor': Sm.loc[ns, 'A63'], 'A63 long': Sl.loc[ns, 'A63'], '% < 20 minor line': 100 - (km[0] * Sm.loc[ns, 'A20'] + km[1]), '% < 20 long line': 100 - (kl[0] * Sl.loc[ns, 'A20'] + kl[1]),
                    'no line: 100 - A20 minor': 100 - Sm.loc[ns, 'A20'], 'no line: 100 - A20 long': 100 - Sl.loc[ns, 'A20']}).round(1).to_string())
