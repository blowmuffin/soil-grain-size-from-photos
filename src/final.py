"""Full pipeline with LOSO-scored components. Sand fines rule is one flag (hedge pair for the finals).

python -P src/final.py            -> CV table + subs/final_fines.csv and subs/final_nofines.csv
"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import Y, SUB, COLS, TRAIN_IDS, CACHE, SUBS, emd, fix, site_groups, check_submission
from baseline import design, fitpred, per_sample
from sandprior import apply_prior

SANDY = 80.0       # % < 2 mm that defines a sandy soil; train labels have a gap between 63 and 91
TAIL = ['2', '6.3', '20', '63']


SCALES = os.environ.get('SOIL_SCALES', '')   # 'avg' = mean of the 1.42 and 4.5 px/mm ridge predictions (file tag _ravg); '' = 1.42 only


def _designs():
    F = pd.read_pickle(os.path.join(CACHE, 'feats.pkl'))
    return [design(F, [s], False) for s in (1.42, 4.5)]


def oof(X, groups, alpha=30):
    """Out-of-fold ridge predictions per training soil for the given grouping."""
    if SCALES in ('avg', 'fine') and X is not None:
        ps = [oof_one(x, groups, alpha) for x in _designs()]
        return pd.DataFrame(fix(sum(p.values for p in ps) / len(ps)), index=ps[0].index, columns=COLS) if SCALES == 'avg' else ps[1]
    return oof_one(X, groups, alpha)


def oof_one(X, groups, alpha=30):
    tr = X[X.split == 'train']; out = []
    for g in sorted(set(groups.values())):
        held = [s for s in TRAIN_IDS if groups[s] == g]
        a, b = tr[~tr['sample'].isin(held)], tr[tr['sample'].isin(held)]
        out.append(per_sample(b, fitpred(a, b, alpha)))
    return pd.concat(out).loc[TRAIN_IDS]


def stereo_table(path):
    S = pd.read_pickle(path).rename(columns={'cov_gt2.0': 'cov_gt2', 'cov_gt20.0': 'cov_gt20'})  # own cache from stereo.py
    S = S.groupby('sample')[['cov_gt2', 'cov_gt6.3', 'cov_gt20', 'st_6.3', 'st_20', 'matrix']].median()
    for c in ('2', '6.3', '20'):  # Delesse over the whole photo: % finer = 100 - area share of grains coarser than d
        S[f'cv_{c}'] = 100 * (1 - S[f'cov_gt{c}'])
    return S


def route(P, St, rule, thr):
    """Return boolean Series: sand-like. rule: 'pred' (pred % < 2 mm >= SANDY) or 'cover' (stone cover > 2 mm <= thr)."""
    if rule == 'pred':
        return P['2'] >= SANDY
    return St.loc[P.index, 'cov_gt2'] <= thr


def sand_tail(P, sand, ref, mode, St=None):
    """Coarse tail of sand-like soils. ref: training curves of sandy soils (excluding held-out).
    median: floor at the sandy-train median; measured/blend: 6.3 and 20 mm from stereology (weight 1 / 0.5)."""
    P = P.copy()
    if mode == 'median':
        P.loc[sand, TAIL] = np.maximum(P.loc[sand, TAIL].values, ref[TAIL].median().values)
    elif mode in ('measured', 'blend'):
        w = 1.0 if mode == 'measured' else 0.5
        for c, sc in (('6.3', 'st_6.3'), ('20', 'st_20')):
            P.loc[sand, c] = (1 - w) * P.loc[sand, c] + w * St.loc[sand, sc]
        P.loc[sand, '63'] = 100.0
    elif mode in ('cover', 'cover2'):  # stone cover of the whole photo; cover2 also moves 2 mm halfway to it
        for c in ('6.3', '20'):
            P.loc[sand, c] = St.loc[sand, f'cv_{c}']
        if mode == 'cover2':
            P.loc[sand, '2'] = 0.5 * P.loc[sand, '2'] + 0.5 * St.loc[sand, 'cv_2']
        P.loc[sand, '63'] = 100.0
    return P


TT20 = np.log(20 / 6.3) / np.log(63 / 6.3)  # position of 20 mm between 6.3 and 63 mm on the log axis


def cover63(P, ids, St):
    """% < 6.3 mm from stone cover: the share of the > 2 mm stone area that is also > 6.3 mm.
    NaN where the photo shows almost no stones (< 5 % cover > 2 mm): the ratio means nothing there."""
    c2, c6 = St.loc[ids, 'cov_gt2'], St.loc[ids, 'cov_gt6.3']
    v = P.loc[ids, '2'] + (100 - P.loc[ids, '2']) * (1 - (c6 / c2.clip(lower=1e-6)).clip(upper=1))
    return v.where(c2 >= 0.05)


def gravel_biases(P_oof, St, ids):
    """Train biases over soils ids: cover rule at 6.3 mm (out-of-fold anchors, gravel-routed soils) and
    log-linear 6.3 -> 63 mm interpolation at 20 mm (true anchors, gravel soils)."""
    gv = [s for s in ids if P_oof.at[s, '2'] < SANDY]
    cb = float((cover63(P_oof, gv, St) - Y.loc[gv, '6.3']).mean())
    g = Y.loc[ids]; g = g[g['2'] < SANDY]
    return cb, float((g['20'] - (g['6.3'] + (g['63'] - g['6.3']) * TT20)).mean())


LOW = ['0.002', '0.0063', '0.02', '0.063', '0.2', '0.63', '2']


def g2_fit(P_oof, St, ids):
    """Line: true % < 2 mm against stone cover > 2 mm, on the gravel-routed soils among ids (train only).
    LOO MAE on the 11 routed train gravels 3.8 vs ridge 6.4 (EXPERIMENTS 'Gravel 2 mm from stone cover')."""
    gv = [s for s in ids if P_oof.at[s, '2'] < SANDY]
    return tuple(np.polyfit(St.loc[gv, 'cov_gt2'], Y.loc[gv, '2'], 1))


def gravel_p2(P, gravel, St, fit, w):
    """% < 2 mm of gravel-like soils = (1 - w) ridge + w cover line; all finer columns keep their share of it."""
    P = P.copy()
    for s in gravel:
        new = (1 - w) * P.at[s, '2'] + w * float(np.clip(fit[0] * St.at[s, 'cov_gt2'] + fit[1], 1, 99))
        P.loc[s, LOW] = P.loc[s, LOW] * new / P.at[s, '2']
    return P


def gravel_tail(P, gravel, St, w, mode='blend', cb=0.0, b20=0.0):
    """Coarse tail of gravel-like soils.
    blend: 6.3/20 mm blended with stereology (weight w); blend63: same at 6.3 only (st_20 is a constant 100 =
    'nothing detected': the watershed finds no stone > 20 mm on any soil); cover: 6.3 mm from stone cover minus its
    train bias cb, 20 mm log-linear between 6.3 and 63 mm plus its train bias b20."""
    P = P.copy()
    if mode == 'cover':
        P.loc[gravel, '6.3'] = (cover63(P, gravel, St) - cb).fillna(P.loc[gravel, '6.3'])
        P.loc[gravel, '20'] = P.loc[gravel, '6.3'] + (P.loc[gravel, '63'] - P.loc[gravel, '6.3']) * TT20 + b20
        return P
    for c, sc in (('6.3', 'st_6.3'), ('20', 'st_20'))[:1 if mode == 'blend63' else 2]:
        P.loc[gravel, c] = (1 - w) * P.loc[gravel, c] + w * St.loc[gravel, sc]
    return P


def pipeline(P, St, ref, cfg):
    sand = route(P, St, cfg['rule'], cfg.get('thr', 0))
    P = sand_tail(P, sand[sand].index, ref, cfg['tail'], St)
    if cfg.get('g2w'):
        P = gravel_p2(P, sand[~sand].index, St, cfg['g2fit'], cfg['g2w'])
    if cfg['gw']:
        P = gravel_tail(P, sand[~sand].index, St, cfg['gw'], cfg.get('gmode', 'blend'), cfg.get('cb', 0.0), cfg.get('b20', 0.0))
    P[COLS] = fix(P[COLS].values)
    if cfg['fines']:
        Q, _ = apply_prior(P.loc[sand[sand].index]); P.loc[Q.index] = Q
    return P, sand


def loso_eval(P_oof, St, cfg, groups):
    """Apply pipeline soil by soil; ref/threshold stats exclude the held-out group."""
    errs, routed = {}, {}
    for g in sorted(set(groups.values())):
        held = [s for s in TRAIN_IDS if groups[s] == g]
        rest = [s for s in TRAIN_IDS if s not in held]
        ref = Y.loc[rest][Y.loc[rest, '2'] >= SANDY]
        c = dict(cfg)
        if cfg['rule'] == 'cover':  # threshold: midpoint between sandy and non-sandy soils' stone cover, fit on the rest
            sandy = Y.loc[rest, '2'] >= SANDY; cv = St.loc[rest, 'cov_gt2']
            c['thr'] = (cv[sandy].max() + cv[~sandy].min()) / 2 if cv[sandy].max() < cv[~sandy].min() else cv[sandy].quantile(0.9)
        Pb = P_oof
        if cfg.get('g2w'):  # line fitted on the other soils only; the 6.3 mm bias below is fitted on the adjusted anchors
            c['g2fit'] = g2_fit(P_oof, St, rest)
            Pb = gravel_p2(P_oof, [s for s in rest if P_oof.at[s, '2'] < SANDY], St, c['g2fit'], cfg['g2w'])
            Pb.loc[held] = P_oof.loc[held]
        if cfg.get('gmode') == 'cover':  # biases fitted on the other soils only
            gv = [s for s in rest if P_oof.at[s, '2'] < SANDY]
            c['cb'] = float((cover63(Pb, gv, St) - Y.loc[gv, '6.3']).mean()); c['b20'] = gravel_biases(P_oof, St, rest)[1]
        Q, sand = pipeline(P_oof.loc[held], St, ref, c)
        for s in held:
            errs[s] = emd(Y.loc[s].values, Q.loc[s].values)[0]; routed[s] = bool(sand[s])
    return pd.Series(errs), pd.Series(routed)


CFG = dict(rule='pred', tail='cover2', gw=0.5, gmode='cover')  # chosen by LOSO/site grid + physics (EXPERIMENTS.md, 11-26)
CFG['g2w'] = float(os.environ.get('SOIL_G2W', 0))  # weight of the cover line at 2 mm of gravels (0 = the 11-26 files)
NATIVE = [os.path.join(CACHE, f'stereo_{p}_test_8-2.5-0.8-0.25.pkl') for p in ('14', '19.5')]


def native_sand(sand, paths=None):
    """% < 0.63 and < 2 mm of sand-like test soils from native-resolution stereology, extrapolated to zero pixel
    size from the two finest resolutions (sadamtorres' Richardson step). None if the measurements are missing.
    paths: the two stereo.py caches to read (default NATIVE; w4.py nat2=1 passes the from-scratch copies)."""
    paths = NATIVE if paths is None else paths
    if not all(os.path.exists(p) for p in paths):
        return None
    S = pd.concat([pd.read_pickle(p) for p in paths])  # own cache from stereo.py
    out = {}
    for s in sand:
        g = S[S['sample'] == s].groupby('ppm')[['st_0.63', 'st_2']].mean().sort_index()
        if len(g) < 2:
            out[s] = g.iloc[-1].values; continue
        (p1, p2), (v1, v2) = g.index[-2:], g.values[-2:]; h1, h2 = 1 / p1, 1 / p2
        out[s] = np.minimum(100, v2 + (v2 - v1) / (h1 - h2) * h2)
    return pd.DataFrame(out, index=['0.63', '2']).T


def make_test(fines, native=True):
    F = pd.read_pickle(os.path.join(CACHE, 'feats.pkl'))  # own cache
    X = design(F, [1.42], False); tr, te = X[X.split == 'train'], X[X.split == 'test']
    P = per_sample(te, fitpred(tr, te, 30)).loc[SUB.sample_id]
    P142 = P
    if SCALES in ('avg', 'fine'):   # 'fine' = values from the 4.5 px/mm ridge alone; the router below always uses the 1.42 px/mm ridge
        ps = [per_sample(x[x.split == 'test'], fitpred(x[x.split == 'train'], x[x.split == 'test'], 30)).loc[SUB.sample_id] for x in _designs()]
        P = pd.DataFrame(fix(sum(p.values for p in ps) / len(ps)), index=ps[0].index, columns=COLS) if SCALES == 'avg' else ps[1]
    St = stereo_table(os.path.join(CACHE, 'stereo_4.5_all_8-2.5.pkl'))
    ref = Y[Y['2'] >= SANDY]
    sand = route(P142 if SCALES == 'fine' else P, St, CFG['rule'], 0); sids = sand[sand].index
    pd.DataFrame({'sand': sand.astype(int), 'pred_lt2mm': (P142 if SCALES == 'fine' else P).loc[sand.index, '2'].round(2)}).rename_axis('sample').to_csv(os.path.join(CACHE, 'route_test.csv'), encoding='utf-8')   # which test soils the router calls sand (read by w4.py, stack_d50.py)
    P = sand_tail(P, sids, ref, CFG['tail'], St)
    Po = oof(X, {s: s for s in TRAIN_IDS}); gv = [s for s in TRAIN_IDS if Po.at[s, '2'] < SANDY]
    cb, b20 = gravel_biases(Po, St, TRAIN_IDS) if CFG['gmode'] == 'cover' else (0.0, 0.0)
    if CFG['g2w']:
        fit = g2_fit(Po, St, TRAIN_IDS); P = gravel_p2(P, sand[~sand].index, St, fit, CFG['g2w'])
        cb = float((cover63(gravel_p2(Po, gv, St, fit, CFG['g2w']), gv, St) - Y.loc[gv, '6.3']).mean())
    P = gravel_tail(P, sand[~sand].index, St, CFG['gw'], CFG['gmode'], cb, b20)
    E = native_sand(sids) if native else None
    if E is not None:  # 0.63/2 mm of sands: half regressor, half native measurement; 0.2 follows the 0.63 change
        old063 = P.loc[sids, '0.63'].copy()
        for c in ('0.63', '2'):
            P.loc[sids, c] = 0.5 * P.loc[sids, c] + 0.5 * E.loc[sids, c]
        P.loc[sids, '0.2'] *= P.loc[sids, '0.63'] / old063.clip(lower=1e-6)
    P[COLS] = fix(P[COLS].values)
    if fines:
        Q, _ = apply_prior(P.loc[sids]); P.loc[Q.index] = Q
    out = P.reset_index().rename(columns={'index': 'sample_id'}).round(4)
    out[COLS] = fix(out[COLS].values)
    check_submission(out)
    tag = f"final_{'fines' if fines else 'nofines'}{'_native' if E is not None else ''}{'_grav' if CFG['gmode'] == 'cover' else ''}{'_g2w%g' % CFG['g2w'] if CFG['g2w'] else ''}{'_ravg' if SCALES == 'avg' else '_rfine' if SCALES == 'fine' else ''}"
    path = os.path.join(SUBS, f'{tag}.csv'); out.to_csv(path, index=False)
    return path, out, list(sids), E


if __name__ == '__main__' and 'write' in sys.argv:
    for native in (True, False):  # final A (native sands) and final B (hedge on the native axis); both with the fines rule
        path, out, sids, E = make_test(True, native)
        print('wrote', path, '| sand-like:', len(sids), '| native:', E is not None)
    pd.set_option('display.width', 220); print(out.set_index('sample_id').round(1).to_string())
    if E is not None:
        print(E.round(1).to_string())
    sys.exit()

if __name__ == '__main__':
    F = pd.read_pickle(os.path.join(CACHE, 'feats.pkl'))  # own cache
    X = design(F, [1.42], False)
    St = stereo_table(os.path.join(CACHE, 'stereo_4.5_all_8-2.5.pkl'))
    loso = {s: s for s in TRAIN_IDS}; site = site_groups()
    P_loso, P_site = oof(X, loso), oof(X, site)
    truth_sandy = Y['2'] >= SANDY
    print('stone cover > 2 mm (train, by true class):')
    print(pd.DataFrame({'cov_gt2': St.loc[TRAIN_IDS, 'cov_gt2'], 'true<2': Y['2'], 'pred<2(loso)': P_loso['2']}).round(3).sort_values('cov_gt2').to_string())
    print('test:', St.loc[SUB.sample_id, ['cov_gt2', 'st_6.3', 'st_20']].round(3).to_string())
    grid = []
    for rule in ['pred']:
        for tail in ['median', 'cover2']:
            for gw, gmode in [(0, 'blend'), (0.5, 'blend'), (0.5, 'blend63'), (0.5, 'cover')]:
                for fines in [False]:
                    cfg = dict(rule=rule, tail=tail, gw=gw, gmode=gmode, fines=fines)
                    e1, r1 = loso_eval(P_loso, St, cfg, loso); e2, _ = loso_eval(P_site, St, cfg, site)
                    wrong = sorted(set(r1[r1 != truth_sandy].index))
                    grid.append(dict(**cfg, LOSO=e1.mean(), site=e2.mean(), sandLOSO=e1[truth_sandy].mean(),
                                     gravLOSO=e1[~truth_sandy].mean(), misrouted=','.join(wrong)))
    G = pd.DataFrame(grid)
    print(G.round(2).to_string(index=False))
    G.to_csv(os.path.join(CACHE, 'final_grid.csv'), index=False)
