"""Assembles a candidate final from code outputs only (nothing is fitted on test soils; test soils are never named here).

Inputs  subs/final_fines_grav[<base>].csv            sand rows start here (src/final.py write)
        subs/final_fines_grav[_g2w<w>][<gbase>].csv   non-sand rows (SOIL_G2W / SOIL_SCALES variants of final.py write)
        cache/route_test.csv                          which test soils the router calls sand (final.py)
        cache/stack_d50_test.csv                      ln d50 per sand, one column per route (stack_d50.py, cnn_ens.py, ...)
        cache/kaggle_sam/masks.csv                    stone masks (src/stones.py) for s20 / s63 / c63

Sands   F(d) = f + (top - f) * Phi((ln d - ln d50) / sigma) written into the columns `cols`
        f = the fines rule's % < 0.063 mm; top = 100, or with top=p2 the pipeline's % < 2 mm (the lognormal then
        describes only the sand fraction and the stone cover keeps the share coarser than 2 mm).
Non-sands  optional stone-cover values at 6.3 / 20 mm and a cobble cap at 63 mm, then isotonic repair.

python -P src/w4.py [sigma=0.56|size] [d50=ens|dino|ens2|stk|cnn|cls|csyn|ws|ivm|wsyn] [cols=0.2,0.63] [top=100|p2] [b063=1]
                    [p2=1] [sands=1] [gravel=1] [base=] [gbase=_rfine|_ravg] [g2w=0|0.5|1]
                    [s20=0|mean|sam|long|cap] [s63=0|mean|sam] [sc20=0|1] [c63=0|1|ratio|long] [nat2=0|1]
  nat2     nat2=1: the sand rows' 2 mm value is the mean of the base file's value and the share finer than 2 mm measured
           on the native-resolution photos (final.native_sand on cache/native_scratch/, two stereo.py runs made from
           scratch with the current code); file tag `_nat2`
  sigma   one sorting for every sand, or sigma=size: each sand's sorting follows its own d50 reading (src/sortrule.py:
           level from the clean train sand's label, slope from the SandSnap labels; file tag `_ssize`)
  cols    columns taken from the lognormal (default: 0.2, 0.63 and, with p2=1, 2 mm capped by the stone cover)
  b063     weight of the lognormal at 0.63 mm (< 1 blends it with the pipeline value)
  g2w      weight of the stone-cover line at 2 mm in the non-sand file (0 = none); required since 11-29, because the
           old default 0.5 left no mark in the file name (a name without `_g2w` means 0.5); base / gbase pick the ridge variant
  s20/s63  non-sands' 20 / 6.3 mm from the Segment-Anything stone line ('sam'), its mean with the rule ('mean'),
           or for 20 mm a cap at 100 - stone share ('cap'); sc20=1 scales the finer columns by new20 / old20
  c63      non-sands' 63 mm capped by the cobble share (1 = minor axis; ratio = share > 20 mm x A63 / A20; long = rejected on train)
  ff       ff=clean: the sand rows' columns finer than 0.063 mm follow the clean train sands' measured proportions
           (zero: no sedimentation test on clean sands) instead of the ridge's; default 0 keeps the fines rule's row
  sands=0  keep the sand rows of final_fines_grav_ln02; gravel=0 keep the base file's non-sand rows
Output  subs/final_w4_<tag>.csv; the tag encodes every non-default option (the audit script parses it back).
Current finals: sigma=<0.46|0.51|0.56> d50=ens|dino cols=0.2,0.63 top=p2 gbase=_rfine g2w=0 s20=sam c63=1
"""
import os, sys
from math import erf, sqrt
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import CACHE, SUBS, COLS, emd, fix, check_submission  # noqa: E402
from final import stereo_table  # noqa: E402

Phi = np.vectorize(lambda z: 0.5 * (1 + erf(z / sqrt(2))))


def rd(name):
    return pd.read_csv(os.path.join(SUBS, f'{name}.csv'), encoding='utf-8').set_index('sample_id')


if __name__ == '__main__':
    A = dict(sigma='0.56', d50='stk', sands='1', gravel='1', g2w=None, p2='1', s20='0', s63='0', cols='', b063='1', c63='0', base='', gbase=None, sc20='0', top='100', ff='0', nat2='0'); A.update(a.split('=') for a in sys.argv[1:])
    if A['g2w'] is None:
        sys.exit('w4.py: give g2w= explicitly (0 = no stone-cover line at 2 mm, as in the finals; 0.5 / 1 = with it)')
    sigma = None if A['sigma'] == 'size' else float(A['sigma'])   # sigma=size (11-29): each sand's sorting follows its own d50 reading (sortrule.py), set below
    LN =rd('final_fines_grav_ln02') if A['sands'] == '0' or os.path.exists(os.path.join(SUBS, 'final_fines_grav_ln02.csv')) else None   # only sands=0 needs it; otherwise it is just a printed reference
    L, G = (LN if A['sands'] == '0' else rd('final_fines_grav' + A['base'])), rd('final_fines_grav' + (f"_g2w{A['g2w']}" if A['g2w'] != '0' else '') + (A['base'] if A['gbase'] is None else A['gbase']))   # ln02 = final_fines_grav + sands' 0.2 mm, which sands=1 overwrites anyway
    RT = pd.read_csv(os.path.join(CACHE, 'route_test.csv'), encoding='utf-8').set_index('sample')   # written by final.py: router = ridge % < 2 mm >= 80
    sands = [s for s in L.index if RT.at[s, 'sand'] == 1]; rest = [s for s in L.index if s not in sands]
    P = L.copy()
    if A['gravel'] == '1':
        P.loc[rest] = G.loc[rest]
    if A['sands'] == '1':
        mu = pd.read_csv(os.path.join(CACHE, 'stack_d50_test.csv'), encoding='utf-8').set_index('sample')[A['d50']].reindex(sands)
        assert mu.notna().all()
        if sigma is None:   # one rule for every routed sand: level from the clean train sand's label, slope from SandSnap
            from sortrule import sigma_of
            sigma = sigma_of(mu); assert sigma.notna().all() and (sigma > 0.2).all() and (sigma < 1.2).all(), sigma
        if A['nat2'] == '1':   # 11-29: the sand rows' 2 mm value = mean of the base value (ridge + stone cover at 4.5 px/mm) and the share finer than 2 mm measured at native resolution; with top=p2 the 0.2 / 0.63 mm values follow
            from final import native_sand
            E = native_sand(sands, [os.path.join(CACHE, 'native_scratch', f'stereo_{p}_test_8-2.5-0.8-0.25.pkl') for p in ('14', '19.5')])
            if E is None:
                sys.exit('w4.py nat2=1: cache/native_scratch/ is missing; make it with SOIL_CACHE=<repo>/cache/native_scratch python -P src/stereo.py 14 test 8,2.5,0.8,0.25 and the same with 19.5')
            P.loc[sands, '2'] = 0.5 * P.loc[sands, '2'] + 0.5 * E.loc[sands, '2'].astype(float)
        f = P.loc[sands, '0.063']
        for c in (tuple(A['cols'].split(',')) if A['cols'] else ('0.2', '0.63') + (('2',) if A['p2'] == '1' else ())):   # cols=0.2 -> only that column from the lognormal
            cap = P.loc[sands, '2'] if A['top'] == 'p2' and c != '2' else 100.0   # top=p2: the lognormal describes the sand fraction only; the share coarser than 2 mm stays as the pipeline (stone cover) gives it
            v = f + (cap - f) * Phi((np.log(float(c)) - mu) / sigma)
            w = float(A['b063']) if c == '0.63' else 1.0   # b063 < 1: 0.63 mm = weighted mean of the lognormal and the pipeline value
            P.loc[sands, c] = w * v + (1 - w) * P.loc[sands, c]
        if A['ff'] == 'clean':   # sand rows' columns finer than 0.063 mm in the proportions measured on the clean train sands (sandprior.CLEAN: all zero there, the lab ran no sedimentation test), not in the ridge's proportions, which come from silty soils
            from sandprior import CLEAN, FINER
            prof = CLEAN[FINER[:-1]].div(CLEAN['0.063'], axis=0).median()
            for c in FINER[:-1]:
                P.loc[sands, c] = P.loc[sands, '0.063'] * prof[c]
        if A['p2'] == '1' and not A['cols']:
            cv2 =stereo_table(os.path.join(CACHE, 'stereo_4.5_all_8-2.5.pkl')).loc[sands, 'cv_2']
            P.loc[sands, '2'] = np.minimum(P.loc[sands, '2'], cv2)
    if A['s20'] != '0' or A['s63'] != '0':
        from stones import sam_lines
        SL = sam_lines(rest)
        SLong = sam_lines(rest, axis='major') if 'long' in (A['s20'], A['s63']) else None   # 'long' (11-29): the same line with stones counted by their long axis
        for col, opt in (('6.3', A['s63']), ('20', A['s20'])):
            if opt != '0':
                if opt == 'cap':   # Delesse without a fitted line: % finer than 20 mm <= 100 - area share of stones with minor axis >= 20 mm (6.3 mm column untouched)
                    if col != '20':
                        continue
                    from stones import stone_table
                    new = np.minimum(P.loc[rest, col], 100 - 100 * stone_table()[0].loc[rest, 'A20'])
                else:
                    new = SL[col] if opt == 'sam' else SLong[col] if opt == 'long' else (P.loc[rest, col] + SL[col]) / 2
                if col == '20' and A['sc20'] == '1':   # keep the size distribution of the material finer than 20 mm (train LOO 21.3 vs 21.9 unscaled)
                    below = COLS[:COLS.index('20')]; P.loc[rest, below] = P.loc[rest, below].mul(new / P.loc[rest, '20'].clip(lower=1e-6), axis=0)
                P.loc[rest, col] = new
    if A['c63'] == 'ratio':   # the stone line corrects the 20 mm share for stones the masks miss; give the > 63 mm class the same correction: share > 63 = share > 20 * A63 / A20
        from stones import stone_table
        S0 = 100 * stone_table()[0].loc[rest]
        P.loc[rest, '63'] = np.minimum(P.loc[rest, '63'], 100 - (100 - P.loc[rest, '20']) * (S0.A63 / S0.A20.clip(lower=1e-6)).clip(0, 1))
    if A['c63'] in ('1', 'long'):   # cobbles: % finer than 63 mm of the non-sands <= 100 - area share of stones with minor axis >= 63 mm (Delesse, no fitted constant; train soils all have share 0)
        from stones import stone_table
        a63 = 100 * stone_table(axis='major' if A['c63'] == 'long' else 'minor')[0].loc[rest, 'A63']   # 'long': stones whose long axis is >= 63 mm (partly buried cobbles show less than their sieve size)
        P.loc[rest, '63'] = np.minimum(P.loc[rest, '63'], 100 - a63)
    P[COLS] = fix(P[COLS].values)
    out = P.reset_index().round(4); out[COLS] = fix(out[COLS].values); check_submission(out)
    tag = 'final_w4' + (('_ssize' if A['sigma'] == 'size' else f"_s{sigma:g}") +('' if A['d50'] == 'stk' else '_' + A['d50']) + ('' if A['p2'] == '1' else '_nop2') + (f"_c{A['cols']}" if A['cols'] else '') + (f"_b{A['b063']}" if A['b063'] != '1' else '') + ('_top' if A['top'] == 'p2' else '') + ('_nat2' if A['nat2'] == '1' else '') + (f"_ff{A['ff']}" if A['ff'] != '0' else '') if A['sands'] == '1' else '_ln02sands') + ('' if A['gravel'] == '1' else '_nog2') + (f"_g2w{A['g2w']}" if A['gravel'] == '1' and A['g2w'] != '0.5' else '') + (f"_s20{A['s20']}" if A['s20'] != '0' else '') + (f"_s63{A['s63']}" if A['s63'] != '0' else '') + ('_sc20' if A['sc20'] == '1' else '') + ('_c63' if A['c63'] == '1' else '_c63long' if A['c63'] == 'long' else '_c63ratio' if A['c63'] == 'ratio' else '') + A['base'] + ('' if A['gbase'] is None else '_g' + A['gbase'].strip('_'))
    path = os.path.join(SUBS, tag + '.csv'); out.to_csv(path, index=False, encoding='utf-8')
    P = out.set_index('sample_id'); pd.set_option('display.width', 220)
    print('wrote', path); print(P.iloc[:, 3:9].round(1).to_string())
    refs = {k: rd(n) for k, n in (('ln02', 'final_fines_grav_ln02'), ('w3', 'final_w3_s0.56')) if os.path.exists(os.path.join(SUBS, n + '.csv'))}   # optional printed references
    print(pd.DataFrame({f'emd_vs_{k}': emd(R[COLS].values, P[COLS].values) for k, R in refs.items()}, index=P.index).round(1).T.to_string())
