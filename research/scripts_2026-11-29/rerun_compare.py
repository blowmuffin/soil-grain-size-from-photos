"""Reproduction check of 11-29: the four CNN kernels that had run only once (soil-sand-cnn4 .. -cnn7) were run again;
compare their outputs (cache/kaggle_<v>_rerun) with the outputs the finals were built from (cache/kaggle_<v>).
Read-only on both; writes cache/rerun_compare.csv.   python -P research/scripts_2026-11-29/rerun_compare.py
"""
import hashlib, json, os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); CACHE = os.path.join(ROOT, 'cache')
V = [v for v in ('cnn4', 'cnn5', 'cnn6', 'cnn7') if os.path.exists(os.path.join(CACHE, f'kaggle_{v}_rerun', 'comp_pred.csv'))]
RT = pd.read_csv(os.path.join(CACHE, 'route_test.csv'), encoding='utf-8').set_index('sample'); sands = list(RT.index[RT.sand == 1])
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()[:12]
rows, shift = [], {}
for v in V:
    a, b = os.path.join(CACHE, f'kaggle_{v}'), os.path.join(CACHE, f'kaggle_{v}_rerun'); r = dict(kernel=v)
    for f in ('comp_pred.csv', 'oof_14.csv'):
        same = sha(os.path.join(a, f)) == sha(os.path.join(b, f)); r[f + ' identical'] = same
        if not same:
            x, y = pd.read_csv(os.path.join(a, f)), pd.read_csv(os.path.join(b, f))
            r[f + ' max |d mu_p|'] = float(np.abs(x.mu_p.values - y.mu_p.values).max()) if len(x) == len(y) else np.nan
    x, y = pd.read_csv(os.path.join(a, 'comp_pred.csv')), pd.read_csv(os.path.join(b, 'comp_pred.csv'))
    rd = lambda c: c[(c.split == 'test') & (c.R == 14.0)].groupby('sample').mu_p.median().reindex(sands)
    shift[v] = rd(y) - rd(x); r['max |shift| of a test sand reading (ln)'] = float(shift[v].abs().max())
    m0, m1 = json.load(open(os.path.join(a, 'metrics.json'))), json.load(open(os.path.join(b, 'metrics.json'))); k = next(iter(m0['metrics']))
    r['cv error first run'] = m0['metrics'][k].get('mae_ln_d50'); r['cv error re-run'] = m1['metrics'][k].get('mae_ln_d50')
    lg = [f for f in os.listdir(b) if f.endswith('.log')]; r['re-run log'] = lg[0] if lg else ''
    rows.append(r)
if not rows:
    sys.exit('no re-run output found under cache/kaggle_cnn?_rerun')
T = pd.DataFrame(rows).set_index('kernel'); pd.set_option('display.width', 250); print(T.T.to_string())
S = pd.DataFrame(shift); ens = S.sum(axis=1) / 6   # the family reading is the mean of six kernels; the two others (cnn, cnn3) were re-run earlier with identical outputs
print('shift of the CNN-family reading (`ens`) of each sand-routed test soil if the re-run outputs replaced the first ones, in ln d50:'); print(ens.round(5).to_string())
print('largest shift: %.5f ln = about %.3f EMD on that soil (39 EMD per ln)' % (ens.abs().max(), 39 * ens.abs().max()))
T.to_csv(os.path.join(CACHE, 'rerun_compare.csv'))
