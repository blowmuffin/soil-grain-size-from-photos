"""Per-soil LOSO EMD of the non-sand train soils under the routes that give the candidate Lidl rows (11-27).
ridge = plain texture ridge; rules = gravel_tail 'cover' (ln02 row); g2w0.5 / g2w1 = + cover line at 2 mm.
python -P research/scripts_2026-11-27/lidl_routes.py -> cache/lidl_routes.csv
"""
import os, sys, io, contextlib
import pandas as pd
sys.path.insert(0, 'src')
import final as F
from common import CACHE, SUB
X = F.design(pd.read_pickle(os.path.join(CACHE, 'feats.pkl')), [1.42], False)
St = F.stereo_table(os.path.join(CACHE, 'stereo_4.5_all_8-2.5.pkl'))
out = {}
for name, groups in (('loso', {s: s for s in F.TRAIN_IDS}), ('site', F.site_groups())):
    P = F.oof(X, groups)
    for tag, cfg in (('ridge', dict(gw=0, gmode='blend')), ('rules', dict(gw=0.5, gmode='cover')), ('g2w0.5', dict(gw=0.5, gmode='cover', g2w=0.5)), ('g2w1', dict(gw=0.5, gmode='cover', g2w=1.0))):
        e, r = F.loso_eval(P, St, dict(rule='pred', tail='cover2', fines=False, **cfg), groups)
        out[f'{name}_{tag}'] = e[~r]
D = pd.DataFrame(out).dropna(how='all'); D['true2'] = F.Y.loc[D.index, '2']; D['true6.3'] = F.Y.loc[D.index, '6.3']; D['cov_gt2'] = St.loc[D.index, 'cov_gt2']
D = D.sort_values('cov_gt2'); D.loc['MEAN'] = D.mean(); D.to_csv(os.path.join(CACHE, 'lidl_routes.csv'))
pd.set_option('display.width', 250); print(D.round(1).to_string())
print('test cov_gt2:', St.loc[[s for s in SUB.sample_id if 'Airbus' not in s and 'Klein' not in s], 'cov_gt2'].round(3).to_dict())
