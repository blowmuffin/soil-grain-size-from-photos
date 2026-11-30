"""Do the classical features (texture DoG + watershed, 14 px/mm, SandSnap-calibrated by site) predict SORTING?
And how stable is the classical d50 across the photos of each test sand? Diagnostic; reads cache/kaggle_prep."""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
IN = 'cache/kaggle_prep'; LAB = ['d10', 'd16', 'd25', 'd50', 'd65', 'd75', 'd84', 'd90']; ZP = norm.ppf([.10, .16, .25, .50, .65, .75, .84, .90])
F = pd.read_csv(f'{IN}/feats.csv'); F = F[F.R == 14.0]
tex = [c for c in F.columns if c[:1] in 'ep' and c[1:].isdigit()] + ['centroid', 'grad'] + [c for c in F.columns if c.startswith('ls')]
ws = [c for c in F.columns if c.startswith('ws_')]
ss = pd.read_csv(f'{IN}/meta_ss.csv').merge(F, on='key'); fit_ = np.array([np.polyfit(ZP, np.log(r), 1) for r in ss[LAB].values.astype(float)])
ss['mu'], ss['sig'] = fit_[:, 1], fit_[:, 0]; ss['grp'] = np.where(ss.site.str.startswith('tiles_'), 's' + ss['sample'].astype(str), ss.site); ss = ss.dropna(subset=ws)
te = pd.read_csv(f'{IN}/meta_comp.csv').merge(F, on=['key', 'R']); te = te[(te.split == 'test') & te['sample'].str.contains('Airbus|Kleinkummer')].dropna(subset=ws)
te['photo'] = te.path.str.extract(r'\((\d)\)')[0].fillna('0')
mk = lambda: make_pipeline(StandardScaler(), Ridge(10.0)); res = {}
for tgt in ('sig', 'mu'):
    S0 = ss.groupby('sample')[tgt].first()
    for name, cols in (('tex', tex), ('tex+ws', tex + ws), ('ws', ws)):
        y = ss[tgt].values; oof = np.zeros(len(y))
        for tr, va in GroupKFold(5).split(ss, y, ss.grp):
            oof[va] = mk().fit(ss[cols].values[tr], y[tr]).predict(ss[cols].values[va])
        Sp = pd.Series(oof, index=ss.index).groupby(ss['sample']).mean(); t = S0.loc[Sp.index]
        m = mk().fit(ss[cols].values, y); te[f'{tgt}|{name}'] = m.predict(te[cols].values)
        print(f'{tgt} {name:7s} CV MAE {np.abs(Sp - t).mean():.3f} (constant {np.abs(t - t.median()).mean():.3f})  r {np.corrcoef(Sp, t)[0, 1]:.2f}')
pd.set_option('display.width', 220)
G = te.groupby('sample').agg(**{'sig tex': ('sig|tex', 'median'), 'sig tex+ws': ('sig|tex+ws', 'median'), 'd50 tex': ('mu|tex', lambda x: np.exp(x.median())), 'd50 ws': ('mu|ws', lambda x: np.exp(x.median()))})
pp = te.groupby(['sample', 'photo'])['mu|tex+ws'].median().apply(np.exp).unstack().round(3)
print(G.round(3).join(pp.apply(lambda r: ' / '.join(f'{v:.2f}' for v in r.dropna()), axis=1).rename('d50 tex+ws per photo')).to_string())
print('read of the public sand KK 2-3: d50 0.348, sigma 0.545 | SandSnap sigma quantiles 5/50/95 %:', ss.groupby('sample').sig.first().quantile([.05, .5, .95]).round(2).tolist())
