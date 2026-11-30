"""Evidence pack for the pre-freeze red team (11-28). Diagnostic only: reads cache/ and subs/, writes one markdown
file under research/notes/. Nothing here feeds a submission file.
python -P research/scripts_2026-11-28/redteam_pack.py -> research/notes/redteam_2026-11-28_pack.md
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, 'src')
from common import CACHE, COLS, emd

T = '_c0.2,0.63_top_g2w0_s20sam_c63_grfine'
rd = lambda n: pd.read_csv(f'subs/{n}.csv').rename(columns=str).set_index('sample_id')[COLS]
short = lambda s: s.replace('HPC_', '').replace('Kleinkummerfeld', 'KK').replace('Airbus ', '').replace('Testfeld ', '').replace('Muenster_BS6_9_0-10m', 'Muenster')
CNN = ['cnn', 'cnn3', 'cnn4', 'cnn5', 'cnn6', 'cnn7']; DINO = ['dino', 'dino2']
out = []
P = lambda *a: out.append(' '.join(str(x) for x in a))


def tab(df, nd=2):
    df = df.round(nd)
    P('| ' + ' | '.join([df.index.name or ''] + [str(c) for c in df.columns]) + ' |'); P('|' + '---|' * (len(df.columns) + 1))
    for i, r in df.iterrows():
        P('| ' + ' | '.join([str(i)] + [str(v) for v in r.values]) + ' |')
    P('')


route = pd.read_csv(os.path.join(CACHE, 'route_test.csv')); P('<!-- route_test columns:', list(route.columns), '-->')
d50 = pd.read_csv(os.path.join(CACHE, 'stack_d50_test.csv')).set_index('sample'); sands = list(d50.index)
comp = {v: pd.read_csv(os.path.join(CACHE, f'kaggle_{v}', 'comp_pred.csv')) for v in CNN + DINO}
comp = {v: c[(c.split == 'test') & (c.R == 14.0)].assign(photo=lambda x: x.path.str.split('/').str[-1]) for v, c in comp.items()}

P('# Evidence pack for the pre-freeze red team (built 11-28 by `research/scripts_2026-11-28/redteam_pack.py`)\n')
P('All d50 values are ln(mm) unless marked mm. EMD = the competition metric per soil (lower is better); one EMD point on one private soil = 0.14 private score points.\n')

P('## 1. Median grain size read by every model, per sand-routed test soil (ln d50; medians over windows at 14 px/mm)\n')
M = pd.DataFrame({v: comp[v].groupby('sample').mu_p.median() for v in CNN + DINO}).loc[sands]
M['ens (6 CNN mean)'] = d50.ens; M['dino (ViT-S, ViT-B mean)'] = d50.dino; M['ens - dino'] = d50.ens - d50.dino; M['classical cls'] = d50.cls
M.index = [short(s) for s in M.index]; M.index.name = 'soil'; M = M.rename(columns={'dino': 'ViT-S', 'dino2': 'ViT-B'}); tab(M)
mm = pd.DataFrame({'ens mm': np.exp(d50.ens), 'dino mm': np.exp(d50.dino), 'cls mm': np.exp(d50.cls)}); mm.index = [short(s) for s in mm.index]; mm.index.name = 'soil'; tab(mm, 3)

P('## 2. Spread between photos (per-photo median of ln d50, then min / max / SD over photos; n = photos)\n')
rows = []
for s in sands:
    pc = pd.concat([comp[v][comp[v]['sample'] == s].groupby('photo').mu_p.median() for v in CNN], axis=1).mean(axis=1)
    pdn = pd.concat([comp[v][comp[v]['sample'] == s].groupby('photo').mu_p.median() for v in DINO], axis=1).mean(axis=1)
    c0 = comp['cnn'][comp['cnn']['sample'] == s]
    rows.append(dict(soil=short(s), n=len(pc), camera=c0.cam.iloc[0], ppm=round(float(c0.eff_ppm.median()), 1), cnn_min=pc.min(), cnn_max=pc.max(), cnn_sd=pc.std(),
                     dino_min=pdn.min(), dino_max=pdn.max(), dino_sd=pdn.std(), per_photo_gap_min=(pc - pdn).min(), per_photo_gap_max=(pc - pdn).max()))
tab(pd.DataFrame(rows).set_index('soil'))

P('## 3. Sorting the CNNs themselves predict (sig_p, SandSnap-calibrated; its skill on SandSnap is modest, r about 0.45-0.52)\n')
S = pd.DataFrame({v: comp[v].groupby('sample').sig_p.median() for v in CNN}).loc[sands]; S['mean'] = S.mean(axis=1); S.index = [short(s) for s in S.index]; S.index.name = 'soil'; tab(S, 3)

P('## 4. Rows of the two finals and of the code-built alternatives on the seven private soils (% finer)\n')
F = {'F2 ens s0.56': rd('final_w4_s0.56_ens' + T), 'F1 dino s0.56': rd('final_w4_s0.56_dino' + T), 'ens2 s0.56': rd('final_w4_s0.56_ens2' + T), 'ens s0.46': rd('final_w4_s0.46_ens' + T)}
try:
    F['ens s0.56, Lidl half cover line'] = rd('final_w4_s0.56_ens_c0.2,0.63_top_s20sam_c63_grfine')
except Exception as ex:
    P('(half-cover-line file not found:', ex, ')')
pub = ['HPC_Airbus BS6-3', 'HPC_Audorfring', 'HPC_Muenster_BS6_9_0-10m']; priv = [s for s in F['F2 ens s0.56'].index if s not in pub]
show = ['0.063', '0.2', '0.63', '2', '6.3', '20', '63']
for s in priv:
    t = pd.DataFrame({k: v.loc[s, show] for k, v in F.items()}).T; t.index.name = short(s); tab(t, 1)

P('## 5. EMD between files, per private soil (how far apart the candidate rows are)\n')
base = F['F2 ens s0.56']
E = pd.DataFrame({k: emd(base.loc[priv].values.astype(float), v.loc[priv].values.astype(float)) for k, v in F.items() if k != 'F2 ens s0.56'}, index=[short(s) for s in priv])
E.loc['sum'] = E.sum(); E.loc['private points'] = E.loc['sum'] / 7; E.index.name = 'vs F2'; tab(E)

P('## 6. SandSnap out-of-fold check of the two families (GroupKFold by site; truth = sieve d50)\n')
o = lambda v: pd.read_csv(os.path.join(CACHE, f'kaggle_{v}', 'oof_14.csv')).groupby('sample').agg(p=('mu_p', 'median'), mu=('mu', 'first'))
C = pd.concat([o(v).p for v in CNN], axis=1).mean(axis=1); Dn = pd.concat([o(v).p for v in DINO if os.path.exists(os.path.join(CACHE, f'kaggle_{v}', 'oof_14.csv'))], axis=1).mean(axis=1)
O = pd.DataFrame({'cnn': C, 'dino': Dn, 'mu': o('dino').mu}).dropna(); O['gap'] = O.cnn - O.dino
P(f'- n = {len(O)} samples. MAE ln d50: CNN family {np.abs(O.cnn - O.mu).mean():.3f}, DINO family {np.abs(O.dino - O.mu).mean():.3f}, their mean {np.abs((O.cnn + O.dino) / 2 - O.mu).mean():.3f}, better-of-two {np.minimum(np.abs(O.cnn - O.mu), np.abs(O.dino - O.mu)).mean():.3f}.')
P(f'- Bias (prediction - truth): CNN {np.mean(O.cnn - O.mu):+.3f}, DINO {np.mean(O.dino - O.mu):+.3f}. Truth range ln d50 {O.mu.min():.2f} to {O.mu.max():.2f} (mm {np.exp(O.mu.min()):.2f} to {np.exp(O.mu.max()):.2f}).')
for lo, hi in ((0.15, 9), (0.2, 9)):
    b = O[(O.gap.abs() >= lo) & (O.gap.abs() < hi)]
    if len(b):
        u = (b.mu - b.dino) / b.gap
        P(f'- Samples where the families differ by >= {lo} ln (n = {len(b)}; CNN coarser in {int((b.gap > 0).sum())}): truth nearer CNN in {int((u > 0.5).sum())}, nearer DINO in {int((u <= 0.5).sum())}; '
          f'truth outside both readings in {int(((u < 0) | (u > 1)).sum())}; MAE CNN {np.abs(b.cnn - b.mu).mean():.3f}, DINO {np.abs(b.dino - b.mu).mean():.3f}, mean {np.abs((b.cnn + b.dino) / 2 - b.mu).mean():.3f}.')
co = O[O.mu > np.log(0.45)]
P(f'- Coarse beach sands (true d50 > 0.45 mm, n = {len(co)}): bias CNN {np.mean(co.cnn - co.mu):+.3f}, DINO {np.mean(co.dino - co.mu):+.3f}; MAE CNN {np.abs(co.cnn - co.mu).mean():.3f}, DINO {np.abs(co.dino - co.mu).mean():.3f}.')
for nm, col in (('CNN family', 'cnn'), ('DINO family', 'dino')):
    hi = O[O[col] > np.log(0.45)]
    P(f'- Conditioned on the PREDICTION (the case of the two coarse test sands): samples that the {nm} reads coarser than 0.45 mm (n = {len(hi)}): truth - prediction = {np.mean(hi.mu - hi[col]):+.3f} ln (SD {np.std(hi.mu - hi[col]):.3f}); positive = truth coarser than read.')
sl = np.polyfit(O.cnn, O.mu, 1); sd_ = np.polyfit(O.dino, O.mu, 1)
P(f'- Calibration line truth = a + b * prediction over all samples: CNN b = {sl[0]:.2f}, DINO b = {sd_[0]:.2f} (b > 1 means the family compresses the range).')
P('')

P('## 7. DINO zoom test (`cache/kaggle_dino/zoom.csv`): shift of the predicted ln d50 when the window is rescaled; ideal = ln(zoom)\n')
z = pd.read_csv(os.path.join(CACHE, 'kaggle_dino', 'zoom.csv')); z['shift'] = z.mu_p1 - z.mu_p
P('- columns:', list(z.columns), '; src values:', z.src.value_counts().to_dict())
g = z.groupby(['src', 'zoom'])['shift'].agg(['mean', 'std', 'count']).round(3); g['ideal'] = (-np.log(g.index.get_level_values('zoom'))).round(3)
P(''); P('```'); P(g.to_string()); P('```\n')
zc = z[z['sample'].notna()]
if len(zc):
    gz = zc.groupby(['sample', 'zoom'])['shift'].mean().unstack('zoom').round(3); gz.index = [short(s) for s in gz.index]; gz.index.name = 'test soil'; tab(gz, 3)

os.makedirs('research/notes', exist_ok=True)
open('research/notes/redteam_2026-11-28_pack.md', 'w', encoding='utf-8').write('\n'.join(out) + '\n')
print('lines', len(out))
