"""Diagnostic only (nothing here goes into a submission): compare our files with the submission files that public
notebooks produced on Kaggle (research/nb_outputs, fetched 11-27 with `kaggle kernels output`). Public scores from
their own pages as recorded in research/RESEARCH_2026-11-25.md. Prints per-soil EMD and key columns."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, 'src')
from common import SUB, COLS, emd, _norm
NB = {'swathiha 19.43': 'swathiha_photos-to-sieve-curves-the-fines-question/submission_pick3_clean_fines.csv',
      'arsen123 19.52': 'arsen123_soil-blend-of-two-reproduced-public-pipelines/submission.csv',
      'wangyiz 19.70': 'wangyiz_soil-psd-from-photos-10-lessons-gpu-ensemble/submission.csv',
      'astonjin 20.13': 'astonjin2001_soil-psd-color-invariant-dinov2-convnext-huber-sam/submission.csv',
      'sadamtorres 20.7': 'sadamtorres_soil-psd-physics-not-deep-learning/submission.csv',
      'prvsiyan 22.28': 'prvsiyan_trying-some-soil-stuff/submission.csv'}
OURS = ['final_fines_grav_ln02', 'final_w4_ln02sands', 'final_w4_s0.56', 'final_w4_s0.42']
ids = {_norm(s): s for s in SUB.sample_id}
def rd(p):
    d = pd.read_csv(p, encoding='utf-8'); d['sample_id'] = d.sample_id.map(lambda s: ids[_norm(s)])
    return d.set_index('sample_id').loc[SUB.sample_id, COLS].astype(float)
N = {k: rd(os.path.join('research/nb_outputs', v)) for k, v in NB.items()}
O = {k: rd(f'subs/{k}.csv') for k in OURS}
front = list(N)[:5]; med = pd.DataFrame(np.median([N[k].values for k in front], axis=0), index=SUB.sample_id, columns=COLS)
short = lambda s: s.replace('HPC_', '').replace('Kleinkummerfeld', 'KK').replace('Testfeld ', '')[:14]
pd.set_option('display.width', 250)
print('consensus (median of 5 notebooks scoring 19.4-20.7 public), key columns:')
print(med[['0.063', '0.2', '0.63', '2', '6.3', '20', '63']].round(1).rename(index=short).to_string())
sp = np.mean([emd(N[k].values, med.values) for k in front], axis=0)
T = pd.DataFrame({'nb spread': sp}, index=SUB.sample_id)
for k in OURS: T[k.replace('final_', '')] = emd(O[k].values, med.values)
T.loc['MEAN all 10'] = T.mean(); T.loc['mean 7 sands'] = T.loc[[s for s in SUB.sample_id if 'Airbus' in s or 'Klein' in s]].mean()
print('\nEMD to the consensus per soil (nb spread = mean distance of the 5 notebooks to their own median):')
print(T.round(1).rename(index=short).to_string())
c = ['0.2', '0.63', '2']
for s in SUB.sample_id:
    if 'Airbus' in s or 'Klein' in s:
        print(f"{short(s):14s} 0.2/0.63/2  notebooks " + ' | '.join('/'.join(f'{v:.0f}' for v in N[k].loc[s, c]) for k in front) + '  || w4_s0.56 ' + '/'.join(f'{v:.0f}' for v in O['final_w4_s0.56'].loc[s, c]))
