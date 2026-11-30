"""Second re-fit of the public soils, now with the right sand (Airbus BS6-3), all 12 own scores and 5 verified
notebook scores. Diagnostic only: predicts the public score of candidate files so submissions are not wasted;
no number from here goes into a file. Truth model: BS6-3 free at 0.2 / 0.63 / 2 / 6.3 mm, zero at 0.002 / 0.0063 /
0.02 mm (established exactly by the 17.44042 score of the ff=clean file; until 11-29 these cells kept the fines rule's
ridge proportions 0.18 / 0.47 / 1.24, which made every ff=clean file look about 0.3 public points worse than it is) and
the rule's 2.78 % at 0.063 mm (bounded above by the scores); Audorfring and Muenster free monotone at 0.063 ... 63 mm
with a free fines share. Notebook files: the one that was scored (swathiha: pick3, not pick1; fixed 11-29).
python -P research/scripts_2026-11-27/public_refit2.py [seeds=6] -> cache/public_refit2.csv (+ _truths.npy)
"""
import os, sys, glob
import numpy as np, pandas as pd
from scipy.optimize import differential_evolution
sys.path.insert(0, 'src')
from common import COLS, emd
OWN = {'sub_ridge_1.42_tex_a30': 74.32357, 'sub_ridge_1.42_tex_a30_sandprior': 57.11076, 'final_fines': 55.82863, 'final_fines_native': 55.40152, 'final_fines_grav': 51.95969,
       'final_fines_grav_ln02': 48.43705, 'final_w4_s0.56_cls_g2w1_s20mean_s63mean': 49.37152, 'final_w4_s0.56_csyn_s20mean': 52.14391, 'final_w4_s0.56_cls_nog2': 51.31389,
       'final_w4_s0.42_cls_g2w1_s20mean_s63mean': 49.14424, 'final_w4_s0.42_c0.2_g2w1_s20mean_s63mean': 45.8683,
          'final_w4_s0.56_ens_c0.2,0.63_top_g2w0_s20sam_c63_grfine': 17.7534,
          'final_w4_s0.46_ens_c0.2,0.63_top_g2w0_s20sam_c63_grfine': 19.1762,
          'final_w4_s0.56_dino_c0.2,0.63_top_g2w0_s20sam_c63_grfine': 18.26091,
          'final_w4_s0.56_ens_c0.2,0.63_top_ffclean_g2w0_s20sam_c63_grfine': 17.44042,
          'final_w4_s0.56_dino_c0.2,0.63_top_ffclean_g2w0_s20sam_c63_grfine': 17.94793}
NB = {'swathiha': 19.42515, 'wangyiz': 19.69802, 'sadamtorres': 20.39573, 'takahito': 36.18733}   # prvsiyan's file on disk is not the scored version
NB_FILE = {'swathiha': 'submission_pick3_clean_fines.csv'}   # the scored file when a notebook left several (research/p2p/swathiha.md:9)
rd = lambda p: pd.read_csv(p).rename(columns=str).set_index('sample_id')[COLS]
ids = list(rd('subs/final_fines_grav.csv').index); PUB = ['HPC_Airbus BS6-3', 'HPC_Audorfring', 'HPC_Muenster_BS6_9_0-10m']
F = [rd(f'subs/{k}.csv').loc[PUB].values for k in OWN]
for n in NB:
    d = [x for x in glob.glob('research/nb_outputs/*') if n in x][0]; fs = [f for f in glob.glob(d + '/**/*.csv', recursive=True) if 'stereo' not in f]
    f = [x for x in fs if os.path.basename(x) == NB_FILE[n]][0] if n in NB_FILE else fs[0]; F.append(rd(f).loc[PUB].values)
F = np.array(F); OBS = 3 * np.array(list(OWN.values()) + list(NB.values())); W = np.array([1.0] * len(OWN) + [0.5] * len(NB)); nO = len(OWN)
BASE = rd('subs/final_fines_grav.csv').loc[PUB].values
FR = np.array([0.08, 0.2, 0.45])


def truth(x):
    t = np.full((3, 11), 100.0)
    s = BASE[0].copy(); s[:3] = 0.0; s[4:8] = np.sort(x[0:4]); t[0] = s   # BS6-3: zeros below 0.063 mm (17.44042), 0.063 mm = the rule's 2.78
    for j, o in ((1, 4), (2, 11)):
        v = np.sort(x[o:o + 7]); t[j, 3:10] = v; t[j, :3] = v[0] * FR
    return t


def pred(x):
    t = truth(x); return sum(emd(F[:, j], np.repeat(t[j][None], len(F), 0)) for j in range(3))


if __name__ == '__main__':
    A = dict(seeds='6'); A.update(a.split('=') for a in sys.argv[1:]); rows, T = [], []
    for seed in range(int(A['seeds'])):
        r = differential_evolution(lambda x: (W * np.abs(pred(x) - OBS)).sum(), [(0, 100)] * 18, seed=seed, maxiter=500, popsize=10, tol=1e-9, polish=False)
        res = pred(r.x) - OBS; t = truth(r.x); T.append(t)
        rows.append(dict(seed=seed, mis_own=np.abs(res[:nO]).sum(), mis_nb=np.abs(res[nO:]).sum(), **{f'{n}{c}': t[j, COLS.index(c)] for j, n in ((0, 'S'), (1, 'A'), (2, 'M')) for c in (('0.2', '0.63', '2') if j == 0 else ('0.063', '0.63', '2', '6.3', '20', '63'))}))
    R = pd.DataFrame(rows).sort_values('mis_own'); R.to_csv('cache/public_refit2.csv', index=False); np.save('cache/public_refit2_truths.npy', np.array(T)[R.seed.values])
    pd.set_option('display.width', 250); print(R.round(1).to_string(index=False))
