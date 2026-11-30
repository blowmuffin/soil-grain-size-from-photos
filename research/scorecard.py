"""Scorecard: every piece of evidence we have about a candidate file, in one table (step 2 of LOOP.md).
Diagnostic only; nothing here writes or changes a submission file.

python -P research/scorecard.py <file> [<file> ...] [ref=<file>]      (names in subs/, with or without .csv)
  -> prints one row per file and appends it to cache/scorecard.csv

Columns (evidence grade in brackets, see LOOP.md):
  valid        check_submission passes
  moved, mv_pub, mv_priv   number of soils whose row differs from the reference (default: the best scored file) and the
               EMD moved, summed over the public / private soils  [exact]
  scored       real public score if the file was submitted (EXPERIMENTS / Kaggle list, kept in SCORED below)  [S]
  pred         public score predicted by the public re-fit, mean and range over its 4 best fits                [R]
  bs63         EMD of the BS6-3 row to the score-derived BS6-3 values at 0.2 and 0.63 mm (cache/bs63_fit.csv)     [R]
  nb_pub       mean EMD to the public notebooks' median row on the 3 public soils                              [N]
  nb_lidl, nb_sand   EMD to that median on Lidl / mean over the 6 private sands (they may be wrong there)      [N]
  to_F1, to_F2 summed EMD to the current finals on the 7 private soils (how much of a hedge the file is)       [exact]
"""
import glob, os, sys
import numpy as np
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from common import COLS, emd, check_submission  # noqa: E402

SCORED = {'sub_ridge_1.42_tex_a30': 74.32357, 'sub_ridge_1.42_tex_a30_sandprior': 57.11076, 'final_fines': 55.82863, 'final_fines_native': 55.40152,
          'final_fines_grav': 51.95969, 'final_fines_grav_ln02': 48.43705, 'final_w4_s0.56_cls_g2w1_s20mean_s63mean': 49.37152,
          'final_w4_s0.56_csyn_s20mean': 52.14391, 'final_w4_s0.56_cls_nog2': 51.31389, 'final_w4_s0.42_cls_g2w1_s20mean_s63mean': 49.14424,
          'final_w4_s0.42_c0.2_g2w1_s20mean_s63mean': 45.8683,
          'final_w4_s0.56_ens_c0.2,0.63_top_g2w0_s20sam_c63_grfine': 17.7534,
          'final_w4_s0.46_ens_c0.2,0.63_top_g2w0_s20sam_c63_grfine': 19.1762,
          'final_w4_s0.56_dino_c0.2,0.63_top_g2w0_s20sam_c63_grfine': 18.26091,
          'final_w4_s0.56_ens_c0.2,0.63_top_ffclean_g2w0_s20sam_c63_grfine': 17.44042,
          'final_w4_s0.56_dino_c0.2,0.63_top_ffclean_g2w0_s20sam_c63_grfine': 17.94793,
          'final_w4_s0.56_dino_c0.2,0.63_top_ffclean_g2w0_s20long_c63_grfine': 17.20642,
          'final_w4_ssize_dino_c0.2,0.63_top_ffclean_g2w0_s20long_c63_grfine': 17.20046,
          'final_w4_ssize_dino_c0.2,0.63_top_nat2_ffclean_g2w0_s20long_c63_grfine': 17.42624}          # add every new score here (and in research/scripts_2026-11-27/public_refit2.py)
FINALS = ('final_w4_ssize_dino_c0.2,0.63_top_nat2_ffclean_g2w0_s20long_c63_grfine', 'final_w4_s0.56_ens_c0.2,0.63_top_ffclean_g2w0_s20sam_c63_grfine')   # 11-29 21:56: the user's "Yes, second final" (21:35) put the native-resolution 2 mm value of the sand rows into the second final (ledger row 24). Before that, 21:02 to 21:56: 'final_w4_ssize_dino_c0.2,0.63_top_ffclean_g2w0_s20long_c63_grfine' (size-dependent sorting, ledger row 22); 19:28 to 21:02: 'final_w4_s0.56_dino_c0.2,0.63_top_ffclean_g2w0_s20long_c63_grfine' (long-axis stone line, ledger row 16)
SELECTED = ('final_w4_ssize_dino_c0.2,0.63_top_nat2_ffclean_g2w0_s20long_c63_grfine', 'final_w4_s0.56_ens_c0.2,0.63_top_ffclean_g2w0_s20sam_c63_grfine')   # what Kaggle shows as selected: refs 59112580 (17.42624) and 59055675 (17.44042), read through research/selected.py on 11-29 22:57 IST after the user's fourth swap (debate 5: 4 of 6). Equal to FINALS. Earlier selections: 59024635 + 59027954 until 11-28 night, 59055675 + 59027954 until 11-29 10:39, 59055675 + 59085269 until 19:45, 59055675 + 59106767 until 21:13, 59055675 + 59110535 ('final_w4_ssize_dino_c0.2,0.63_top_ffclean_g2w0_s20long_c63_grfine', 17.20046) until 22:57
PUB = ['HPC_Airbus BS6-3', 'HPC_Audorfring', 'HPC_Muenster_BS6_9_0-10m']; LIDL = 'HPC_Testfeld Lidl WHV'


def rd(name):
    name = name[:-4] if name.endswith('.csv') else name
    return pd.read_csv(os.path.join(ROOT, 'subs', name + '.csv')).rename(columns=str).set_index('sample_id')[COLS]


def notebook_median(ids):
    N = []
    for f in glob.glob(os.path.join(ROOT, 'research', 'nb_outputs', '**', '*.csv'), recursive=True):
        try:
            N.append(pd.read_csv(f).rename(columns=str).set_index('sample_id').loc[ids, COLS].values)
        except Exception:
            pass
    return pd.DataFrame(np.median(N, 0), index=ids, columns=COLS)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if '=' not in a or a.endswith('.csv') or a.startswith('final_') or a.startswith('sub_')]
    opt = dict(a.split('=', 1) for a in sys.argv[1:] if a.startswith('ref='))
    ref_name = opt.get('ref', min(SCORED, key=SCORED.get)); REF = rd(ref_name); ids = list(REF.index)
    priv = [s for s in ids if s not in PUB]; psand = [s for s in priv if s != LIDL]
    NB = notebook_median(ids); F1, F2 = rd(FINALS[0]), rd(FINALS[1])
    tp = os.path.join(ROOT, 'cache', 'public_refit2_truths.npy'); T = np.load(tp)[:4] if os.path.exists(tp) else None
    bp = os.path.join(ROOT, 'cache', 'bs63_fit.csv'); bs = pd.read_csv(bp).sort_values('misfit').iloc[0] if os.path.exists(bp) else None
    rows = []
    for a in args:
        name = a[:-4] if a.endswith('.csv') else a; raw = pd.read_csv(os.path.join(ROOT, 'subs', name + '.csv'))
        try:
            check_submission(raw); ok = True
        except Exception as e:
            ok = False; print('INVALID', name, repr(e))
        A = rd(name); e = pd.Series(emd(REF.values, A.loc[ids].values), index=ids); mv = e[e > 0.05]
        r = dict(file=name, valid=ok, moved=len(mv), mv_pub=float(e[PUB].sum()), mv_priv=float(e[priv].sum()), scored=SCORED.get(name, np.nan))
        if T is not None:
            x = A.loc[PUB].values; pe = np.array([[emd(x[j][None], t[j][None])[0] for j in range(3)] for t in T]).sum(1) / 3
            r.update(pred=pe.mean(), pred_lo=pe.min(), pred_hi=pe.max())
        if bs is not None:
            t = A.loc[PUB[0]].values.astype(float).copy(); row = t.copy(); t[4:6] = [bs['0.2'], bs['0.63']]; r['bs63'] = float(emd(row[None], t[None])[0])   # only 0.2 and 0.63 mm are pinned by the scores (all fits agree); 2 and 6.3 mm are not
        en = pd.Series(emd(NB.values, A.loc[ids].values), index=ids)
        r.update(nb_pub=en[PUB].mean(), nb_lidl=en[LIDL], nb_sand=en[psand].mean(),
                 to_F1=float(emd(F1.loc[priv].values, A.loc[priv].values).sum()), to_F2=float(emd(F2.loc[priv].values, A.loc[priv].values).sum()))
        rows.append(r)
    D = pd.DataFrame(rows); out = os.path.join(ROOT, 'cache', 'scorecard.csv')
    D.assign(ref=ref_name, when=pd.Timestamp.now().strftime('%m-%d %H:%M')).to_csv(out, mode='a', header=not os.path.exists(out), index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
    print('reference:', ref_name, f'({SCORED.get(ref_name, float("nan")):.2f})'); print(D.assign(file=D.file.str.replace('final_w4_', '', regex=False).str[:46]).round(1).to_string(index=False))
