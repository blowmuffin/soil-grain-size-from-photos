"""Sand d50 from the classical routes only (no CNN): mean in log space of two feature families, both calibrated on
SandSnap sieve truth by site and both already computed:
  W = calibrated native watershed, 4 feature sets (src/calib_native.py -> cache/calib_native_test.csv)
  T = texture ridge at 14 px/mm, texture-only and texture+watershed (src/ss_texture.py -> cache/ss_texture_test.csv)
Adds columns cls = (W + T) / 2 and csyn = (cls + syn) / 2 (syn from src/synth_corr.py: finer hedge) to
cache/stack_d50_test.csv. Why not the CNN: EXPERIMENTS 'PUBLIC SET IDENTIFIED' (it reads lab sand coarse).

python -P src/classical_d50.py   (after stack_d50.py and synth_corr.py)
"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import CACHE  # noqa: E402

if __name__ == '__main__':
    p = os.path.join(CACHE, 'stack_d50_test.csv'); T = pd.read_csv(p, encoding='utf-8').set_index('sample')
    W = np.log(pd.read_csv(os.path.join(CACHE, 'calib_native_test.csv'), encoding='utf-8').set_index('sample').filter(regex=r'^d50\|')).mean(1)
    X = np.log(pd.read_csv(os.path.join(CACHE, 'ss_texture_test.csv'), encoding='utf-8').set_index('sample')[['d50|ridge_tex', 'd50|ridge_tex+ws']]).mean(1)
    T['W'], T['T'] = W.reindex(T.index), X.reindex(T.index); assert T[['W', 'T']].notna().all().all()
    T['cls'] = (T.W + T['T']) / 2; T['csyn'] = (T.cls + T.syn) / 2; T.to_csv(p, encoding='utf-8')
    print(np.exp(T[['W', 'T', 'cls', 'syn', 'csyn', 'cnn']]).round(3).to_string())
