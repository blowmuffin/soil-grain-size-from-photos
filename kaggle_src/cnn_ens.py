"""Ensemble sand d50 from the CNN versions (kernels soil-sand-cnn, -cnn3 ... -cnn7; outputs in cache/kaggle_cnn*).
Per test sand: median ln d50 over its windows at 14 px/mm per version, then the mean over versions.
SandSnap grouped-CV MAE of ln d50: v1 0.135, v3 0.131, v4 0.135, v5 0.129, mean of the four 0.128.
Adds column `ens` to cache/stack_d50_test.csv (run after src/stack_d50.py), and from the DINOv2 kernels `dino`
(the DINOv2 ridge family: mean of its backbones) and `ens2` (mean of the CNN-family and DINO readings).
Every listed kernel output must be present (since 11-29 a missing one stops the script: skipping it would silently
change `ens` or `dino` under the same column and file names).

python -P src/cnn_ens.py [versions=cnn,cnn3,cnn4,cnn5,cnn6,cnn7] [dinos=dino,dino2]
"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import CACHE  # noqa: E402

if __name__ == '__main__':
    A = dict(versions='cnn,cnn3,cnn4,cnn5,cnn6,cnn7', dinos='dino,dino2'); A.update(a.split('=') for a in sys.argv[1:])
    need = [os.path.join(CACHE, f'kaggle_{v}', n) for v in A['versions'].split(',') + A['dinos'].split(',') if v for n in ('comp_pred.csv', 'oof_14.csv')]
    if [f for f in need if not os.path.exists(f)]:
        sys.exit('cnn_ens.py: kernel outputs missing (fetch them first; nothing was written): ' + ', '.join(f for f in need if not os.path.exists(f)))
    path = os.path.join(CACHE, 'stack_d50_test.csv'); T = pd.read_csv(path, encoding='utf-8').set_index('sample'); cols, oof = {}, {}
    for v in A['versions'].split(','):
        f = os.path.join(CACHE, f'kaggle_{v}', 'comp_pred.csv')
        C = pd.read_csv(f, encoding='utf-8'); C = C[(C.split == 'test') & (C.R == 14.0)]; cols[v] = C.groupby('sample').mu_p.median().reindex(T.index)
        O = pd.read_csv(os.path.join(CACHE, f'kaggle_{v}', 'oof_14.csv'), encoding='utf-8'); oof[v] = O.groupby('sample').agg(p=('mu_p', 'median'), mu=('mu', 'first'))
    D = pd.DataFrame(cols); assert D.notna().all().all(), D
    T['ens'] = D.mean(axis=1); T['ens_sd'] = D.std(axis=1)
    dv = [v for v in A['dinos'].split(',') if v]   # second family: frozen DINOv2 features + ridge (kernels/soil-sand-dino = ViT-S, -dino2 = ViT-B); presence checked above
    if dv:
        dc, do = {}, []
        for v in dv:
            C = pd.read_csv(os.path.join(CACHE, f'kaggle_{v}', 'comp_pred.csv'), encoding='utf-8'); C = C[(C.split == 'test') & (C.R == 14.0)]; dc[v] = C.groupby('sample').mu_p.median().reindex(T.index)
            do.append(pd.read_csv(os.path.join(CACHE, f'kaggle_{v}', 'oof_14.csv'), encoding='utf-8').groupby('sample').agg(p=('mu_p', 'median'), mu=('mu', 'first')))
        for v in dv:
            T['d_' + v] = dc[v]
        T['dino'] = pd.DataFrame(dc).mean(axis=1)   # family reading = mean over its backbones
        T['ens2'] = (T['ens'] + T['dino']) / 2      # mean of the two family readings (each family counts once)
        Od = pd.DataFrame({'p': pd.concat([o.p for o in do], axis=1).mean(axis=1), 'mu': do[0].mu})
        yc = next(iter(oof.values())).mu; pc = pd.concat([o.p for o in oof.values()], axis=1).mean(axis=1); j = yc.index.intersection(Od.index)
        print(f'SandSnap CV MAE ln d50 on {len(j)} samples: CNN family {np.abs(pc[j] - yc[j]).mean():.4f} | DINO ridge {np.abs(Od.p[j] - yc[j]).mean():.4f} | mean of the two {np.abs((pc[j] + Od.p[j]) / 2 - yc[j]).mean():.4f} | r of their errors {np.corrcoef(pc[j] - yc[j], Od.p[j] - yc[j])[0, 1]:.2f}')
    T.to_csv(path, encoding='utf-8')
    y = next(iter(oof.values())).mu; p = pd.concat([o.p for o in oof.values()], axis=1).mean(axis=1)
    print(f'versions: {list(cols)} | SandSnap CV MAE ln d50 of the ensemble: {np.abs(p - y).mean():.4f}')
    pd.set_option('display.width', 200); print(np.exp(D).round(3).join(np.exp(T[[c for c in ('ens', 'd_dino', 'd_dino2', 'dino', 'ens2') if c in T]]).round(3)).join(T[['ens_sd']].round(3)).to_string())
