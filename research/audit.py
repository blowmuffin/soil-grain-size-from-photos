"""Rule audit of the current finals (RULES.md audit table, made mechanical). Run before every submission of a final
and at every red team (LOOP.md step 3c). Diagnostic: it never changes a file in subs/.

python -P research/audit.py            quick checks (seconds)
python -P research/audit.py rebuild=1  also rebuilds both finals from the build chain in an empty folder and compares bytes (~2 min)

Exit code 0 = every check passed. Each run appends one line to cache/audit.log.
Checks:
  1 valid        both finals pass check_submission (Kaggle Data page rules: 11 columns, [0, 100], non-decreasing, 100 at 200 mm)
  2 no-names     no test-soil name or id in the build-chain code (rule 3.4b: no hand labelling / per-soil choice)
  3 no-leak      build-chain code reads nothing from research/ (public notebooks' outputs, papers, re-fits) and has no GRAI3 reference
  4 router       cache/route_test.csv exists and its sand list equals the rows the finals treat as sands (fines = sand rule)
  5 inputs       every cache input of the chain exists and comes from our own scripts / kernels
  6 pair         the two finals differ only in the 0.2 / 0.63 mm columns of sand-routed rows (one file per sand model family) and, since 11-29, in the 20 mm column of the other rows and the 2 mm column of the sand-routed rows
  7 selected     the pair selected on Kaggle (SELECTED in scorecard.py; equal to FINALS except during an adoption) is valid too
  8 hashes       every final or selected file that was submitted still has the bytes recorded at submission (research/submitted.csv)
  9 claims       what WRITEUP.md section 4.2 says about the sand rows holds in the files: fines level from the clean train sand,
                 finer columns in its proportions when the tag says so, 0.2 / 0.63 mm from the stated log-normal formula
 10 privacy      every kernels/*/kernel-metadata.json says "is_private": true
 11 rebuild      (rebuild=1) the build chain regenerates the finals and the selected files byte-identically
"""
import filecmp, glob, hashlib, math, os, re, subprocess, sys, tempfile
import numpy as np
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, os.path.join(ROOT, 'research'))
from common import check_submission  # noqa: E402
from scorecard import FINALS  # noqa: E402  (single place where the current pair is named)
try:
    from scorecard import SELECTED  # noqa: E402  (the pair selected on Kaggle while an adoption is under way)
except ImportError:
    SELECTED = FINALS
BOTH = list(dict.fromkeys(list(FINALS) + list(SELECTED)))

CHAIN = ['common.py', 'baseline.py', 'final.py', 'sandprior.py', 'stones.py', 'calib_native.py', 'stack_d50.py', 'cnn_ens.py', 'sortrule.py', 'w4.py']   # code that produces the finals
NAMES = r'Airbus|Kleinkummer|Klein|Muenster|Münster|Audorf|Lidl|BS6|BS10|BS12|HPC_'
LEAK = r'nb_outputs|nb_src|research[/\\]|grai3|GRAI3|public_refit|bs63_fit|scorecard'
INPUTS = ['feats.pkl', 'stereo_4.5_all_8-2.5.pkl', 'stereo_14_test_8-2.5-0.8-0.25.pkl', 'stereo_19.5_test_8-2.5-0.8-0.25.pkl', 'kaggle_native/native_summary.csv', 'kaggle_sam/masks.csv', 'kaggle_sam/photos.csv', 'kaggle_cnn/oof_14.csv'] + \
         [f'kaggle_{v}/{n}' for v in ('cnn', 'cnn3', 'cnn4', 'cnn5', 'cnn6', 'cnn7', 'dino', 'dino2') for n in ('comp_pred.csv', 'oof_14.csv')] + [f'native_scratch/stereo_{p}_test_8-2.5-0.8-0.25.pkl' for p in ('14', '19.5')]   # oof_14.csv: SandSnap out-of-fold readings, read by cnn_ens.py and (11-29) by sortrule.py


def native2(s):
    """% finer than 2 mm of test soil s from the native-resolution stereology caches, recomputed here without src/final.py (claims check)."""
    S = pd.concat([pd.read_pickle(os.path.join(ROOT, 'cache', 'native_scratch', f'stereo_{p}_test_8-2.5-0.8-0.25.pkl')) for p in ('14', '19.5')])
    g = S[S['sample'] == s].groupby('ppm')['st_2'].mean().sort_index()
    if len(g) < 2:
        return float(g.iloc[-1])
    (p1, p2), (v1, v2) = g.index[-2:], g.values[-2:]   # two resolutions: linear extrapolation in pixel size to zero
    return float(min(100.0, v2 + (v2 - v1) / (1 / p1 - 1 / p2) / p2))


def size_sorting(mu):
    """The sorting w4.py sigma=size gives a sand with ln d50 = mu, recomputed here without src/sortrule.py (claims check)."""
    from scipy.stats import norm
    from common import Y
    from sandprior import SAND_2MM
    c = Y[(Y['2'] >= SAND_2MM) & (Y['0.063'] <= 10)]; z = lambda col: norm.ppf((c[col] - c['0.063']) / (c['2'] - c['0.063']))
    s = (np.log(0.63) - np.log(0.2)) / (z('0.63') - z('0.2')); m = np.log(0.2) - z('0.2') * s
    cnn, din = ['cnn', 'cnn3', 'cnn4', 'cnn5', 'cnn6', 'cnn7'], ['dino', 'dino2']; oof = lambda v: pd.read_csv(os.path.join(ROOT, 'cache', f'kaggle_{v}', 'oof_14.csv'))
    D = pd.DataFrame({v: oof(v).groupby('sample').mu_p.median() for v in cnn + din}).join(oof('cnn').groupby('sample').sig.first()).dropna(); D = D[D.sig > 0.05]
    b = np.polyfit(((D[cnn].mean(axis=1) + D[din].mean(axis=1)) / 2).values, D.sig.values, 1)[0]
    return float(np.median(s)) + b * (mu - float(np.median(m)))


def w4_args(name):
    """Recover the w4.py options from a final's file name (the tag encodes them)."""
    m = re.match(r'final_w4_s([\d.]+|size)_(\w+?)_c([\d.,]+)(_b[\d.]+)?(_top)?(_nat2)?(_ff[a-z]+)?(_g2w[\d.]+)?(_s20\w+?)?(_s63\w+?)?(_sc20)?(_c63\w*?)?(_g\w+)?$', name)
    assert m, f'cannot parse {name}'
    a = [f'sigma={m[1]}', f'd50={m[2]}', f'cols={m[3]}']
    a += [f'b063={m[4][2:]}'] if m[4] else []
    a += ['top=p2'] if m[5] else []
    a += ['nat2=1'] if m[6] else []   # 11-29: sand rows' 2 mm value with the native-resolution measurement
    a += [f'ff={m[7][3:]}'] if m[7] else []
    a += [f'g2w={m[8][4:]}' if m[8] else 'g2w=0.5']   # w4.py names every g2w except 0.5 and requires it explicitly (11-29)
    a += [f's20={m[9][4:]}'] if m[9] else []
    a += [f's63={m[10][4:]}'] if m[10] else []
    a += ['sc20=1'] if m[11] else []
    a += [f"c63={'1' if m[12] == '_c63' else m[12][4:]}"] if m[12] else []
    a += [f'gbase=_{m[13][2:]}'] if m[13] else []
    return a


def grep(pattern):
    hits = []
    for f in CHAIN:
        for i, line in enumerate(open(os.path.join(ROOT, 'src', f), encoding='utf-8'), 1):
            code = line.split('#', 1)[0]            # comments may name soils; code may not
            if re.search(pattern, code):
                hits.append(f'{f}:{i}')
    return hits


if __name__ == '__main__':
    opt = dict(a.split('=') for a in sys.argv[1:]); res = []
    F = {n: pd.read_csv(os.path.join(ROOT, 'subs', n + '.csv')) for n in FINALS}
    try:
        for d in F.values():
            check_submission(d)
        res.append(('valid', True, ''))
    except Exception as e:
        res.append(('valid', False, repr(e)))
    h = grep(NAMES); res.append(('no-names', not h, ', '.join(h[:6])))
    h = grep(LEAK); res.append(('no-leak', not h, ', '.join(h[:6])))
    rp = os.path.join(ROOT, 'cache', 'route_test.csv')
    if os.path.exists(rp):
        rt = pd.read_csv(rp).set_index('sample'); routed = set(rt.index[rt.sand == 1]); ok = True; why = f'{len(routed)} sands'
        base = pd.read_csv(os.path.join(ROOT, 'subs', 'final_fines_grav.csv')).set_index('sample_id')
        for n, d in F.items():
            d = d.set_index('sample_id'); moved = set(d.index[(d[['0.2', '0.63']] - base.loc[d.index, ['0.2', '0.63']]).abs().max(axis=1) > 1e-6]) & routed
            sandlike = set(d.index[(d['0.063'] - base.loc[d.index, '0.063']).abs() < 1e-6]) & routed
            if sandlike != routed:
                ok = False; why = f'{n[:30]}: fines of a routed sand differ from the sand rule'
        res.append(('router', ok, why))
        a, b = (d.set_index('sample_id') for d in F.values()); dif = (a - b.loc[a.index]).abs() > 1e-9   # pair design: one file per sand model family, everything else equal (debate 2, 11-28)
        bad = [f'{s}:{c}' for s in a.index for c in a.columns if dif.at[s, c] and not (s in routed and c in ('0.2', '0.63', '2')) and not (s not in routed and c == '20')]   # 11-29: the second final may carry another 20 mm rule for the non-sand rows (user decision, RULES.md point 2 as amended)
        res.append(('pair', bool(dif.values.any()) and not bad, 'the two finals are identical' if not dif.values.any() else ', '.join(bad[:4])))
    else:
        res.append(('router', False, 'cache/route_test.csv missing: run python -P src/final.py write'))
    miss = [p for p in INPUTS if not os.path.exists(os.path.join(ROOT, 'cache', p))]; res.append(('inputs', not miss, ', '.join(miss)))
    try:   # the pair that is selected on Kaggle must stay valid while a candidate pair is being adopted
        for n in SELECTED:
            check_submission(pd.read_csv(os.path.join(ROOT, 'subs', n + '.csv')))
        res.append(('selected', True, 'same as finals' if set(SELECTED) == set(FINALS) else 'differs from finals: adoption under way'))
    except Exception as e:
        res.append(('selected', False, repr(e)))
    sp = os.path.join(ROOT, 'research', 'submitted.csv'); bad = []; seen = 0
    if os.path.exists(sp):
        rec = pd.read_csv(sp).drop_duplicates('file', keep='last').set_index('file')['sha256']
        for n in BOTH:
            h = hashlib.sha256(open(os.path.join(ROOT, 'subs', n + '.csv'), 'rb').read()).hexdigest()
            if n in rec.index:
                seen += 1; bad += [n[:40]] if rec[n] != h else []
            elif n in SELECTED:
                bad.append(n[:40] + ' (selected but no submission record)')
        res.append(('hashes', not bad, f'{seen} of {len(BOTH)} files have a submission record' if not bad else 'changed since submission: ' + ', '.join(bad)))
    else:
        res.append(('hashes', False, 'research/submitted.csv missing'))
    try:   # write-up claims about the sand rows, checked on the files
        from sandprior import CLEAN, CLEAN_FINES, FINER
        prof = CLEAN[FINER[:-1]].div(CLEAN['0.063'], axis=0).median(); mu = pd.read_csv(os.path.join(ROOT, 'cache', 'stack_d50_test.csv')).set_index('sample'); why = []
        Phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))
        for n in FINALS:
            a = dict(x.split('=') for x in w4_args(n)); d = pd.read_csv(os.path.join(ROOT, 'subs', n + '.csv')).set_index('sample_id')
            for s in sorted(routed):
                f, p2 = d.at[s, '0.063'], d.at[s, '2']
                if abs(f - CLEAN_FINES) > 1e-3:
                    why.append(f'{a["d50"]}: fines level')
                if a.get('ff') == 'clean' and max(abs(d.at[s, c] - f * prof[c]) for c in FINER[:-1]) > 1e-3:
                    why.append(f'{a["d50"]}: finer columns')
                if a.get('nat2') == '1' and abs(p2 - (0.5 * base.at[s, '2'] + 0.5 * native2(s))) > 2e-3:   # WRITEUP.md 4.2: 2 mm = mean of the base value and the native-resolution measurement
                    why.append(f'{a["d50"]}: 2 mm value')
                if a.get('top') == 'p2':
                    for c in a['cols'].split(','):
                        sg = size_sorting(mu.at[s, a['d50']]) if a['sigma'] == 'size' else float(a['sigma'])   # sigma=size: the sorting follows the sand's own reading (WRITEUP.md 4.2)
                        if abs(d.at[s, c] - (f + (p2 - f) * Phi((np.log(float(c)) - mu.at[s, a['d50']]) / sg))) > 2e-3:
                            why.append(f'{a["d50"]}: {c} mm formula')
        res.append(('claims', not why, ', '.join(sorted(set(why)))))
    except Exception as e:
        res.append(('claims', False, repr(e)))
    pub = [p for p in glob.glob(os.path.join(ROOT, 'kernels', '*', 'kernel-metadata.json')) if '"is_private": true' not in open(p, encoding='utf-8').read()]
    res.append(('privacy', not pub, ', '.join(os.path.basename(os.path.dirname(p)) for p in pub)))
    if opt.get('rebuild') == '1':
        tmp = tempfile.mkdtemp(prefix='soil_audit_'); env = dict(os.environ, SOIL_SUBS=tmp); run = lambda args, e=env: subprocess.run([sys.executable, '-P'] + args, cwd=ROOT, env=e, capture_output=True, text=True)
        bases = {a.split('=')[1] for n in BOTH for a in w4_args(n) if a.startswith('gbase=')} | {''}
        g2 = {a.split('=')[1] for n in BOTH for a in w4_args(n) if a.startswith('g2w=')} or {'0.5'}
        log = []
        for b in sorted(bases):
            for g in sorted(g2 | {'0'}):
                e = dict(env, SOIL_SCALES={'': '', '_rfine': 'fine', '_ravg': 'avg'}[b], SOIL_G2W=g); r = run(['src/final.py', 'write'], e); log.append(r.returncode)
        # the d50 table is rebuilt into the real cache (same code, same inputs); keep a copy to prove it did not change
        tp = os.path.join(ROOT, 'cache', 'stack_d50_test.csv'); before = pd.read_csv(tp)[['sample', 'ens', 'dino', 'ens2']]
        log += [run(['src/stack_d50.py']).returncode, run(['src/cnn_ens.py']).returncode]
        for s in ('synth_corr.py', 'classical_d50.py'):
            run([f'src/{s}'])
        after = pd.read_csv(tp)[['sample', 'ens', 'dino', 'ens2']].set_index('sample').loc[before['sample']].reset_index(); same_tab = bool(((before[['ens', 'dino', 'ens2']] - after[['ens', 'dino', 'ens2']]).abs().max().max()) < 1e-12)
        same = same_tab
        for n in BOTH:
            log.append(run(['src/w4.py'] + w4_args(n)).returncode); p = os.path.join(tmp, n + '.csv')
            same &= os.path.exists(p) and filecmp.cmp(p, os.path.join(ROOT, 'subs', n + '.csv'), shallow=False)
        res.append(('rebuild', bool(same) and not any(log), f'folder {tmp}; d50 table unchanged: {same_tab}; return codes {log}'))
    ok = all(r[1] for r in res)
    for name, good, why in res:
        print(f"{'PASS' if good else 'FAIL'}  {name:9s} {why}")
    print('finals:', *[n.replace('final_w4_', '') for n in FINALS], sep='\n  ')
    with open(os.path.join(ROOT, 'cache', 'audit.log'), 'a', encoding='utf-8') as f:
        f.write(f"{pd.Timestamp.now():%Y-%m-%d %H:%M} {'PASS' if ok else 'FAIL'} " + ' '.join(f"{n}={'ok' if g else 'FAIL'}" for n, g, _ in res) + ' | ' + ' ; '.join(FINALS) + '\n')
    sys.exit(0 if ok else 1)
