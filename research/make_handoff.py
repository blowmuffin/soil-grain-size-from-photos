"""Hand-over helper (written at the freeze, 2026-11-29). Both modes write inside this folder only; nothing is uploaded.

python -P research/make_handoff.py kit
    -> handoff/soil_private_kit_<date>.zip : PRIVATE backup. Every tracked file, the whole git history as a bundle,
       the cache inputs of the build (about 23 MB) and repro/. It holds other participants' material (in the history
       and in research/p2p, research/reference) and must never be published or sent to anyone.
       Not inside: data/ (competition photos and labels), external/, the large kernel outputs.
python -P research/make_handoff.py public [logs=0]
    -> public_export/ : the tree for the public repository. Our own code and documents only, plus a generated
       README.md, NOTICE.md and .gitignore. Then it scans the tree and exits 1 if it finds anything that must not be
       public (other participants' files, images, a Windows user path, an e-mail address, a token).
       logs=0 leaves out the long working logs and keeps WRITEUP.md and RULES.md only.
Publish only after the deadline (2026-11-30 11:00 UTC), as a NEW repository made from public_export/ with one fresh
commit. Never push this folder's own git history: it contains other participants' notebooks. See HANDOFF_REPO.md.
"""
import datetime, fnmatch, hashlib, os, re, shutil, subprocess, sys, zipfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
GIT = ['git', '-c', f'safe.directory={ROOT.replace(os.sep, "/")}', '-c', 'core.autocrlf=false']
git = lambda *a: subprocess.run(GIT + list(a), capture_output=True, text=True, encoding='utf-8', errors='replace')
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
TRACKED = [f for f in git('ls-files').stdout.split('\n') if f]
KERNELS8 = ('cnn', 'cnn3', 'cnn4', 'cnn5', 'cnn6', 'cnn7', 'dino', 'dino2')
CACHE_INPUTS = ['feats.pkl', 'stereo_4.5_all_8-2.5.pkl', 'stereo_14_test_8-2.5-0.8-0.25.pkl', 'stereo_19.5_test_8-2.5-0.8-0.25.pkl', 'kaggle_native/native_summary.csv', 'kaggle_sam/masks.csv', 'kaggle_sam/photos.csv',
                'stack_d50_test.csv', 'route_test.csv', 'audit.log', 'rerun_compare.csv', 'zoom_by_soil.csv'] + [f'kaggle_{v}/{n}' for v in KERNELS8 for n in ('comp_pred.csv', 'oof_14.csv', 'metrics.json')] + \
               [f'native_scratch/stereo_{p}_test_8-2.5-0.8-0.25.pkl' for p in ('14', '19.5')]


def kit():
    os.makedirs('handoff', exist_ok=True); day = datetime.datetime.now().strftime('%Y-%m-%d_%H%M'); out = f'handoff/soil_private_kit_{day}.zip'; bundle = 'handoff/soil_history_PRIVATE.bundle'
    dirty = [l for l in git('status', '--porcelain').stdout.split('\n') if l and not l.startswith('??')]
    r = git('bundle', 'create', bundle, '--all'); assert r.returncode == 0 and os.path.exists(bundle), r.stderr
    rows, miss = [], []
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        def add(p, arc=None):
            if os.path.isfile(p):
                z.write(p, arc or p); rows.append(f'{sha(p)}  {os.path.getsize(p):>10}  {arc or p}')
            else:
                miss.append(p)
        for f in TRACKED: add(f)
        for c in CACHE_INPUTS: add(os.path.join('cache', c).replace(os.sep, '/'))
        for d, _, fs in os.walk('repro'):
            for f in fs: add(os.path.join(d, f).replace(os.sep, '/'))
        add(bundle, 'git_history_PRIVATE_do_not_publish.bundle')
        z.writestr('KIT_README.txt', 'PRIVATE backup of the soil-grain-size project, made ' + day + '.\nIt contains the git history with other participants\' notebooks: never publish it, never send it to anyone.\n'
                   'Restore: unzip into an empty folder; "git clone git_history_PRIVATE_do_not_publish.bundle" gives the history; put the competition data back into data/ (from the competition\'s Data page, same Kaggle account).\n'
                   'Then: python -P research/audit.py rebuild=1 must exit 0. Read HANDOFF_REPO.md and HANDOFF.md first.\n\nSHA-256, size, path:\n' + '\n'.join(rows) + '\n')
    os.remove(bundle)
    print(f'wrote {out}: {os.path.getsize(out) / 1e6:.1f} MB, {len(rows)} files | tracked files with uncommitted changes: {len(dirty)} {dirty[:3]} | missing (not in the kit): {miss}')
    print('PRIVATE: copy it to a safe place of your own; never publish it.')


DOCS_CORE = ['WRITEUP.md', 'RULES.md']; DOCS_LOGS = ['EXPERIMENTS.md', 'PREDICTIONS.md', 'LESSONS.md', 'HANDOFF.md', 'LOOP.md', 'CLAUDE.md', 'PLAN.md']
INCLUDE = ['src/*', 'kernels/*', 'kaggle_src/*', 'research/audit.py', 'research/scorecard.py', 'research/selected.py', 'research/submit.py', 'research/make_handoff.py', 'research/submitted.csv', 'research/env_versions_*.json',
           'research/scripts_2026-11-27/*.py', 'research/scripts_2026-11-28/*.py', 'research/scripts_2026-11-29/*.py', 'research/notes/debate_template.md', 'research/notes/debate_*/verdict.md']
NEVER_PATH = re.compile(r'(^|/)(p2p|reference|public_nb|nb_outputs|nb_src|papers|data|cache|external)/|_their_|photogranulometry_arxiv|loop_owner\.json|PROMPT_FABLE|\.(jpe?g|png|gif|bmp|tiff?|heic|pkl|npy|zip|bundle|out|err)$', re.I)
NEVER_TEXT = {'a Windows user path': re.compile(r'[Cc]:[\\/]+Users[\\/]+[A-Za-z0-9_.-]+'), 'an e-mail address': re.compile(r'[A-Za-z0-9._%+-]+@(?!localhost\b)(?!anthropic\.com\b)[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}'),
              'a Kaggle token': re.compile(r'KGAT_[A-Za-z0-9]{8,}|"key"\s*:\s*"[0-9a-f]{20,}')}
README = """# Soil grain-size distributions from photos

Code and method description behind our two final submissions to the Kaggle competition `soil-grain-size-from-photos`
(cumulative % finer at 11 sieve sizes per soil, from phone photos).

**Result:** private score 10.86717 (log-weighted EMD, lower is better), rank 22 of 1070; public 17.44042.
What each rule did on the private soils: `WRITEUP.md` section 7.

- **Method, data, licences, how the public leaderboard was used, limitations:** `WRITEUP.md`.
- **Reproducing the two files:** `WRITEUP.md` section 6 (Kaggle notebooks in `kernels/`, then the local steps in `src/`).
  `python -P research/audit.py rebuild=1` regenerates both files from the cached kernel outputs and compares bytes.
- **The two files:** `subs/` (SHA-256 values in `research/submitted.csv`).
- **Rules we worked under:** `RULES.md`.

Not in this repository: the competition's photos and labels (competition rules, non-commercial use: get them from the
competition's Data page), the caches built from them, SandSnap (fetched from Zenodo record 7063226 by
`kernels/soil-sand-prep`), and other participants' notebooks.

Licence: Apache License 2.0 (see `LICENSE`). Attributions: `NOTICE.md`.
"""
NOTICE = """# NOTICE

This repository is licensed under the Apache License, Version 2.0.

Parts of it are ported from, or follow, work published by others:

- sadamtorres, "Soil PSD - Physics, Not Deep Learning" (Kaggle notebook, Apache 2.0): the multi-scale watershed
  segmentation in `src/stereo.py` and the extrapolation over two resolutions in `src/final.py` are ported from it; the
  same notebook contains the logit-PCA(3) ridge with alpha = 30 and the clean-sand fines rule that this pipeline also uses.
- takahitomizunobyts, "soil-texture-model-sam-cobble-measurement" (Kaggle notebook): the Segment Anything
  mask-generation settings (pred_iou_thresh 0.86, stability_score_thresh 0.90, 64 points per batch) and the idea of
  measuring stones with it. No code of it is copied.

Data and models used by the code (none is redistributed here):

- SandSnap: McFall, B., Buscombe, D., Whitmeyer, S., Young, D., Stever, S. (2022). The SandSnap Project: 2020 -- 2021
  sieved grain-size data and associated sediment imagery (v0.0.1). Zenodo. https://doi.org/10.5281/zenodo.7063226
  (CC BY 4.0).
- DINOv2 (Meta AI), code and weights, Apache 2.0. Segment Anything ViT-H (Meta AI), Apache 2.0.
- torchvision ResNet-18 / 34 / 50 with ImageNet weights (BSD-3-Clause code).
- Competition data: (c) the competition host; used under the competition rules, not included.
"""
LOGS_NOTE = """
The working logs that `WRITEUP.md` cites (`EXPERIMENTS.md`, `PREDICTIONS.md`, `LESSONS.md`, `HANDOFF.md`, `LOOP.md`,
`PLAN.md`) are not published here; references to them point to files that are not in this repository.
"""
IGNORE = "data/\ncache/\nexternal/\nrepro/\n__pycache__/\n*.pkl\n*.pyc\n*.zip\n*.bundle\nresearch/.submit.lock\n"


def public(logs=True):
    out = 'public_export'
    if os.path.isdir(out): shutil.rmtree(out)
    sys.path.insert(0, os.path.join(ROOT, 'research')); sys.path.insert(0, os.path.join(ROOT, 'src'))
    from scorecard import SELECTED
    want = set(DOCS_CORE + (DOCS_LOGS if logs else [])) | {f'subs/{n}.csv' for n in SELECTED}
    pick = [f for f in TRACKED if (f in want or any(fnmatch.fnmatch(f, p) or (p.endswith('/*') and f.startswith(p[:-1])) for p in INCLUDE)) and not NEVER_PATH.search(f)]
    for f in pick:
        d = os.path.join(out, f); os.makedirs(os.path.dirname(d), exist_ok=True); shutil.copyfile(f, d)
    # .gitattributes: no line-ending conversion, so subs/*.csv keep the bytes hashed in research/submitted.csv
    for name, text in (('README.md', README + ('' if logs else LOGS_NOTE)), ('NOTICE.md', NOTICE), ('.gitignore', IGNORE), ('.gitattributes', '* -text\n')):
        open(os.path.join(out, name), 'w', encoding='utf-8', newline='\n').write(text)
    bad = []; n = 0
    for d, _, fs in os.walk(out):
        for f in fs:
            p = os.path.join(d, f); rel = os.path.relpath(p, out).replace(os.sep, '/'); n += 1
            if NEVER_PATH.search(rel): bad.append((rel, 'a path that must stay private'))
            try: t = open(p, encoding='utf-8', errors='replace').read()
            except Exception: continue
            for what, pat in NEVER_TEXT.items():
                k = len(pat.findall(t))
                if k: bad.append((rel, f'{what} ({k} times)'))
    left = sorted(f for f in TRACKED if f not in pick); size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(out) for f in fs)
    print(f'public_export/: {n} files, {size / 1e6:.2f} MB (logs {"in" if logs else "left out"}) | tracked files left out: {len(left)}')
    by = {}
    for f in left: by[f.split('/')[0] if '/' in f else '(root)'] = by.get(f.split('/')[0] if '/' in f else '(root)', 0) + 1
    print('left out, by top folder:', by)
    print('finals in the export:', [f for f in pick if f.startswith('subs/')])
    if bad:
        print('SCAN FAILED, do not publish:'); [print('  ', r, '->', w) for r, w in bad[:40]]; sys.exit(1)
    print('scan passed: no private path, image, Windows user path, e-mail address or token in the export.')
    print('Still by hand before publishing: add LICENSE (Apache-2.0), read NOTICE.md, publish only after the deadline, as a NEW repository with one fresh commit.')


if __name__ == '__main__':
    A = sys.argv[1:]
    if A[:1] == ['kit']: kit()
    elif A[:1] == ['public']: public(logs='logs=0' not in A)
    else: sys.exit(__doc__)
