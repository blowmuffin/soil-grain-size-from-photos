"""Test of research/submit.py's upload branch with a fake Kaggle client: nothing is uploaded, the real record is not touched."""
import os, shutil, sys, tempfile, types, io, contextlib
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.join(ROOT, 'research')); os.chdir(ROOT)
import submit
TMP = tempfile.mkdtemp(); submit.time.sleep = lambda s: None
TWIN = 'final_w4_s0.56_dino_c0.2,0.63_top_ffclean_g2w0_s20sam_c63_grfine'; KN = submit.kaggle_name(TWIN)
HEAD = 'ref,fileName,date,description,status,publicScore,privateScore\n'
OLD = '59055675,final_w4_s0.56_ens_c0.20.63_top_ffclean_g2w0_s20sam_c63_grfine.csv,2026-11-27 14:01:56.250000,"old, with a comma",SubmissionStatus.COMPLETE,17.44042,\n'
NEWROW = f'59999999,{KN},2026-11-29 00:05:00,"twin",SubmissionStatus.PENDING,,\n'
state = {}


def fake(*a):
    R = types.SimpleNamespace(stdout='', stderr='', returncode=0)
    if a[0] == 'submissions':
        assert '--page-size' in a
        state['lists'] += 1
        show = state['uploaded'] and state['lists'] > state['appear_after']
        R.stdout = 'Warning: something first\n' + HEAD + (NEWROW if show else '') + (NEWROW.replace('59999999', '59000001') if state.get('pre') else '') + OLD
    elif a[0] == 'submit':
        state['uploads'] += 1; state['uploaded'] = state['lands']; state['lists_at_upload'] = state['lists']
        state['appear_after'] = state['lists'] + state['lag']
        R.stdout = '100%|\u2588\u2588\u2588| 1.0k/1.0k\ufffd\n' + ('Successfully submitted to Predicting Soil Grain Size Distributions from Images' if state['says'] else '400 Client Error')
    return R


submit.kaggle = fake


def run(label, expect, args=('owner=94675994', 'msg=test'), **kw):
    state.clear(); state.update(dict(lists=0, uploads=0, uploaded=False, lands=True, says=True, lag=0, appear_after=10 ** 9, pre=False)); state.update(kw)
    submit.REC = os.path.join(TMP, label + '.csv'); shutil.copy(os.path.join(ROOT, 'research', 'submitted.csv'), submit.REC)
    submit.LOCK = os.path.join(TMP, label + '.lock')
    if kw.get('held'):
        open(submit.LOCK, 'w').write('x')
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = submit.main([TWIN + '.csv', *args])
    rows = open(submit.REC, encoding='utf-8').read().strip().split('\n'); last = rows[-1]
    rec = last.split(',')[0] if TWIN in last and 'through submit.py' in last else None
    got = (rc, state['uploads'], rec, os.path.exists(submit.LOCK))
    print(f"{'ok  ' if got == expect else 'FAIL'} {label:28s} exit {rc}, uploads {state['uploads']}, recorded ref {rec!r}, lock left {got[3]}" + ('' if got == expect else f'   expected {expect}\n' + buf.getvalue()[-600:]))
    return got == expect, buf.getvalue()


ok = []
ok.append(run('a_says_and_listed', (0, 1, '59999999', False))[0])
ok.append(run('b_silent_but_listed', (0, 1, '59999999', False), says=False)[0])
ok.append(run('c_silent_not_listed', (2, 1, None, False), says=False, lands=False)[0])
ok.append(run('d_says_list_lags_2', (0, 1, '59999999', False), lag=2)[0])
good, out = run('e_says_never_listed', (0, 1, '', False), lag=99); ok.append(good)
state['appear_after'] = 0; state['uploaded'] = True
with contextlib.redirect_stdout(io.StringIO()) as b:
    submit.scores()
filled = '59999999' in open(submit.REC, encoding='utf-8').read().strip().split('\n')[-1]
print(f"{'ok  ' if filled else 'FAIL'} e2_scores_fills_blank_ref"); ok.append(filled)
ok.append(run('f_lock_held', (1, 0, None, True), held=True)[0])
ok.append(run('g_duplicate_on_list', (1, 0, None, False), pre=True)[0])
ok.append(run('h_no_owner', (1, 0, None, False), args=('msg=test',))[0])
ok.append(run('i_wrong_owner', (1, 0, None, False), args=('owner=12345678', 'msg=test'))[0])
ok.append(run('j_no_msg', (1, 0, None, False), args=('owner=94675994',))[0])
ok.append(run('k_dry', (0, 0, None, False), args=('owner=94675994', 'dry=1'))[0])
real = open(os.path.join(ROOT, 'research', 'submitted.csv'), encoding='utf-8').read().count('\n')
print('real record lines:', real, '| all ok' if all(ok) else '| FAILURES')
shutil.rmtree(TMP, ignore_errors=True); sys.exit(0 if all(ok) else 1)
