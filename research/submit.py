"""Submission gate: the only way a file goes to Kaggle (LOOP.md "Standing authorization" and step 1, made mechanical).

python -P research/submit.py <file name in subs/> owner=<session id> msg="<what it is>" [dry=1] [last=1] [user=1]
python -P research/submit.py scores          fill the scores of recorded submissions from the list (no upload)

It uploads only if every check passes:
  owner     owner=<id> equals the loop owner in research/loop_owner.json (one session owns the loop and its timers)
  auth      that file records that this owner confirmed the standing authorization with the user
  file      the file exists in subs/ and is a valid submission
  audit     python -P research/audit.py exits 0
  ledger    PREDICTIONS.md has a row that names the file, with a prediction and no result yet
  duplicate the file is not on the submissions list already (Kaggle shows names without the comma)
  slots     fewer than 5 entries on the list for the current UTC day; the day's last slot needs last=1 (the user's yes);
            from the fourth of the day on it needs user=1 (the loop on its own uses at most 3 per UTC day)
  msg       a description is given (not needed for a dry run)
dry=1 runs every check and uploads nothing. A real run holds research/.submit.lock from the checks to the record, so two
runs on this computer cannot upload the same file (the lock expires 10 minutes after it was written).
After the upload the submissions list is the proof: the file's name was not on it before, so it counts as uploaded if
the client says so or the name is on the list. Its SHA-256 and its Kaggle ref are appended to research/submitted.csv,
which research/audit.py (check 'hashes') compares with the files in subs/.
Exit status: 0 uploaded and recorded (or a dry run that passed), 1 not uploaded (a check failed), 2 the upload was
started and is neither confirmed nor on the list: read the list, do not run the command again.
"""
import csv, datetime, hashlib, io, json, os, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
COMP = 'soil-grain-size-from-photos'
REC = os.path.join(ROOT, 'research', 'submitted.csv')
LOCK = os.path.join(ROOT, 'research', '.submit.lock')


def kaggle(*a):
    return subprocess.run([sys.executable, '-m', 'kaggle', 'competitions', *a], cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace')


def listing():
    """All submissions, newest first (the client's page holds 20 by default; the list had 19 entries on 11-28)."""
    out = kaggle('submissions', '-c', COMP, '-v', '--page-size', '200').stdout
    i = out.find('ref,fileName')
    assert i >= 0, 'cannot read the submissions list: ' + out[:200]
    return list(csv.DictReader(io.StringIO(out[i:])))


def kaggle_name(name):
    return (name + '.csv').replace(',', '')


def scores():
    import pandas as pd
    L = listing(); by = {r['ref']: r for r in L}; d = pd.read_csv(REC, dtype=str).fillna('')
    for i, r in d.iterrows():
        if not r['ref']:   # an upload whose ref could not be read at the time: the newest entry with that file name
            d.at[i, 'ref'] = next((x['ref'] for x in L if x['fileName'] == kaggle_name(r['file'])), '')
        x = by.get(d.at[i, 'ref'])
        if x and x['publicScore']:
            d.at[i, 'score'] = x['publicScore']
    d.to_csv(REC, index=False); print(d[['ref', 'file', 'utc', 'score']].to_string(index=False))


def take_lock():
    try:
        if os.path.exists(LOCK) and time.time() - os.path.getmtime(LOCK) > 600:
            os.remove(LOCK)
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd)
        return True
    except FileExistsError:
        return False


def gate(name, opt, dry):
    path = os.path.join(ROOT, 'subs', name + '.csv'); res = []
    lock = json.load(open(os.path.join(ROOT, 'research', 'loop_owner.json'), encoding='utf-8'))
    res.append(('owner', bool(opt.get('owner')) and opt.get('owner') == lock.get('owner'), f"loop owner is {lock.get('owner')} since {lock.get('since')}; you passed {opt.get('owner')}"))
    res.append(('auth', bool(lock.get('authorization_confirmed')), str(lock.get('authorization_confirmed'))))
    try:
        import pandas as pd
        from common import check_submission
        check_submission(pd.read_csv(path)); res.append(('file', True, name))
    except Exception as e:
        res.append(('file', False, repr(e)))
    a = subprocess.run([sys.executable, '-P', 'research/audit.py'], cwd=ROOT, capture_output=True, text=True)
    res.append(('audit', a.returncode == 0, 'exit %d' % a.returncode))
    rows = [l.split('|') for l in open(os.path.join(ROOT, 'PREDICTIONS.md'), encoding='utf-8') if l.startswith('|') and name in l]
    open_rows = [c[1].strip() for c in rows if len(c) > 7 and c[5].strip() and not c[6].strip()]
    res.append(('ledger', bool(open_rows), f'open row {open_rows}' if open_rows else ('no row names this file' if not rows else 'its row already has a result')))
    L = listing(); kname = kaggle_name(name); today = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d')
    dup = [r['ref'] for r in L if r['fileName'] == kname]
    res.append(('duplicate', not dup, f'already submitted as {dup}' if dup else ''))
    n = sum(r['date'].startswith(today) for r in L)
    ok = n < 5 and (n < 4 or opt.get('last') == '1') and (n < 3 or opt.get('user') == '1')
    res.append(('slots', ok, f'{n} of 5 used on UTC day {today}' + ('' if ok else '; needs ' + ('a new day' if n >= 5 else 'user=1' + (' last=1' if n >= 4 else '')))))
    if not dry:
        res.append(('msg', bool(opt.get('msg')), 'msg="..." is required' if not opt.get('msg') else ''))
    for k, good, why in res:
        print(f"{'PASS' if good else 'FAIL'}  {k:9s} {why}")
    if not all(r[1] for r in res):
        print('NOT SUBMITTED'); return 1
    if dry:
        print('dry run: every check passed, nothing uploaded'); return 0
    r = kaggle('submit', '-c', COMP, '-f', path, '-m', opt['msg']); out = (r.stdout or '') + (r.stderr or ''); print(out.strip()[-300:])
    said = 'Successfully submitted' in out; ref = ''
    for k in range(4):   # the list is the proof: the name was not on it before (check 'duplicate')
        try:
            ref = next((x['ref'] for x in listing() if x['fileName'] == kname), '')
        except Exception as e:
            print('could not read the submissions list:', repr(e)[:150])
        if ref or (not said and k >= 1):
            break
        time.sleep(5)
    if not ref and not said:
        print('UPLOAD NOT CONFIRMED and the file is not on the submissions list.\nDo NOT run this command again. Read the list first:\n  python -m kaggle competitions submissions -c ' + COMP)
        return 2
    new = not os.path.exists(REC)
    with open(REC, 'a', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        if new:
            w.writerow(['ref', 'file', 'sha256', 'utc', 'score', 'note'])
        w.writerow([ref, name, hashlib.sha256(open(path, 'rb').read()).hexdigest(), datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S'), '', f"by {opt.get('owner')} through submit.py"])
    print(f"submitted as ref {ref or '(not on the list yet)'}; recorded in research/submitted.csv. Do not run this command again.\nRead the score with: python -P research/submit.py scores")
    return 0


def main(argv):
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='replace')   # the client's output may hold characters this console cannot print
    if not argv:
        print(__doc__); return 1
    if argv[:1] == ['scores']:
        scores(); return 0
    name = os.path.basename(argv[0]); name = name[:-4] if name.endswith('.csv') else name
    opt = dict(a.split('=', 1) for a in argv[1:] if '=' in a); dry = opt.get('dry') == '1'
    if not dry and not take_lock():
        print(f'NOT SUBMITTED: another run of this script holds {LOCK} (written {time.strftime("%H:%M:%S", time.localtime(os.path.getmtime(LOCK)))}; it expires after 10 minutes)')
        return 1
    try:
        return gate(name, opt, dry)
    finally:
        if not dry and os.path.exists(LOCK):
            os.remove(LOCK)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
