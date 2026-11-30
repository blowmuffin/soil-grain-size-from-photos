"""Read-only: which submissions are selected as finals on Kaggle, through the client's own API (no browser).
Insight VS-1 of the 11-28 sweep: the installed client has a 'selected' group that its command line does not expose.
Compares the answer with SELECTED in research/scorecard.py and with the record research/submitted.csv.
python -P research/selected.py          (prints the selected refs; exit 0 if they are exactly the pair named in SELECTED)
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'research')); sys.path.insert(0, os.path.join(ROOT, 'src'))
import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.competitions.types.competition_enums import SubmissionGroup

api = KaggleApi(); api.authenticate()
sel = api.competition_submissions('soil-grain-size-from-photos', group=SubmissionGroup.SUBMISSION_GROUP_SELECTED, page_size=200) or []
allr = api.competition_submissions('soil-grain-size-from-photos', group=SubmissionGroup.SUBMISSION_GROUP_ALL, page_size=200) or []
print(f'{len(sel)} selected of {len(allr)} submissions (client group "selected")')
for s in sel:
    print(' ', s.ref, str(s.date)[:19], 'UTC', s.public_score, s.file_name)
rec = pd.read_csv(os.path.join(ROOT, 'research', 'submitted.csv'), dtype=str).fillna('')
from scorecard import SELECTED
want = {r.ref for r in rec.itertuples() if r.file in SELECTED and r.ref}
got = {str(s.ref) for s in sel}
print('SELECTED in research/scorecard.py maps to refs', sorted(want), '| Kaggle says', sorted(got), '|', 'MATCH' if got == want else 'DIFFERENT')
if len(sel) == len(allr) and len(allr) > 2:
    print('warning: the "selected" group returned every submission, so this client call does not filter; do not trust it')
sys.exit(0 if got == want else 1)
