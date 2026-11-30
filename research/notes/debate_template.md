# Debate template (version 2, `LOOP.md` step 3.2) — copy into `research/notes/debate_<date>[_<topic>]/`

## brief.md — facts sheet and question, nothing else
```
# Debate brief — <date>, question "<one sentence>"
Size: full debate | light check.   Proposed by: <nobody | the moderator | a seat of debate N>.

## Facts sheet (the same for every seat)
- Competition: cumulative % finer at 11 sieve sizes per soil from phone photos. Metric per soil = sum over the first 10 columns of |truth - prediction| x (log10 of the next size - log10 of this size); each column weighs about 0.5; mean over soils.
- Private = 7 soils: six sands + one non-sand. Public = one sand + two non-sands. Score = the better of two selected files on private. 1 EMD on one private soil = 0.14 private points.
- Selected on Kaggle now: <files, refs, scores>.   Candidate under debate: <file, score or prediction>.
- Time: now <...>; last start <...>; freeze <...>; deadline <...>. Submissions left: <...>.
- Measured since the last debate (file references only, no reading of them): <...>

## Questions
Q1 ...   Q2 ...

## Roles and information sheets (round 1: read only your sheet)
| Seat | Role | Model | Reads in round 1 |
|---|---|---|---|
| Hunter | area: <named area> | <model> | data/Training_labels_updated.csv, files in subs/, tables in cache/, code in src/ |
| Opponent | case against: <expected outcome> | <model> | PREDICTIONS.md, SCORED in research/scorecard.py, cache/scorecard.csv, scored files in subs/, research/scripts_* score scripts |
| Auditor | facts, rules, process | <model> | HANDOFF.md top block, LESSONS.md, EXPERIMENTS.md, RULES.md, WRITEUP.md, LOOP.md |

## Hard rules (breaking one ends your part)
read-only except your own files in this folder (prefix them with your seat); run nothing under src/ or kernels/; no Kaggle CLI, no submissions, pushes or downloads; pandas / numpy on CSV files only, nothing over 60 seconds, no torch, no image work, no photos; never open research/papers/grai3_ssrn.txt; no web search for the test sites by name, no Kaggle forums; no value for a test soil by hand or by name; no number derived from a public score in a file.
Tool calls: at most 20 in round 1 with your file written by call 15; at most 12 in round 2 with your file written by call 9. An overrun costs your seat one vote weight.

## Output of round 1 (<seat>_r1.md, at most 100 lines; summary to the moderator at most 300 words)
1. Your role's work, with numbers.  2. Vote per question: do / test only / do not.
3. Per proposed change: expected private points (signed), worst case, chance it is right.
4. At most two proposed actions or tests (code-built row, evidence, gate, stake, rule check), or "none".
5. Your five most load-bearing facts with source and grade (S, T, R, N, J).
6. Requests: at most two commands you could not run, and what each would decide.
7. What would change your mind.
```

## round2.md — moderator's sheet
```
Results of the requested commands and of the moderator's re-runs: <...>   Requests not run, with the reason: <...>
Actions to vote on: B1 ... B2 ...
Each seat writes <seat>_r2.md (at most 70 lines): fact check of at least four claims of each other seat; strongest objection to each other top proposal and to the decision the debate is heading for; rule check; votes and the three numbers, revised. All information is open now.
```

## verdict.md — follows from the tables
```
| Action | Fable (w) | Opus (w) | Sonnet (w) | weight for / left | expected points (each, weighted mean) | worst case | Decision |
Facts table (claim, confirmed by, grade).   Contested or not checkable.
Weight deductions: <seat, reason>.   Blocks by the moderator (rule, unconfirmed fact, missing gate): <...>
The case against the decision, and the result that would reverse it.
Seat predictions for the ledger.   Process notes.
```
