# Debate 3 ("council") — verdict (moderator, 2026-11-28 21:10 IST from the clock)

Question (the user's): re-evaluate the work and the finals, and agree the next steps until the deadline.
Format: version 2 (`LOOP.md` step 3.2). Seats: Fable = Hunter (data only in round 1), Opus = Opponent (scores only), Sonnet = Auditor (the record). Round 1 20:46–21:00, the seats' requested commands run by the moderator, round 2 21:03–21:09. The moderator did not vote; the decisions below follow from the table.
Files in this folder: `brief.md`, `round2.md`, `<seat>_r1.md`, `<seat>_r2.md`, the seats' scripts, `moderator_requests.py`, `moderator_request_f1.py`.

## Verdict in one line
**Select the candidate pair (17.44042 file + its DINO-family twin) if the twin scores 17.94793 ± 0.001; nothing else is tested or built; the cover-line hedge for the non-sand row is rejected (its proposer withdrew it); freeze as planned; from now on verification passes only.**

## Vote table
| Action | Fable | Opus | Sonnet | Weight for / left | Expected private points (gain +) | Worst case | Decision |
|---|---|---|---|---|---|---|---|
| C1 select the candidate pair, if the twin matches | do (3) | do (2) | do (1) | 6 / 6 | +0.4 / +0.4 / +0.4 (chance right 0.78 / 0.75 / 0.75) | −0.77 | **Do** |
| C2 slot 2 with cover-line non-sand rows (Hunter's P1) | do not (3), withdrawn | do not (1 after deduction) | do not (1) | 0 / 5 | 0.0 / about 0 / −0.1 to −0.3 (chance of gain 0.26 / 0.3 / 0.3) | −2.0 | **Rejected** |
| C3 public one-change test of the cover line | do not, rule objection (3) | test only (1 after deduction) | do not (1) | 1 / 5 | — | one submission | **Rejected**; and blocked by the rule objection (below) |
| C4 no other test, no GPU experiment; spare submissions unused | do (3) | do (2) | do (1) | 6 / 6 | — | — | **Do** |
| C5 re-selection only after the twin's score matches, one file at a time, verified twice | do (3) | do (2) | do (1) | 6 / 6 | — | — | **Do**, in Fable's order: the CNN-family file first (17.75 → 17.44), then the DINO-family file, so that every two-file state holds one file per family |
| C6 freeze stays at 11-29 12:00 IST | do (3) | do (2) | do (1) | 6 / 6 | — | — | **Do** |
| C7 documents before the freeze (environment, pinned model sources, kernel versions); clean-checkout run after the deadline and only if placing | do (3) | do (2) | do (1) | 6 / 6 | — | — | **Do** |
| C8 hourly search-rotation passes until 11-29 08:00 | do not: verification only from now (3) | do, lightly (2) | do (1) | 3 / 6 | — | — | **Not carried** (needs 4): the loop does verification passes only from now |
| C9 the Kaggle token is rotated only after the deadline | do (3) | do (2) | do (1) | 6 / 6 | — | — | **Do** (the user's step) |

**Weight deductions.** Opus −1 on C2 and C3: its fact 5 ("every build option that changes the private non-sand row is worse on both public non-sands by at least 8.7 summed EMD") quoted row distances, not losses (shown by Fable in round 2). No outcome depends on it. No budget overruns: round 1 used 18 / 12 / 10 tool calls of 20, round 2 9 / 6 / 6 of 12, every file written in time.
**Rule objection (Fable, on C3; Sonnet the same on C2 and C3): five-point test, points 2 and 3.** Settled by the moderator from the submissions list: cover-line weights 1 (files scored 49.37, 49.14, 45.87), 0.5 (52.14) and 0 (51.31, 17.75) have all been in scored files, on the older base. The axis already has more than two scored candidates, so no further candidate on it goes to the public board. The objection stands; C3 is blocked independently of the vote.

## Facts (each confirmed by a second seat or by a command the moderator ran)
| Fact | Confirmed by | Grade |
|---|---|---|
| The two slots of the candidate pair differ only in the 0.2 and 0.63 mm columns of the sand-routed rows: 32.41 EMD over all seven, 28.96 over the six private ones (4.14 private points), 16.43 of it on two sands | Fable, Opus, Sonnet | checked |
| The twin scores 17.94793 by additivity (18.26091 − 0.31298) | all three | exact |
| DINO reads finer than the CNN family on 5 of the 6 private sands | Opus, Sonnet | checked |
| SandSnap out of fold: truth coarser than both family readings by more than 0.1 ln on 19 % of samples (8 % of sites), finer on 16 % (14 %). Conditioned on the reading being above 0.45 mm the families are unbiased on the sample mean (−0.001 / +0.004) and read slightly coarse site-weighted (−0.056 / −0.127) | moderator (`moderator_requests.py`); Opus withdrew its coarse-side worry | T |
| Train soils routed as sand, leave-one-out: the pipeline's 2 mm value is 0.9 low on average (mean absolute 2.4) once the two soils with gravel under a fine matrix are set aside; the public sand's row has 96.0 against a score-derived 96.71 | moderator | T + S-derived |
| Non-sand recipes, leave-one-out on 11 train soils, finals' base: no cover line 24.55; cover line 0.5: 19.94; cover line 1: 17.73 (8 wins of 11). The gain comes from five soils the fine ridge reads at 45–69 % finer than 2 mm; on the six soils read at 38 % or less the cover line gains nothing (16.28 against 16.05), and the private non-sand row is read at 30.6 % with a stone cover (0.318) beyond the train maximum (0.287) | moderator (`moderator_request_f1.py`), Fable, Opus | T |
| The cover line moves the three non-sand test rows by 65.4 / 31.6 / 14.1 EMD at weight 1; the public re-fit predicts +26.8 public points for it (26.5 to 27.4 over six solutions) and +11.9 at weight 0.5 | moderator, Sonnet, Opus | checked + R |
| Under the scenarios with sorting 0.56 the candidate pair's worst case in `cache/regret.csv` is 0.94 and its mean 0.47, all of it on the private non-sand row; the table cannot show the family spread because its scenarios are the candidate files themselves. **Erratum 11-29 (insight sweep SA-6, confirmed):** `regret.py` builds no `ff=clean` file, so 0.94 / 0.47 describe the selected pair; with the fines axis added both pairs' worst case is 1.71; the decision is unchanged | Sonnet, Fable | scenario model |
| `submitted.csv` lacks the duplicate ref 59024655 (the same bytes as 59024635) | Sonnet, Opus | checked |

**Contested or not checkable:** how the four Kleinkummerfeld sands were measured below 0.063 mm; Kaggle's behaviour if fewer than two submissions are selected at the deadline; whether the page allows a third selection before one is removed.

## Agreed next steps (what carried two thirds of the weight)
1. **Twin:** the user submits `final_w4_s0.56_dino_c0.2,0.63_top_ffclean_g2w0_s20sam_c63_grfine.csv` by hand after 05:30 IST on 11-29 through `research/submit.py`; `python -P research/submit.py scores` reads the result. One session, one upload.
2. **Gate:** 17.94793 ± 0.001 → continue. Any other score → stop; `FINALS` goes back to `SELECTED`; the pair selected now stays.
3. **Re-selection (the user, on 11-29):** first the CNN-family file (deselect ref 59024635, select 59055675), then the DINO-family file (deselect 59027954, select the twin's ref), by ref and score. The moderator verifies "2/2" read-only the same day and again on 11-30 between 10:00 and 15:30. Only after the user confirms: `SELECTED` = `FINALS`, the checklist in `RULES.md`, `WRITEUP.md` section 7.
4. **No other test, no GPU experiment;** the spare submissions stay unused unless a result reopens something.
5. **Before the freeze, documents only:** environment and package versions, the DINOv2 and Segment-Anything sources pinned in `WRITEUP.md`, the kernel versions behind each cache input.
6. **Freeze 11-29 12:00 IST.** Verification passes only; the loop's search rotation is suspended from now (C8 not carried).
7. **After the deadline:** private scores into `EXPERIMENTS.md`, `PREDICTIONS.md`, `WRITEUP.md`; if the result places: a repository without photos or labels, the clean-checkout run, the account's email watched for a week; then the token rotation.

## The case against the decision, and what would reverse it
- The whole gain of C1 (about +0.4 private points) rests on one clean train sand and one scored sand showing zeros below 0.063 mm; the direction was known from public scores before the test; the same bet sits in both slots, so the pair does not hedge it (worst case −0.77). **Reversed by:** a twin score other than 17.94793; or, after the deadline, the private scores of the 17.44 and 17.75 files (both will be visible) showing the older file ahead.
- The private non-sand row stays one shared, unhedged row with about 3 points of expected error; train evidence favours a cover line there and the public evidence refutes it on both public non-sands. Nothing on disk can decide between them for that soil.
- The swap is two manual steps on a page where one file appears twice. **Guard:** the order in step 3 and the two checks.

## Seat predictions for the ledger
Private score of the 17.44042 file minus the private score of the 17.75340 file (both visible after the deadline): expected −0.4 by all three seats (a gain), range −0.77 to +0.77; chance of a gain 0.78 (Fable), 0.75 (Opus), 0.75 (Sonnet).

## Process notes
- The reading lists were not airtight: the harness injects `CLAUDE.md` into every agent, so the Hunter saw the project's conclusions anyway. It still raised an idea the record had closed, and the step between the rounds settled it with a command in ten minutes.
- The Hunter withdrew its own proposal after the requested numbers arrived; nobody had to outvote it.
- Two factual slips were caught in cross-examination (the Opponent's "worse by 8.7–89", a line number); none changed a vote.
- Cost: about 0.87 M agent tokens, 25 minutes.
