# Debate 4 (pre-freeze review) — verdict (moderator, 2026-11-29 11:00 IST from the clock)

Question (the user's, 11-29 00:12: "Full debate" as the pre-freeze review): is anything still worth adopting before the freeze, and which two files are the finals?
Format: version 2 (`LOOP.md` step 3.2). Seats: Fable = Hunter (data only in round 1), Opus = Opponent (scores only), Sonnet = Auditor (the record). Round 1 10:37–10:53, the seats' requested commands run by the moderator, round 2 10:55–10:59. The moderator did not vote; the decisions below follow from the table. It was due at 05:37 and ran five hours late because the computer slept from about 00:45 to 10:24.
Files in this folder: `brief.md`, `round2.md`, `<seat>_r1.md`, `<seat>_r2.md`, the seats' scripts, `moderator_requests.py`, `moderator_request_h1.py`.

## Verdict in one line
**The finals are the pair selected on Kaggle now: ref 59055675 (17.44042, CNN family) and ref 59085269 (17.94793, DINO family). Nothing else is adopted, tested or submitted. The long-axis 20 mm rule is blocked by the project's own five-point test and would not be worth adopting on its merits either.**

## Vote table
| Action | Fable | Opus | Sonnet | Weight for / left | Expected private points (gain +) | Worst case | Decision |
|---|---|---|---|---|---|---|---|
| C1 the finals are the selected pair, no further change of the selection | do (3) | do (2) | do (1) | 6 / 6 | — | — | **Do** |
| C2 option (b): the twin with `s20=long` in slot 2, on its merits | do not (3) | do not (2) | do not (0 after deduction) | 0 / 5 | +0.03 (−0.15 to +0.2) / +0.1 (+0.05 to +0.23) / wrong method | −1.14 | **Rejected**, and blocked by the rule objection |
| C3 ask the user to change point 2 of the five-point test for (b) | do not (3) | do not (2) | do not (1) | 0 / 6 | — | — | **Rejected** |
| C4 no further submission, public test or GPU run; 4 + 5 submissions stay as a reserve | do (3) | do (2) | do (1) | 6 / 6 | — | — | **Do** |
| C5 documents only before the freeze (handoff block, checklist, write-up sections 7 and 8, calendar) | do (3) | do (2) | do (1) | 6 / 6 | — | — | **Do**, with the seats' additions: `CLAUDE.md` too; both `…_s20long_…` files on the never-select list; the 20 mm limitation in `WRITEUP.md` |
| C6 `s20=long` stays in the code as an unused, documented option | do (3) | do (2) | do (1) | 6 / 6 | — | — | **Do**; the freeze pass re-runs the rebuild audit |
| C7 freeze pass 11-30 07:30, selection checks today 19:33 and 11-30 10:00–15:30, steps after the deadline | do (3) | do (2) | do (1) | 6 / 6 | — | — | **Do** |
| C8 the user gets the three times and the by-hand commands; no step depends on a timer alone | do (3) | do (2) | do (1) | 6 / 6 | — | — | **Do** |

**Weight deduction.** Sonnet −1 on C2: its value figure for (b) ("+0.06 = leave-one-out gain 0.44 / 7") uses the wrong quantity (shown by both other seats: the private effect comes only through the private non-sand row's 8.00 EMD and the best-of-two arithmetic). No outcome depends on it. No budget overruns: round 1 used 15 / 12 / 9 tool calls of 20, round 2 8 / 5 / 5 of 10, every file written in time.
**Rule objection (Sonnet, on option (b); Opus reads the text the same way; Fable withdrew its "unconditional adoption is open" in round 2).** `RULES.md:26-29`: the five-point test applies "before a public one-change test, and before any number enters a file", and its point 2 allows "at most two code-built candidates per axis … no third value after seeing the first two". The 20 mm axis of the non-sand rows has had three rules in scored files (pipeline rule, `s20=mean`, `s20=sam`). The objection stands. The seats also voted 0 of 6 against asking the user to change the rule: it would be changed after the candidate and the direction of the public re-fit were known, which is the case the rule exists for.

## Facts (each confirmed by a second seat or by a command the moderator ran)
| Fact | Confirmed by | Grade |
|---|---|---|
| The twin scored 17.94793 (ref 59085269), the value written in ledger row 12 on 11-28; Kaggle shows 59055675 + 59085269 selected since about 10:38 | moderator (`research/submit.py scores`, `research/selected.py` at 10:39), Sonnet | S, checked |
| Option (b) differs from the twin in the 20 mm cell of the three non-sand rows only; on the private set only one row moves, 71.2 → 55.1, 8.00 EMD = 1.14 private points; the two family files are 28.97 EMD = 4.14 points apart on the six private sands | all three, moderator | checked |
| Leave-one-out on the 11 routed train soils: 20 mm error 4.98 (long-axis line) against 5.87 (minor-axis line) and 5.81 (a constant); row gain +0.44 EMD, 90 % interval −0.32 to +1.29. The minor-axis line's slope rests on one soil (H374). Not significant | moderator, Fable, Opus | T |
| The long-axis line wins the hold-outs against the minor-axis line, but without H374 a constant (5.27) beats both lines, two unfitted readings (4.08, 4.30) beat the fitted long line, and one hold-out (by label) favours the minor line (6.67 against 7.19) | Sonnet, Fable (own correction) | T |
| The stone-line definition is not identified by train data: the minor-axis line at ≥ 25 mm has the best train error (4.43) and reads the private non-sand at 72.2; the four best definitions read it from 47.6 to 72.2; the 90 % intervals of 71.2 (± 20) and 55.1 (± 24.5) each contain the other value | Opus, Fable | T |
| With 6.3 mm = 40.7, a 20 mm of 55.1 means 76 % of the material coarser than 6.3 mm is also coarser than 20 mm; the train labels' range is 0 to 50 % (71.2 gives 49 %) | moderator (`moderator_requests.py`), Opus | T |
| Scenario table (15 scenarios): pair b is better than the selected pair in 3, worse in 2, equal in 10; mean gain 0.08 private points. Seats: +0.03 to +0.1 expected, 0.75 to 0.77 that it does not lose, 0.28 to 0.35 that it gains | moderator (`moderator_request_h1.py`), Fable, Opus | scenario model + J |
| 55.1 is 16 points below the lowest 20 mm value the private non-sand row has had in any of the 94 earlier files (71.2 to 93.7; the Opponent's "71.2 to 78.3" was the wrong range, its minimum right) | Sonnet | checked |
| The DINO ridge strength chosen by grouped cross-validation does not help: family error 0.1160 → 0.1200 (ledger row 14); the production fit is single precision | moderator (`research/scripts_2026-11-29/dino_ridge_gate.py`) | T |

**Contested or not checkable:** how coarse the private non-sand really is at 20 mm (its stone share is 1.5 to 2 times the train maximum, so every line extrapolates); small line-number slips in two seats' citations (none changes a vote).

## Agreed next steps (what carried two thirds of the weight)
1. **Finals:** ref 59055675 + ref 59085269, selected by the user. Nobody changes the selection again. `SELECTED` = `FINALS` in `research/scorecard.py`.
2. **No further submission, test or GPU run.** Four submissions until 05:30 on 11-30 and five after it stay unused unless a rebuild or a check fails.
3. **Documents only, before the freeze (11-30 08:00):** a new state block on top of `HANDOFF.md`; `CLAUDE.md`; the checklist in `RULES.md` re-ticked for the selected pair; `WRITEUP.md` section 7 (the table of finals), section 8 (the DINO ridge reproduces by re-running the kernel, single precision; package versions) and the limitations (the 20 mm rule has no train skill over a constant and is an extrapolation for the private non-sand); the calendar in `LOOP.md`; both `…_s20long_…` files on the never-select list.
4. **`s20=long` stays in `src/w4.py` / `src/stones.py`** as an unused, documented option. The freeze pass re-runs `python -P research/audit.py rebuild=1` with the two cache files copied aside first.
5. **Checks:** selection today at 19:33 and on 11-30 between 10:00 and 15:30 with `python -P research/selected.py` (expect refs 59055675 and 59085269), plus one look at the Submissions page by the user; freeze pass 11-30 07:30.
6. **The user gets the times and the by-hand commands**, because every timer is lost when the computer sleeps.
7. **After the deadline:** private scores into `EXPERIMENTS.md`, `PREDICTIONS.md` (rows 12 to 15) and `WRITEUP.md`; if the result places: a repository without other people's material, the clean-checkout run, the account's email watched for a week; then the token rotation.

## The case against the decision, and what would reverse it
- Both finals carry the same row for the one private non-sand, and its 20 mm value comes from the rule with the least train support. The pair uses none of its spread there. It does not carry because no alternative is better identified, the gain of a hedge is about 0.1 points against a worst case of −1.14, and the project's rule on candidates per axis blocks it.
- **Reversed by:** nothing obtainable before the deadline. After it, the private scores of the scored files will show how far the non-sand row was off; that goes into the log, not into a file.

## Seat predictions for the ledger
Option (b) against the selected pair, had it been adopted: expected gain +0.03 (Fable) / +0.1 (Opus) private points; chance that it would not have lost 0.75 to 0.77. Not measurable after the deadline unless a file with `s20=long` is scored, which is not planned.

## Process notes
- Fourth debate in a row that ended unanimous. This time the outcome was fixed by a rule objection in round 1; round 2 was run in a short form (10 tool calls) and still corrected four facts.
- The Hunter withdrew its own reading of the rule after the text was quoted; the Opponent, asked to argue against the status quo, could not make that case carry.
- Cost: about 0.9 M agent tokens, 22 minutes.
