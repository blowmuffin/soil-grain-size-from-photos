# Debate 5 — verdict (2026-11-29, 22:03 to 22:28 IST; moderator: the loop owner, who does not vote)
Question (the user, about 22:00): "run the audit and debate. what is the better decision, should I swap, is this better, is this generalised and aligned with the competition rules?"
Audit before the debate: `python -P research/audit.py rebuild=1` exit 0 at 22:02 (all eleven checks; the candidate, the first final and the selected second final rebuild byte for byte).

## Vote table
| Action | Fable, Hunter (w) | Opus, Opponent (w) | Sonnet, Auditor (w) | weight for / left | expected private points (each; weighted mean) | worst case | chance it does not lose | Decision |
|---|---|---|---|---|---|---|---|---|
| **B1** the swap: select ref 59112580 as second final in place of ref 59110535 | do, weak (3) | do not, by a small margin; "would not object" (2) | do, weak; changed from "do not" in round 1 (1) | **4 / 6** | +0.09 / +0.03 / +0.08; **+0.07** | -1.24 (all three) | 0.81 / 0.75 / 0.62 | **Carried at exactly the two thirds an action needs.** The user's step |
| **B2** scale the second final back to ref 59106767 or ref 59085269 | do not (3) | do not (2) | do not (1) | 0 / 6 | 59085269 has the worst mean regret (0.604 against 0.471 to 0.529) | | | **Rejected** |
| **B3** correct the record (list below) | do (3) | do (2) | do (1) | 6 / 6 | | | | **Carried**; done by the moderator at 22:28 |

Round 1 stood at 3 of 6 for B1 (Fable for; Opus and Sonnet against). What moved the Auditor: the train result H1 and the Hunter's halves (below). What moved the Opponent's numbers from 0.00 to +0.03, though not its vote: the same data; it dropped its equal weight on a truth below the base value.

**Weight deductions: none.** `LOOP.md` deducts for one of a seat's five listed facts shown wrong, or a budget overrun. All fifteen listed facts were confirmed by a second seat or by a moderator's run. Tool calls: round 1 16 / 12 / 12 of 20, round 2 10 / 7 / 3 of 12; every file was written in time.
**The outcome sits on the threshold, and one reading would reverse it.** The Auditor's round-1 numbers for the swap were wrong in two places (worst case -0.7 instead of -1.24; a chance of 0.5 that ignored the ties), shown by both other seats and corrected by the Auditor itself in round 2. They are not among its five listed facts, and its round-2 vote does not rest on them (the corrected, larger worst case argues against the swap, and it still moved to "do"). If they were treated like the wrong value figure that cost the same seat a weight in debate 4 (there the figure was built on its listed fact 5), B1 would stand at 3 of 5 and would not carry. The moderator applies the text of the rule and reports the other reading here.

## Facts (a claim is listed only if a second seat confirmed it or the moderator ran it)
| Claim | Confirmed by | Grade |
|---|---|---|
| The swap changes 21 cells: the 0.2, 0.63 and 2 mm values of the seven sand rows. Six private sand rows move 8.675 EMD = 1.24 private points; that is the most the swap can gain or lose | Opus (file arithmetic), Fable, `nat2_check.py` | S for the cells |
| The base 2 mm value is exactly half texture ridge, half (100 - stone cover at 4.5 px/mm), on all seven sands | Fable, Opus (residual 0.00) | T |
| On the 11 sandy train soils the base value errs -0.87 on average (MAE 2.42); the ridge half errs -2.29, the cover half +0.52; no reader has per-soil skill (a constant, the leave-one-out label median, has MAE 2.09) | Fable, moderator H1, Sonnet | T |
| A leave-one-soil-out choice of the ridge weight among 0.5 / 0.25 / 0 never picks 0.5 (0 in nine folds, 0.25 in two); MAE 2.29 against 2.42. Weight 0.25 against 0.5: -0.26, 90 % -0.63 to +0.10, not significant | moderator H1 | T, weak |
| On the six private sands the ridge half reads 91.82 and the cover half 99.34; the ridge reads the test sands 3.3 below its level on the sandy train soils. The three Airbus sands have a cover of 100.00 each, so their base values differ through the ridge alone | Fable, Opus | T |
| Across the seven sands the native value falls with grain size (r with ln d50 -0.88 CNN / -0.72 DINO), the physical direction; the base value rises with it (+0.70 / +0.76). Without the extrapolation the native correlation is weaker (-0.57 / -0.39 by Opus, -0.70 / -0.52 by Fable) | Fable, Opus | T, n = 7 |
| The native value rests on three photos per sand at two resolutions; the two agree within 0.25 for six sands and differ by 0.83 for Kleinkummerfeld 2-3, where the 2.55-fold extrapolation gives 95.30, outside the range of that sand's own photos (97.14 to 98.18). That row is probably a loss for the swap (1.1 EMD) | moderator A, Fable, Opus, Sonnet | T |
| The swap breaks even where the true 2 mm value lies a quarter of the way from the base value to the native measurement (t = 0.25; 0.33 for a sand shape between the two families). The public sand sits at t = 0.27 (score-implied, diagnostic): it decides nothing. Its row is 0.68 EMD worse with the candidate, because the DINO row is already high at 0.63 mm | Opus, Fable, Sonnet | S / R |
| The native measurement cannot be tested on any labelled soil on disk (train photos 4.6 px/mm; SandSnap table without a 2 mm column) | moderator O1 | — |
| The swap acts only where the second final is the better file of the pair: about half of the cases (Fable 51 %, Opus 62 % of its grid); elsewhere it changes nothing | Fable, Opus | J for the share |
| The two 20 mm readings of the private non-sand are distinct per photo (long axis 33.3 to 42.5 %, minor axis 14.5 to 21.8 % stone share): 55.1 and 71.2 are different measurements, not noise | moderator H2 | T |
| Neither selecting 59112580 nor keeping 59110535 breaks or strains a rule of the competition (N1 to N7, M1 to M8), checked line by line by the Auditor and confirmed from the code side by the Hunter and from the score side by the Opponent | all three | record |
| The 0.5 weight of the candidate (half base, half native measurement) is the weight of the native route in `final.py` since 11-25, scored then (55.40152), two days before the public sand was identified; it was not chosen with the public value in view | Sonnet (`final.py` line 212), Opus | record |

**Contested or not checkable.** Where the true 2 mm value of the six private sands lies. Seats' distributions for t (0 = base, 1 = native alone): Fable mean 0.41, SD 0.4, P(t > 0.25) = 0.63; Opus N(0.30, 0.35); Sonnet median 0.40, 80 % -0.1 to 0.9. All three put Kleinkummerfeld 2-3 apart, near t = 0. The share of cases in which the second final is the better file (0.5 to 0.62) is judgement.

## Blocks by the moderator
None on B1 from the rules: no seat raised a rule objection, and the Auditor's round-1 remark on N5 concerned the wording of `RULES.md` note 13, which is corrected (B3). To be stated plainly: **B1 has no pre-registered train gate.** Under the loop's own adoption path it would not have been built; it exists because the user decided so under the relaxed point 2 (ledger row 24), and the debate's vote is advice on the user's selection, not a replacement for evidence. The evidence behind it is grade T and weak.
On ledger row 24 ("unconditional adoption ... whatever it scores"): all three seats accept the moderator's reading. The public score 17.42624 was predicted to four decimals before the upload and may not be the reason for either choice. If the user does not swap, the record states that as a departure from row 24, for the risk argument and not for the score.

## Answers to the user's four questions
1. **Should you swap?** By the vote, yes, weakly: 4 of 6 weights, the minimum. Expected gain about +0.07 private points (seats: +0.03 to +0.09). In about half of the cases nothing changes (the first final is the better file anyway), in about a third the swap gains up to 1.24 points, in about a fifth it loses up to 1.24. Both choices are defensible; no seat thinks either is a large mistake.
2. **Is it better?** Slightly, in expectation, for one reason that held up under cross-examination: the base value's low level on the test sands comes from its texture-ridge half, which has no skill on train, reads the test sands 3.3 below its train level and runs against the physical direction; the candidate halves that weight. Against it: the replacement measurement cannot be tested on any labelled soil, overshoots on the one lab sand we can see (+1.9 before averaging) and is an extrapolation artefact on one private sand.
3. **Is it generalised?** The first final is the conservative file: every choice in it was either tested on train / SandSnap or confirmed by a one-change test on the public board. The second final is a diversified bet: its four differences (model family, sorting by size, long-axis stone line, native 2 mm value) rest on train or SandSnap evidence that is weak to moderate and on no lab-sand validation, because nothing on disk can provide one. None of them was tuned to the public board (the last one made the public score worse and was predicted to). Under "better of two" the pair can never score worse than the first final alone; the second final only decides how much is gained when the first final's readings are off.
4. **Is it aligned with the competition's rules?** Yes, for both files, by all three seats independently. What was stretched three times on 11-29 is our own two-candidates rule, by the user's decision, written down each time before the upload and disclosed in `WRITEUP.md` section 5.

## The case against the decision, and what would reverse it
The Opponent's case: an expected +0.03 to +0.09 on a stake of 1.24 is inside the noise of the seats' own priors; the only labelled lab sand sits on the break-even with its row worse; the new measurement has no test; the stack now puts 1.24 (2 mm) + 1.15 (20 mm) + 0.59 (sorting) on top of the family difference, so one bad layer can cost the second final the cases it would otherwise have won. What would reverse B1: evidence that the six private sands have a share coarser than 2 mm at or above the base reading (t below 0.25), for example more gravel than the public sand; or the stricter reading of the deduction rule above. Assumption for the register: "the texture ridge's low 2 mm reading of the test sands is a domain-shift error, not gravel".

## B3: corrections to the record (made 22:28)
1. `RULES.md` note 13 and point 3, `WRITEUP.md` section 5, `EXPERIMENTS.md` block of 21:28: "the mean of the two measurements" -> the value halfway between the base value and the candidate (0.75 base + 0.25 native measurement), with the disclosure that the candidate's 0.5 weight dates from the native route of 11-25.
2. Ledger row 24: the sentence on the public sand's position (zero at the break-even t = 0.25, where the public sand sits; negative below, positive above).
3. `PREDICTIONS.md` hit-rate table (additivity 5 of 5); seat predictions of this debate as row 25.
4. `WRITEUP.md`: section 4.2 limits of the native value (three photos, 2.55-fold extrapolation, one sand outside its photos' range, no labelled test); section 6 (`cnn_ens.py` stops on a missing output); section 9 (what the two files hedge; the 20 mm sentence).
5. `HANDOFF.md`: freeze date in the header; point 2.

## Seat predictions for the ledger (private, visible after the deadline)
Pair with ref 59112580 minus pair with ref 59110535, private points, positive = the swap is better: Fable +0.09 (gains 0.34, no change 0.47, loses 0.19); Opus +0.03 (-0.10 to +0.10); Sonnet +0.08. All three: Kleinkummerfeld 2-3's row is worse with the candidate.

## Process notes
Second debate of 11-29 (the limit is two per day plus one after a passed gate). Seats and models as in debate 4. The moderator ran three request scripts between the rounds (`moderator_requests.py`, `moderator_request_h.py`, a re-run of `opus_pairs.py`); one request (a labelled check of the native measurement) could not be run. No file in `subs/` changed during the debate; nothing was submitted.
