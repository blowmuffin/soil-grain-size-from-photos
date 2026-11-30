# Debate 1 — verdict (moderator, 2026-11-28 08:10 IST)

Question: what should be done before the freeze (11-29 12:00 IST) to get the best private score, and is the selected pair the best pair we can field?
Seats: Fable (pair design, Lidl row), Opus (sands, outside knowledge), Sonnet (facts, rules, process). Two rounds. Files in this folder: `brief.md`, `round2.md`, `<seat>_r1.md`, `<seat>_r2.md`, Fable's scripts.

## Verdict in one line
**Hold the selected pair (3 of 3 after cross-examination). No experiment is started. Four small actions are taken: a tighter ViT-L gate, two selection checks, three corrections of our own statements.**

## Facts (each confirmed by a second seat or by a command the moderator ran)
| Fact | Confirmed by | Grade |
|---|---|---|
| Both selected files are valid and differ only in the 0.2 and 0.63 mm columns of the seven sand rows | Sonnet, Fable | checked |
| Router: seven sands, three non-sands; the closest private soil is 8.76 points above the threshold of 80 | Sonnet, Fable | T |
| SandSnap cross-validation error: CNN family 0.1272 ln, DINO family 0.1160 ln; their errors correlate at r 0.874 | Sonnet, Opus, moderator | T |
| The difference between two readers' errors has a site-bootstrap SD of 0.0047–0.0078 ln, so the old gate margin (0.116 → 0.112) is inside noise | Opus, Sonnet, moderator (`noise_check`) | T |
| Axis sizes on the private soils: family 29.0 EMD (4.1 points), sorting 20.6, half cover line for Lidl 6.6 (full cover line 13.1) | Fable, Sonnet, Opus | checked |
| **The uncovered worst case is 6.62 private points** (all six sands 0.2 ln coarser than the CNN family reads); 3.85 is the fine side only. The red team's scenario set had −0.2 and +0.1 ln, not +0.2 | Fable, Opus, Sonnet (three independent rebuilds) | checked |
| On the public sand the CNN family reads ln d50 −1.066, the DINO family −1.154; the score-derived value is −1.091. Truth lies between the two files, nearer the CNN one | Opus, Sonnet | S-derived |
| On SandSnap, where the two families differ, the truth sits about 90 % of the way from the CNN to the DINO reading (Fable's round-1 figure of 61 % used ViT-S alone and was withdrawn) | Sonnet, Fable r2 | T |
| Lidl row: 40.7 % finer than 6.3 mm, below every train gravel (≥ 50.7); its 2 → 6.3 mm step (10.1) is below every train step (15.0–41.0). The two public non-sands show the same small steps in our file and in the re-fit truths | Fable, Opus, Sonnet, moderator | checked + R |
| Stone-led coarse tails gained 11.61 EMD on the two public non-sands in a clean one-change pair | Fable, Sonnet, Opus | S |
| A floor at the train minimum for 6.3 mm, applied to every non-sand, would lift Münster by about 15 EMD (about +3.5 to +5 public) | Opus, Sonnet, Fable | R |
| No published sand-photo method found on the web reports a d50 error below our 12–13 %; no openly licensed lab-photo set of clean sieved sands is usable before the freeze | Opus; Fable matched the Montréal facts to the paper's abstract | N (web) |
| All 14 kernels private; code dataset not reachable without sign-in; rebuild audit exit 0 at 07:48 after the `calib_native.py` fix | Sonnet (files), moderator (commands) | checked |

**Contested or not checkable:** Opus's "over-reads fine sands by 0.06 ln" (Fable gets +0.010); whether the Kleinkummerfeld sands were photographed like the Airbus sands; which notebook files were the scored ones; the Buscombe error figure quoted from the web.

## Actions
| # | Action | Votes | Rule check | Decision |
|---|---|---|---|---|
| A1 | Tighten the ViT-L gate before its result is read: add (c) gain beyond noise and (d) pair not weakened | do 3 / 3; form of (d): d2 Opus + Fable, d1 Sonnet | none | **Done 08:10.** Gate = a, b, c and d2, fixed in `research/scripts_2026-11-28/dino3_gate.py` and ledger row 10. Sonnet's objection to d2 (not mechanical) is met by fixing every parameter and seed in the script before the result exists. d1 is dropped: `regret.py` uses the one-sided scenario set and, rebuilt, would rate a collapsed pair as better |
| A2 | No Montréal lab-photo validation before the freeze | 3 / 3 | M2 would need a licence note and the user's yes | **Closed.** 5–7 h, probably under 10 clean dry sands, another camera and lab, 14 sieve points: it could not overrule the in-domain check on BS6-3 |
| A3 | Check "Selected 2/2" by hand on 11-29 evening and 11-30 morning, from one session | 3 / 3 | §2.2 | **In `LOOP.md`** (verification passes). Read-only; the loop never clicks there |
| A4 | Licence and pinning notes in `RULES.md` and `WRITEUP.md` | 3 / 3, reworded | M3 | **Done.** Wording corrected after Fable's check: no value in the DINO-family file depends on a ResNet output, although the build script reads the ResNet tables on the way |
| A5 | Quote 6.62 (coarse side) next to 3.85 (fine side); correct what we say about looks at test photos | 3 / 3 | N1 | **Done.** `RULES.md` audit table and `WRITEUP.md` section 2 now name all three log remarks (Audorfring, Lidl, and a 11-27 comparison of Lidl candidates with a "H374-like" row) and state that none changed a file |
| A6 | Lidl row: keep, or test a train-derived floor | keep 3 / 3; no test | a floor fitted on train would be allowed | **Keep.** The floor's public result is known in advance (Münster refutes it) and would say nothing about Lidl; no submission is spent |

## What the debate changed in what we believe
1. The pair covers a shared error on the **fine** side only up to 3.85 points and not at all on the coarse side (6.62). Evidence against the coarse side: on BS6-3 the CNN family already reads 0.025 ln coarser than the truth. Nothing buildable reads coarser than the CNNs.
2. When the families disagree, SandSnap favours the DINO reading (about 90 : 10 along the gap), while the one lab sand favours the CNN reading. The earlier "CNN 60 : 40" for Kleinkummerfeld 2-2 is not supported by SandSnap; both files stay because the two kinds of evidence point opposite ways.
3. SandSnap is 108 samples from 36 sites with one site holding 65 samples: sample-weighted errors (0.127 / 0.116) are dominated by that site. Differences under 0.01 ln are noise.
4. The Lidl row is outside the train range on purpose (stone area 60 % in Fable's reading of `cache/stone_audit.csv`), and the public non-sands are outside it in the same direction.

## Dissent kept on record
- **Sonnet:** prefers d1 for the gate and expects any pair-level test to act as a veto. What would prove Sonnet right: a ViT-L result that passes a, b, c and d2 while the family gap on the two disputed sands collapses. The script prints that gap for exactly this reason.
- **Opus:** the coarse side is plausible only for the two Kleinkummerfeld sands (zoom shrinkage of about 20 %). No test exists.
- **Fable:** d2's 90 % interval is about ±0.2 points, so it can veto but not prove a gain.

## Process notes for the next debate
- Seats overwrote each other's scratch files in the shared scratchpad: each seat keeps its scripts in the debate folder under its own prefix.
- Fable used 31 and 46 tool calls against budgets of 25 and 15: state the budget as a hard stop in the seat's prompt.
- Round 2 found three errors in round 1 (a wrong family in a simulation, a one-sided scenario set, an incomplete disclosure). The cross-examination paid for itself.
