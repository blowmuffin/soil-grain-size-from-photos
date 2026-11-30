# Soil grain-size distributions from photos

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

The working logs that `WRITEUP.md` cites (`EXPERIMENTS.md`, `PREDICTIONS.md`, `LESSONS.md`, `HANDOFF.md`, `LOOP.md`,
`PLAN.md`) are not published here; references to them point to files that are not in this repository.
