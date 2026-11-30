# DGAlert: final-phase slice plan

Each slice is one GitHub issue, one branch, one pull request, reviewed and merged by the **other**
member. In Claude Code, start a fresh session and say: `Do slice F3 from docs/FINAL_SLICES.md.`
`CLAUDE.md` holds the workflow every slice follows.

## Decisions already taken

- **Corrections C1 to C4 are merged (#51, 1 Dec):** every model carries its own `feature_version`
  and `threshold`; retraining rounds are recorded in the committed MLflow store `mlflow_kaizen/`;
  every real round opens a PR (promotion or record-only); `/health` shows the feature version and
  threshold; `/stats` counts `/explain`.
- **Option A (1 Dec).** Every fix for hyphen evasion costs about 0.012 to 0.017 seen-family F1 at a
  matched false-positive rate, so the M2 gate (F1 drop at most 0.01) would reject all of them. The
  gate has no robustness check, so we add one: a permanent hyphen-robustness criterion, and a
  one-time **robustness baseline** round that may lose up to 0.02 seen F1 to fix robustness (F3).
- **Disclosure.** Option A and `TARGET_FPR = 0.10` were chosen after an exploratory analysis on
  30 Nov (Claude chat) that scored options on the **frozen eval set**, single seed. That set is
  reserved for promotion decisions, so the design choice is made again in F2 on the validation
  split and a held-out half of the matsnu pool, never on the frozen set. The 30 Nov numbers are in
  the appendix for orientation only.
- **Pre-registration.** Gate criteria, `TARGET_FPR`, the feature definitions and the retraining
  configuration are fixed in merged PRs **before** the real rounds that use them. After seeing a
  real round's result, nothing is changed in response; a rejection is recorded and explained.
- **Python 3.13** stays, instructor confirmation pending (email in F0).
- **Final tag:** `v3.0-final`, on the commit that is deployed.

## Overview

| ID | Slice | Branch | Owner | Depends on | Priority |
|---|---|---|---|---|---|
| F0 | Final-phase setup | `chore/final-setup` | Piranchal | none | Required |
| F1 | Threshold tuning on validation | `feat/threshold-tuning` | Piranchal | F0 | Option A |
| F2 | Hyphen-safe feature set | `feat/hyphen-safe-features` | Hussain | F1 | Option A |
| F3 | Robustness criterion and baseline round | `feat/robustness-gate` | Piranchal | F1 | Option A |
| F4 | Bootstrap confidence intervals | `feat/bootstrap-ci` | Hussain | F3 | Nice to have |
| F5 | Drift signals in `/stats` | `feat/drift-signals` | Piranchal | F3 | Focus area |
| F6 | Baseline and matsnu rounds | `feat/rounds-hyphen-safe` | Hussain | F2, F3, F5 (F4 if merged) | Option A |
| F7 | Remaining rounds and results | `feat/rounds-summary` | Hussain | F6 | Focus area |
| F8 | Final documentation | `docs/final-docs` | Piranchal | F7 | Required |
| F9 | Presentation and demo script | `docs/presentation` | Hussain | F7 | Required |
| F10 | Final release | `chore/final-release` | Piranchal | F8, F9 | Required |

Round PRs are opened by the retrain workflow with Piranchall's token, so their author is
Piranchall and Hussain approves them.

**Cut line if behind on Wed 9 Dec:** drop F4; F7 stops after the rounds already run. Never cut F8,
F9 or F10.

## Schedule (assumes the presentation in the week of 14 Dec; confirm on LMS)

Commits must be spread across the days, not concentrated before the deadline (the course checks).

| Day | Piranchal | Hussain |
|---|---|---|
| Tue 1 Dec | F0 | Review F0; send the instructor email |
| Wed 2 | F1 | Review F1 |
| Thu 3 | F3 (after F1 merges) | F2 (after F1 merges) |
| Fri 4 | F3; review F2 | F2 |
| Sat 5 | F5 (after F3 merges) | F4 (after F3 merges) |
| Sun 6 | F5; review F4 | F6 config PR |
| Mon 7 | Review F6 | F6 rounds: baseline, then matsnu (approve the round PRs) |
| Tue 8 | Walk Hussain through F1, F3, F5 | F7 rounds 2 and 3 |
| Wed 9 | F8 | F7 summary; walk Piranchal through F2, F4, F6 |
| Thu 10 | F8 | F9 |
| Fri 11 | F10: clean clones, tag | F9: first full rehearsal |
| Sat 12 to Sun 13 | Rehearsals and viva practice, both | |

---

## F0: Final-phase setup

**Do**
- Commit this file as `docs/FINAL_SLICES.md`. Make sure `CLAUDE.md` points to it and add one hard
  rule: never change gate criteria, `TARGET_FPR`, feature definitions or retraining configuration
  in response to a real round's result; a change needs its own slice, merged before the next round.
- Create one GitHub issue per slice F1 to F10 with `gh issue create`, the slice text as the body,
  label `final`, assigned to the owner (`hmazhar008` or `Piranchall`).
- `CONTRIBUTION.md`: fill the approver and date of #51's row (Piranchall, 1 Dec), and start a
  final-phase table (rows are added as PRs merge).

**Manual**
- Email the instructor: Python 3.13 instead of 3.11 (with the honest reason from
  `docs/CHANGES_SINCE_PROPOSAL.md`) and the group of two. Keep the reply for F8.

**Acceptance**
- Issues F1 to F10 exist and are assigned. CI green.

## F1: Threshold tuning on validation

Today every model labels a domain DGA at P(dga) >= 0.5. Round 1 showed that a fixed threshold mixes
"ranks DGA higher" with "sits on the other side of 0.5", and the false-positive criterion rejected a
challenger whose ranking was better. Each challenger should pick its own threshold for a declared
false-positive rate, on data the gate never sees.

**Do**
- `config.py`: `TARGET_FPR = 0.10` (declared 1 Dec; just below the M1 champion's frozen-set FPR of
  0.1066, so a tuned model never raises false alarms above M1's level) and
  `RETRAIN_THRESHOLD_MODE = "fixed"` (keeps 0.5; F6 switches it to `"target_fpr"`).
- `src/thresholds.py`: `choose_threshold(p_benign, target_fpr)` returns the smallest threshold
  whose false-positive rate on the given benign probabilities is at most the target, plus the rate
  achieved. Deterministic, handles ties.
- `src.retrain`: in `"target_fpr"` mode, the challenger's threshold is chosen on the **validation
  split's benign rows** (never the frozen set). `latest.json` records `threshold`,
  `threshold_mode`, `target_fpr` and the achieved validation FPR.
- Gate report: ROC and PR curve points (about 100 per curve) for champion and challenger on the
  frozen eval set, overall and for the new families. Reported only, not a criterion (for slides).
- README "Retraining loop": how the threshold is chosen and why.

**Acceptance**
- Tests: `choose_threshold` on a hand-computed example, including ties and a target of 0.
- With the default `"fixed"` mode, re-scoring round 1 gives the same decision and values as
  `reports/retrain/round_1_rejected.json`.
- A local dry run in `"target_fpr"` mode shows an achieved validation FPR at most 0.10.

## F2: Hyphen-safe feature set

The current features read a hyphen as a strong benign signal, so inserting one hyphen makes every
detected DGA domain look benign (evasion). Choose the fix on data the gate never sees, then register
it as feature set `v2`.

**Do**
- `scripts/explore_hyphen_options.py`. It must never read `eval_frozen`.
  - **Data:** train on `train_fit`; seen-family metrics on the validation split; for "can matsnu be
    learned", split the matsnu rows of the phase-in pool into two halves grouped by second-level
    label (seeded), train with half A and measure matsnu recall on half B.
  - **Options** (all `HistGradientBoostingClassifier` with `HGB_PARAMS`, threshold from
    `choose_threshold` at `TARGET_FPR` on validation):
    - A: current features (`v1`);
    - B: all features computed on the label with hyphens removed, without `hyphen_count`;
    - C: `v1` plus training augmentation (hyphenated copies of 10% of training DGA rows, one hyphen
      at a random interior position);
    - D: B plus `hyphen_count` with a monotonic constraint, so a hyphen can only raise P(dga).
  - **Measures** per option, without and with matsnu half A: validation seen F1 and FPR, ROC-AUC,
    matsnu recall on half B, the six sanity domains, and evasion: of the validation DGA rows the
    model detects, the share still detected after inserting 1, 2 and 3 hyphens at random interior
    positions (seeded; never leading, trailing or next to another hyphen).
  - **Decision rule, declared here before running:** among options still detecting at least 90%
    with 1, 2 and 3 hyphens, take the highest matsnu recall on half B after phase-in; within 0.02 of
    each other, the higher seen F1. The 30 Nov exploration expects D. If the rule picks another
    option, implement that one and say so in the PR.
  - Log each option as an MLflow run (local store, experiment `dgalert-final-explore`); commit
    `reports/explore/hyphen_options.json` and `.md`.
- Register the chosen option as feature set `"v2"`. Monotonic constraints belong to the feature
  set, and `src.retrain` passes them to the model as `monotonic_cst`. If C wins, the augmentation
  lives in `src.retrain`'s training data, not in the features.
- `/explain` works for a `v2` model.
- Do **not** change `RETRAIN_FEATURE_VERSION` (that is F6).

**Acceptance**
- The report is identical across two runs. A test proves the script never opens `eval_frozen`.
- Tests: `v1` values unchanged; for `v2`, inserting hyphens never lowers P(dga) of a trained model
  (if D) or never changes the hyphen-free features (if B or D); for a `v2` model,
  `wedding-muscle.com`'s `hyphen_count` contribution in `/explain` is not negative (if D).

## F3: Robustness criterion and baseline round

Option A in code: a seventh gate criterion for every round, and a round kind that fixes robustness
once.

**Do**
- `src/robustness.py`: `hyphen_robustness(model, info, slds, k, n, seed)`, the share of a model's
  detected DGA labels still detected after inserting k hyphens (same insertion rule as F2).
  Deterministic and feature-version aware. `scripts/hyphen_evasion.py` uses it.
- **Criterion 7, every round:** from the frozen eval set's seen-family DGA rows that the challenger
  detects, a seeded sample of `HYPHEN_ROBUSTNESS_SAMPLE = 2000`; for k = 1, 2 and 3 the share still
  detected is at least `HYPHEN_ROBUSTNESS_MIN = 0.90`. The champion's values are reported alongside.
- **Round kinds** in `src.retrain` (`--kind`) and `retrain.yml` (input `kind`, a choice, default
  `phase_in`):
  - `phase_in`: as today, plus criterion 7.
  - `robustness_baseline`: no new families and the batch does not advance. Criterion 1 becomes
    "the champion fails criterion 7 and the challenger passes it"; criterion 3 allows a seen F1
    drop of `ROBUSTNESS_BASELINE_MAX_SEEN_F1_DROP = 0.02`; all others unchanged. The gate refuses
    this kind when the champion already passes criterion 7, so the larger tolerance can only buy
    robustness, once.
- Reports and `latest.json` record the round kind. Propose a naming scheme that keeps "round 1
  (matsnu, rejected 26 Nov)" clearly apart from the baseline round and later rounds.
- README gate section: seven criteria, the baseline rule, why seen F1 cannot measure robustness,
  and the disclosure from "Decisions already taken".

**Acceptance**
- Tests: criterion 7 pass and fail; baseline promote and reject; the refusal when the champion
  passes criterion 7; the 0.02 tolerance applies to the baseline kind only.
- Re-scoring round 1 gives the same REJECT, with criterion 7 added to the reasons.

## F4: Bootstrap confidence intervals

Several differences between rounds are around 0.005; readers should see which are within noise.

**Do**
- Gate report: 95% intervals from 1000 bootstrap resamples of the frozen eval set (seeded,
  stratified by label) for seen F1, FPR and new-family recall: champion, challenger and the
  difference. Reported only, not a criterion.
- README: how to read them; which of round 1's differences were within noise.

**Acceptance**
- Deterministic; tested on a small hand example; adds at most about two minutes to a round on the
  runner.

## F5: Drift signals in `/stats`

The focus area names drift; `/stats` already counts predictions. Add a signal that says "the traffic
looks different from what this model expects" and raises an alert.

**Do**
- **Reference per model:** the P(dga) histogram (10 equal bins on [0, 1]) and flag rate of the
  validation split's **benign** rows, because normal traffic is mostly benign. The balanced
  validation set would make normal traffic itself look like drift. `src.retrain` stores it in
  `latest.json` for every challenger; `python -m src.drift_reference` adds it for the current
  production model.
- **`/stats` `drift`:** over the last `DRIFT_WINDOW = 500` in-scope predictions (both endpoints):
  flag rate, histogram, and the population stability index (PSI) against the reference. `alert` is
  true when at least `DRIFT_MIN_PREDICTIONS = 200` are in the window and PSI is at least
  `DRIFT_PSI_ALERT = 0.2` (a common rule of thumb). One WARNING log line when the alert switches on
  and one when it switches off. A model without a reference reports `reference: null` and never
  alerts.
- `scripts/drift_demo.py --url`: sends a benign-looking batch, then a DGA-heavy one, and prints
  `drift` after each.
- README `/stats` section: what the signal means and does not mean (live traffic is unlabeled, so
  drift is a change in inputs, not a measured accuracy drop), and that the window resets on restart.

**Acceptance**
- Tests: PSI on a hand-computed example, alert on and off, window size, no reference.
- In a local Docker run, the demo switches the alert on.

## F6: Baseline and matsnu rounds

**Do (the PR, before any real round)**
- `config.py`: `RETRAIN_FEATURE_VERSION = "v2"` and `RETRAIN_THRESHOLD_MODE = "target_fpr"`.
  Nothing else.
- PR body: expected outcomes from F2's report and the pre-registration statement.

**Manual, after the PR merges, in this order (Actions, on `main`)**
1. Dry run, kind `robustness_baseline`; read the summary.
2. Real run, same kind. Its PR (promotion or record) runs CI; Hussain approves; merge.
3. After a promotion, check the live service:
   - `/health` shows `feature_version: v2`, the new threshold and model version;
   - `/explain` on `wedding-muscle.com`;
   - `scripts/hyphen_evasion.py` against the live URL.

   Paste the outputs as a comment on the round PR.
4. Dry run, then real run, kind `phase_in` (matsnu), with the same checks.

**If a round is rejected**
- Merge its record PR, stop, and write up the reasons. Do not change anything in response
  (pre-registration).

**Acceptance**
- Both real rounds are in `mlflow_kaizen/` and `reports/retrain/`. The live model is the last
  promoted one, and the checks are recorded on the PRs.

## F7: Remaining rounds and results

**Manual**
- Rounds for batch 2 (nymaim, simda) and batch 3 (dyre, shiotob), with the same procedure as F6.

**Do**
- `scripts/rounds_summary.py`, reading only the committed `reports/retrain/*.json`, writes
  `reports/retrain/summary.json` and `.md`:
  - **per round:** kind, families, decision, seen F1, FPR, new-family recall, robustness for
    k = 1 to 3, threshold;
  - **per held-out family:** recall across rounds, including the control families never phased
    in;
  - **a chart:** an SVG of per-family recall by round for the slides, written directly with no
    new dependency.
- README Project Focus: the results table from `summary.md`.

**Acceptance**
- The summary is deterministic from committed reports; tested.

## F8: Final documentation

**Do**
- **README:**
  - **Project Focus, final:** what was built; the Option A trade-off with numbers; the rounds
    table; robustness before and after; the drift demo.
  - **Limitations:** private suffixes and punycode only flagged; Tranco label noise; the choice of
    `TARGET_FPR`; single-seed results; the 30 Nov disclosure.
  - **Quick start** still works as written.
- **`docs/CHANGES_SINCE_PROPOSAL.md`:** the Option A gate change and the instructor's reply on
  Python and group size.
- **`RUNBOOK.md`:** round kinds; rolling back a `v2` model; what to do when the drift alert fires.
- **`AI_USAGE.md`:** final-phase use, including the 30 Nov to 1 Dec Claude chat analysis that
  informed Option A and the Claude Code slices; the review statement.
- **`CONTRIBUTION.md`:** the final-phase member-to-task table from the merged PRs (C1 to C4, F
  slices and round PRs). Each member writes their own reflection.

**Acceptance**
- The other member follows the README from a clean clone to a running container and a live call
  without help. Every number is traceable to a committed report. Tests pass.

## F9: Presentation and demo script

**Do**
- **`docs/PRESENTATION.md`:** a slide outline for 10 to 12 minutes, with timings, covering each
  item the course requires:
  - the problem statement;
  - the pipeline walkthrough;
  - one MLflow screenshot (the retraining store, rounds side by side);
  - CI passing on the latest tag;
  - a live demo of `/predict` and `/explain` on the deployed service;
  - the design trade-off, 1 to 2 minutes (robustness against seen F1, Option A);
  - the focus area beyond the baseline (KaizenML rounds, the gate, drift signals).
- **The live demo script, in PowerShell:**
  - wake the service 5 minutes before;
  - `/health`;
  - `/predict` on one DGA and one benign domain;
  - `/explain` on `wedding-muscle.com`;
  - the hyphen trick now failing;
  - `/stats` with `drift`.

  Fallbacks: a local Docker run of the same tag, then screenshots.
- **Q&A preparation:** likely questions per component, short answers with file pointers. Each
  member practises answering on the other's code.
- The `.pptx` is built from the outline and uploaded to LMS (not committed).

**Acceptance**
- A full rehearsal with both members presenting, timed at no more than 12 minutes. The demo was run
  once on campus Wi-Fi.

## F10: Final release

**Do**
- `src.__version__ = "3.0.0"`.
- Clean clone on both laptops: Quick start and the full test suite.
- After this PR merges: tag `v3.0-final` on the merge commit, and confirm:
  - CI is green on the tag;
  - GHCR has `v3.0-final`;
  - the live `/health` `git_sha` equals the tag's commit.

**Manual**
- Upload the `.pptx` to LMS.

**Acceptance**
- The tag's CI is green, and the live service runs the tagged commit.

---

## Not in the final phase

- Scoring the label below a private suffix (only flagged out of scope, since S4).
- Filtering Tranco label noise.
- Hashing `features.py` itself into the feature guard. C2 checks the feature names and the word
  list; a code change still needs a new feature version by convention.

## Appendix: exploratory numbers (30 Nov, frozen eval set, single seed)

For orientation only; the decision is made in F2 on other data. Challengers use a threshold chosen
on validation for a 10% FPR; the champion uses 0.5. "Caught after hyphens" means detected DGA
domains still detected after inserting hyphens at random positions.

| Option | Seen F1 | FPR | matsnu | dyre | Caught after hyphens |
|---|---|---|---|---|---|
| Champion (gb, M1) | 0.8891 | 0.1066 | 0.056 | 0.645 | 0% (one hyphen in the middle) |
| Old round 1 (v1 + matsnu) | 0.8810 | 0.0944 | 0.749 | 0.367 | about 3% |
| B, round 0 | 0.8754 | 0.0917 | 0.194 | 0.465 | 100% |
| B + matsnu | 0.8746 | 0.0922 | 0.250 | 0.454 | 100% |
| C + matsnu | 0.8735 | 0.0931 | 0.767 | 0.908 | 91% with 1 hyphen, 16% with 2 |
| D, round 0 | 0.8754 | 0.0917 | 0.194 | 0.465 | 100% with 1 to 3 |
| D + matsnu | 0.8718 | 0.0926 | 0.676 | 0.433 | 100% with 1 to 3 |

At the fixed 0.5 threshold, B's round 0 failed the M2 gate on FPR (+0.0071), and B + matsnu failed
it again (+0.0123 over B's round 0).
