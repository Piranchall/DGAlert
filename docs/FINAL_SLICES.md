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
- **Rebalance (added 2 Dec).** F8's subgroup analysis (`reports/final/subgroup_fpr.json`) showed
  that the false-positive rate on **hyphenated** benign domains rose from 0.0% (M1) to 14.9%
  (robustness baseline) and 21.9% (round 3), while other benign domains fell from 11.8% to 8.4%.
  - **Cause:** phase-in rounds add only DGA rows, so the training data moves from about 50% to 54%
    DGA and the model's base value rises (−0.18 to +0.45 log-odds). Borderline hyphenated
    domains are pushed over the threshold.
  - **The fix tested in F9 to F11:** balanced class weights, which keep a 50/50 prior whatever the
    rounds add. Its decision rule, the new round kind, criterion 8 and every threshold are fixed in
    this file before any run.
  - **Disclosure:** the fix was chosen after seeing frozen-set subgroup numbers. It is tested in F9
    on the validation split and held-out halves of the phase-in pool, never on the frozen eval
    set, and the gate decides in F10.
- **Python 3.13** stays.
- **Final tag:** `v3.0-final`, on the commit that is deployed.
- **The presentation** (`.pptx`, speaking script, live demo script and Q&A preparation) is made
  outside the repo and is not a slice. It is prepared after F11, on the final results.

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
| F8 | Final documentation | `feat/subgroup-fpr`, `docs/final-docs` | Piranchal | F7 | Required |
| F9 | Rebalance exploration | `feat/rebalance-explore` | Piranchal | F8 | Rebalance |
| F10 | Criterion 8 and the rebalance round | `feat/rebalance-round` | Hussain | F9 | Rebalance |
| F11 | Rebalance results in the docs | `docs/rebalance-results` | Piranchal | F10 | Rebalance |
| F12 | Final release | `chore/final-release` | Piranchal | F11 | Required |

Round PRs are opened by the retrain workflow with Piranchall's token, so their author is
Piranchall and Hussain approves them.

**Cut line:** if F10's rebalance round has not merged by **2 Dec, 16:00**, stop the rebalance. F11
documents only what was merged (criterion 8, if its PR merged), F8's "Known limitations and
possible improvements" keeps the rebalance as a possible improvement, and F12 goes ahead. Never cut
F12.

## Schedule (deadline 3 Dec)

Commits must be spread across the days, not concentrated before the deadline (the course checks).

| Day | Piranchal | Hussain |
|---|---|---|
| 30 Nov to 1 Dec (done) | F0, F1, F3, F5, F8 PR 1 | C1 to C4, F2, F4, F6 (and the test fix #74), F7; the five real rounds (#73, #75 to #77) |
| Wed 2 Dec, morning | F8 PR 2; F9 | Review F8 PR 2 and F9 |
| Wed 2 Dec, midday | Review F10 | F10 PR, then the rebalance round (dry run, real run, approve the round PR) |
| Wed 2 Dec, afternoon | F11; then F12 (tag `v3.0-final`) | Review F11 and F12 |
| Wed 2 Dec, evening | Presentation, rehearsal and viva practice, both (each explains the other's slices) | |
| Thu 3 Dec | Upload the `.pptx` to LMS; present | |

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
- `src/thresholds.py`: `choose_threshold(p_benign, target_fpr)` returns a threshold whose
  false-positive rate on the given benign probabilities is at most the target (the midpoint of the
  feasible interval, rounded to the fewest decimals that stay inside it), plus the rate achieved.
  Deterministic, handles ties.
- `src.retrain`: in `"target_fpr"` mode, the challenger's threshold is chosen on the **validation
  split's benign rows** (never the frozen set). `latest.json` records `threshold`,
  `threshold_mode`, `target_fpr` and the achieved validation FPR.
- Gate report: ROC and PR curve points (about 100 per curve) for champion and challenger on the
  frozen eval set, overall and for the new families, with each model's operating point. Reported
  only, not a criterion (for slides).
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
    with 1, 2 and 3 hyphens and classifying all six sanity domains correctly (in both variants),
    take the highest matsnu recall on half B after phase-in; within 0.02 of each other, the higher
    seen F1. The 30 Nov exploration expects D. If the rule picks another option, implement that one
    and say so in the PR.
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
  - `robustness_baseline`: no new families and the batch does not advance. The new-family-recall
    criterion becomes "the champion fails criterion 7 and the challenger passes it"; the seen-F1
    criterion allows a drop of `ROBUSTNESS_BASELINE_MAX_SEEN_F1_DROP = 0.02`; all others
    unchanged. The gate refuses this kind when the champion already passes criterion 7, so the
    larger tolerance can only buy robustness, once.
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
  `latest.json` for every challenger. The M1 model gets no reference, because it was trained on the
  validation rows.
- **`/stats` `drift`:** over the last `DRIFT_WINDOW = 500` in-scope predictions (both endpoints):
  flag rate, histogram, and the population stability index (PSI) against the reference. `alert`
  switches on when at least `DRIFT_MIN_PREDICTIONS = 200` are in the window and PSI is at least
  `DRIFT_PSI_ALERT = 0.2`, and switches off only when PSI falls below `DRIFT_PSI_CLEAR = 0.1`
  (hysteresis). One WARNING log line when the alert switches on and one when it switches off. A
  model without a reference reports `reference: null` and never alerts.
- `scripts/drift_demo.py --url`: sends a benign batch drawn from the validation split, then a
  DGA-heavy one, and prints `drift` after each.
- README `/stats` section: what the signal means and does not mean (live traffic is unlabeled, so
  drift is a change in inputs, not a measured accuracy drop), and that the window resets on restart.

**Acceptance**
- Tests: PSI on a hand-computed example, alert on and off, hysteresis, window size, no reference.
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
4. Dry run, then real run, kind `phase_in` (matsnu), with the same checks, only after the baseline
   round's PR has merged and the live `/health` shows its model.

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
    k = 1 to 3, threshold, and the model in production after the round;
  - **per held-out family:** recall across rounds, including the control families never phased
    in;
  - **a chart:** an SVG of per-family recall by round for the slides, written directly with no
    new dependency.
- README Project Focus: the results table from `summary.md`.

**Acceptance**
- The summary is deterministic from committed reports; tested.

## F8: Final documentation

Done as two PRs.

**PR 1 (analysis, #80):** `scripts/subgroup_fpr.py` and the committed `reports/final/subgroup_fpr.*`:
- the false-positive rate on hyphenated and non-hyphenated benign domains of the frozen eval set,
  for M1 and every promoted model, each with its own feature version and threshold, with bootstrap
  intervals;
- the training class balance and base value per model;
- `wedding-muscle.com` per model;
- a reproduction of F1's threshold-only dry run (v1 + matsnu).

Descriptive, not a gate decision.

**PR 2 (documentation):**
- **README:**
  - **Project Focus, final:** what was built; the Option A trade-off with numbers; the rounds
    table; robustness before and after; the drift demo.
  - **What the rounds showed:**
    - cumulative drift across rounds;
    - the class-balance shift and its worked example `wedding-muscle.com`;
    - the hyphenated-benign false-alarm shift;
    - the control families (banjori);
    - mild forgetting;
    - the threshold-only reproduction, and the 26 Nov rejection against the 1 Dec promotion.
  - **Known limitations and possible improvements:** each item says what is missing, why it
    matters and what the fix would be:
    - private suffixes and punycode only flagged;
    - Tranco label noise;
    - the choice of `TARGET_FPR`;
    - single-seed results;
    - the 30 Nov disclosure;
    - a check for control families;
    - a floor against M1 or a total drift budget;
    - the rebalance round (until F9 to F11 replace it with results).
  - Every sentence that still describes M1 as the served model is updated.
  - **Quick start** still works as written.
- **`docs/CHANGES_SINCE_PROPOSAL.md`:** the Option A gate change.
- **`RUNBOOK.md`:** round kinds; rolling back a `v2` model; what to do when the drift alert fires.
- **`AI_USAGE.md`:** final-phase use, including the 30 Nov to 1 Dec Claude chat analysis that
  informed Option A and the Claude Code slices; the review statement.
- **`CONTRIBUTION.md`:** the final-phase member-to-task table from the merged PRs. Round PRs #73
  to #77 are marked as opened by the retrain workflow under Piranchall's token and reviewed and
  merged by Hussain. Each member writes their own reflection.

**Acceptance**
- The other member follows the README from a clean clone to a running container and a live call
  without help. Every number is traceable to a committed report. Tests pass.

## F9: Rebalance exploration

**Do**
- **`src/subgroups.py`:** `is_hyphenated(sld)` and `subgroup_fpr(...)`, moved out of
  `scripts/subgroup_fpr.py`, which then imports them. F10's criterion 8 uses the same code.
- **Training with class weights:** `src.retrain` passes `RETRAIN_CLASS_WEIGHT` to the HGB.
  - Add `RETRAIN_CLASS_WEIGHT = None` to `config.py` (today's behaviour; F10 switches it).
  - Check that the pinned scikit-learn's `HistGradientBoostingClassifier` accepts
    `class_weight="balanced"`; if not, pass equivalent `sample_weight`s.
- **`scripts/explore_rebalance.py`.** It must never read `eval_frozen`.
  - **Data:** for each phased-in family (matsnu, nymaim, simda, dyre, shiotob), split its
    phase-in pool rows into halves A and B, grouped by second-level label and seeded. Train on
    `train_fit` plus every half A. Measure seen-family metrics and benign subgroups on the
    validation split, and phase-in recall on the halves B.
  - **Options** (both `HistGradientBoostingClassifier` with `HGB_PARAMS`, feature set `v2` with
    its monotonic constraint, threshold from `choose_threshold` at `TARGET_FPR` on the validation
    benign rows):
    - U: unweighted (today);
    - W: `class_weight="balanced"`.
  - **Measures per option:**
    - the validation FPR on hyphenated and on non-hyphenated benign rows, with row counts and
      bootstrap intervals for W − U;
    - seen F1 and ROC-AUC;
    - recall on the halves B, per family and pooled;
    - hyphen robustness at k = 1, 2 and 3 (`src.robustness`, same rule);
    - the six sanity domains;
    - the training DGA share and the base value;
    - the threshold.
  - **`wedding-muscle.com`:** P(dga), label and the `hyphen_count` contribution for each option.
    This is **reported only, never part of the rule**, because choosing by one hand-picked domain
    would be cherry-picking.
  - **Decision rule, declared here before running:** choose W only if all hold, comparing W with
    U:
    1. the hyphenated-benign FPR falls by at least 0.02;
    2. seen F1 drops by at most 0.01;
    3. pooled recall on the halves B drops by at most 0.02;
    4. robustness is at least 0.90 at k = 1, 2 and 3;
    5. all six sanity domains are correct.

    Otherwise keep U.
  - Log both options as MLflow runs (local store, experiment `dgalert-final-explore`). Commit
    `reports/explore/rebalance_options.json` and `.md`.
- README: a short "Rebalance exploration" subsection with the command, the report link and the
  rule's outcome.

**Acceptance**
- The report is identical across two runs. A test proves the script never opens `eval_frozen`.
- With `RETRAIN_CLASS_WEIGHT = None`, re-scoring round 3 reproduces its committed report.
- Tests: `src.subgroups` on hand-made rows; the class weight reaches the model; the decision rule
  on hand-made results (each condition failing on its own).
- `scripts/subgroup_fpr.py` still reproduces `reports/final/subgroup_fpr.json` byte for byte.

## F10: Criterion 8 and the rebalance round

**Do (the PR, before any real round)**
- **Criterion 8, every round kind:** on the frozen eval set's hyphenated benign rows, the
  challenger's FPR may rise by at most `HYPHEN_FPR_MAX_RISE = 0.005` over the champion's. It uses
  `src.subgroups`. Both values are reported, with row counts.
- **Round kind `rebalance`** (`src.retrain --kind`, `retrain.yml` input `kind`):
  - no new families; the batch does not advance; `phased_in_families` is unchanged;
  - trains on `train_fit` plus all phased-in families' pool rows (the same rows as round 3);
  - criterion 1 becomes "the hyphenated-benign FPR falls by at least
    `REBALANCE_MIN_HYPHEN_FPR_DROP = 0.02`";
  - every other criterion is unchanged: hash, seen F1 drop at most 0.01, FPR rise at most 0.005,
    prior-family recall drop at most 0.02 (all five phased-in families), sanity, robustness
    (criterion 7) and criterion 8.
- **`config.py`:** `RETRAIN_CLASS_WEIGHT = "balanced"` if F9's rule chose W. If it kept U, this PR
  adds criterion 8 only, and no round is run.
- **`scripts/rounds_summary.py`** labels a `rebalance` round ("rebalance, <date>") and shows
  criterion 8. `scripts/subgroup_fpr.py` picks up a promoted rebalance model.
- README gate section: eight criteria, the rebalance kind, and the rebalance disclosure from
  "Decisions already taken".

**Acceptance (the PR)**
- Tests: criterion 8 pass and fail; the rebalance kind promotes and rejects; criterion 1 replaced
  for that kind only; the batch is unchanged.
- Re-scoring round 3 gives the same PROMOTE, with criterion 8 reported.
- The tests hold for any production model (as fixed in #74).

**Manual, after the PR merges (Actions, on `main`, only if F9 chose W)**
1. Dry run, kind `rebalance`; paste the summary.
2. Real run, same kind. Its PR (promotion or record) runs CI; Hussain approves and merges.
3. After a promotion, the live checks: `/health`, `/explain` on `wedding-muscle.com` and
   `scripts/hyphen_evasion.py --url`. Post the outputs on the round PR.

If the round is rejected, merge its record PR and stop. Change nothing.

## F11: Rebalance results in the docs

**Do**
- Regenerate and commit `reports/retrain/summary.*` and `reports/final/subgroup_fpr.*` with the
  rebalance round, whether promoted or rejected.
- **README:**
  - "What the rounds showed": the rebalance round's result, with numbers;
  - "Known limitations and possible improvements": replace the rebalance item with its result;
    keep the rest;
  - the `wedding-muscle.com` worked example: add the rebalance model's row.
- `docs/CHANGES_SINCE_PROPOSAL.md`: criterion 8 and the rebalance kind.
- `RUNBOOK.md`: the `rebalance` round kind.

**Acceptance**
- Every number is traceable to a committed report. Tests pass.

## F12: Final release

**Do**
- `src.__version__ = "3.0.0"`.
- `CONTRIBUTION.md`: rows for F8 PR 2, F9, F10 (and its round PR, if any), F11 and this PR. Each
  member's reflection is written by that member.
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

## Known limitations and possible improvements (not done in this phase)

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