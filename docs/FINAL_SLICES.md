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
- **Rebalance (added 2 Dec, tested in F9, not adopted).** F8's subgroup analysis
  (`reports/final/subgroup_fpr.json`) showed that the false-positive rate on **hyphenated** benign
  domains rose from 0.0% (M1) to 14.9% (robustness baseline) and 21.9% (round 3), while other
  benign domains fell from 11.8% to 8.4%.
  - **Hypothesis tested:** phase-in rounds add only DGA rows, so the training data moves from about
    50% to 54% DGA and the model's base value rises; balanced class weights would keep a 50/50
    prior.
  - **Disclosure:** the fix was chosen after seeing frozen-set subgroup numbers, so it was tested
    in F9 on the validation split and held-out halves of the phase-in pool, never on the frozen
    eval set, with a decision rule declared before the run.
  - **Outcome (F9, `reports/explore/rebalance_options.json`):** the rule kept the unweighted
    model. The hyphenated-benign FPR rose by 0.0028 (interval includes 0) instead of falling by
    0.02. The weights changed only the prior (rank correlation 0.997, ROC-AUC unchanged); the
    threshold, re-chosen for the same 10% FPR, moved with the prior and cancelled it. The extra
    false alarms come from what the model learned about hyphens, not from class balance.
  - **Consequence (2 Dec):** the planned slices for criterion 8 and a rebalance round, and for
    their documentation, are dropped. No rebalance round runs and no criterion 8 is added to the
    gate. F10 (the release) documents the F9 outcome and the retrospective criterion 8 analysis.
- **Python 3.13** stays.
- **Final tag:** `v3.0-final` (F10); `v3.1-final` after the web demo (F11), on the commit that is deployed.
- **The presentation** (`.pptx`, speaking script, live demo script and Q&A preparation) is made
  outside the repo and is not a slice. It is prepared after F10, on the final results.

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
| F10 | Final release | `chore/final-release` | Piranchal | F9 | Required |
| F11 | Web demo | `feat/web-demo` | Hussain | F10 | Demo |
| F12 | Evidently drift report, drift alert, logging docs | `feat/drift-evidently-alerts` | Piranchal | F11 | Monitoring |
| F13 | Short README and full report | `docs/readme-report` | Piranchal | F12 | Readability |

Round PRs are opened by the retrain workflow with Piranchall's token, so their author is
Piranchall and Hussain approves them.

**Dropped on 2 Dec:** "Criterion 8 and the rebalance round" (issue #82) and "Rebalance results in
the docs" (the issue created with it). F9's rule kept the unweighted model, so no round runs and
criterion 8 would only constrain future rounds; its retrospective result is documented in F10.

## Schedule (deadline 3 Dec)

Commits must be spread across the days, not concentrated before the deadline (the course checks).

| Day | Piranchal | Hussain |
|---|---|---|
| 30 Nov to 1 Dec (done) | F0, F1, F3, F5, F8 PR 1 | C1 to C4, F2, F4, F6 (and the test fix #74), F7; the five real rounds (#73, #75 to #77) |
| Wed 2 Dec, morning (done) | F8 PR 2 (#81); F9 (#84) | Review F8 PR 2 and F9 |
| Wed 2 Dec, afternoon | F10 (docs fixes, version, tag `v3.0-final`) | Review F10; clean-clone check |
| Wed 2 Dec, evening | Presentation, rehearsal and viva practice, both (each explains the other's slices); each writes their own reflection | |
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

**PR 2 (documentation, #81):**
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
    - the rebalance round (until F9 and F10 replace it with its result).
  - Every sentence that still describes M1 as the served model is updated.
  - **Quick start** still works as written.
- **`docs/CHANGES_SINCE_PROPOSAL.md`:** the Option A gate change.
- **`RUNBOOK.md`:** round kinds; rolling back a `v2` model; what to do when the drift alert fires.
- **`AI_USAGE.md`:** final-phase use, including the 30 Nov to 1 Dec Claude chat analysis that
  informed Option A and the Claude Code slices; the review statement.
- **`CONTRIBUTION.md`:** the final-phase member-to-task table from the merged PRs. Round PRs #73
  and #75 to #77 are marked as opened by the retrain workflow under Piranchall's token and
  reviewed and merged by Hussain. Each member writes their own reflection.

**Acceptance**
- The other member follows the README from a clean clone to a running container and a live call
  without help. Every number is traceable to a committed report. Tests pass.

## F9: Rebalance exploration

**Done (#84).** Outcome: the declared rule kept U (unweighted). See "Decisions already taken".

**Do**
- **`src/subgroups.py`:** `is_hyphenated(sld)` and `subgroup_fpr(...)`, moved out of
  `scripts/subgroup_fpr.py`, which then imports them.
- **Training with class weights:** `src.retrain` passes `RETRAIN_CLASS_WEIGHT` to the HGB.
  - Add `RETRAIN_CLASS_WEIGHT = None` to `config.py` (today's behaviour).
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
    - hyphen robustness at k = 1, 2 and 3 (`src.robustness`, same rule, all detected validation
      DGA labels);
    - the six sanity domains;
    - the training DGA share, the base value and the threshold;
    - whether the weights changed the ranking or only the prior (rank correlation, threshold
      shift).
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

## F10: Final release

**Do**
- **Commit this file** as `docs/FINAL_SLICES.md` (the dropped slices and the renumbering).
- **Issues:**
  - rename #65 to "F10: Final release" with this slice as its body;
  - close #82 and the "Rebalance results in the docs" issue as not planned, each with the reason
    from "Decisions already taken".
- **README, documentation fixes from the F9 outcome** (every number from a committed report):
  - "What the rounds showed": the rebalance result. Balanced class weights were tested and
    rejected by the declared rule (hyphenated-benign FPR +0.0028, interval includes 0, instead of
    −0.02); they shifted only the prior (rank correlation 0.997), the threshold moved with it, so
    the extra false alarms come from what the model learned about hyphens.
  - **Retrospective criterion 8**, from `reports/final/subgroup_fpr.json`: a limit of +0.005 on the
    hyphenated-benign FPR would have rejected every promoted round (baseline +0.149, round 1
    +0.043, round 2 +0.020, round 3 +0.007, with the paired interval for each rise and whether it
    is within noise). Criteria 7 and 8 conflict for a robustness change: making the model robust to
    hyphens inherently moves false alarms onto hyphenated domains, so a future gate needs both
    weighed explicitly, as Option A weighed seen F1.
  - "Known limitations and possible improvements": the rebalance item is replaced by its result;
    criterion 8 is added as a possible improvement with the numbers above; no text still calls the
    rebalance round planned.
  - Keep the existing F9 "Rebalance exploration" subsection consistent with the above.
- **`docs/CHANGES_SINCE_PROPOSAL.md`:** the rebalance fix was tested and not adopted, and why.
- **`src.__version__ = "3.0.0"`.**
- **`CONTRIBUTION.md`:** rows for F8 PR 2 (#81), F9 (#84) and this PR; a note that the criterion 8
  and rebalance-docs slices were dropped on 2 Dec, with the reason. Each member's reflection is
  written by that member.
- Clean clone on both laptops: Quick start and the full test suite.
- After this PR merges: tag `v3.0-final` on the merge commit, and confirm:
  - CI is green on the tag;
  - GHCR has `v3.0-final`;
  - the live `/health` `git_sha` equals the tag's commit.

**Manual**
- Upload the `.pptx` to LMS.

**Acceptance**
- No document calls the rebalance round or criterion 8 planned or done. Every number is traceable
  to a committed report. Tests pass.
- The tag's CI is green, and the live service runs the tagged commit.

## F11: Web demo

Added on 2 Dec, after the `v3.0-final` release, for the live demo. The frontend was drafted in the
Claude chat and reviewed by us; it calls the deployed API and changes nothing in it.

**Do**
- `frontend/index.html`: one static page (no build step) that checks a domain through `/explain`
  (verdict, P(dga) against the served threshold, the top five SHAP contributions), runs the hyphen
  trick through `/predict`, shows the model card from the committed reports, the drift block of
  `/stats`, and a list check of up to 25 domains with a CSV download.
- `frontend/vercel.json`: rewrites `/api/*` to `https://dgalert.onrender.com/*`, so the API needs no
  CORS change.
- `frontend/README.md`: what the page shows and how to deploy it.
- `README.md`: one line in the Deployment section linking the live demo and `frontend/README.md`.
- `AI_USAGE.md`: the frontend was drafted in the Claude chat.

**Manual**
- Deploy on Vercel (root directory `frontend`, preset Other, no build command).
- After the merge, tag `v3.1-final` on the merge commit: the merge redeploys Render with a new
  `git_sha`, so the live service no longer runs the `v3.0-final` commit. Confirm CI on the tag, the
  GHCR image and the live `/health` `git_sha`, as in F10.

**Acceptance**
- The deployed page checks a domain, explains it, runs the hyphen trick and shows `/stats` drift.
- The full test suite passes. The tag's CI is green, and the live service runs the tagged commit.

---

## F12: Evidently drift report, drift alert, logging docs

Added on 3 Dec, after F11: a drift report from a standard library next to the PSI, a notification
when the live drift alert is on, and the logging documented in one place. Changes nothing in the
model, the gate or the API.

**Do**
- `requirements-drift.txt` and a separate `.venv-drift` (gitignored): evidently 0.7.23 does not
  import with the API's pandas 3.1, so it stays out of `requirements.txt` and the image.
- `scripts/evidently_drift.py`: `Report([DataDriftPreset()])` on the 15 features of the processed
  splits. Reference: 5,000 train rows. Scenarios: 5,000 `test_seen` rows ("normal") and 2,500
  benign plus 2,500 matsnu, nymaim and simda rows of `test_future` ("new_families"); all with
  `random_state=0`. Writes `reports/drift/evidently_{normal,new_families}.html` and
  `evidently_summary.json`. The frame building imports without evidently and is tested in the main
  environment.
- `.github/workflows/drift-alert.yml` (every 6 hours and `workflow_dispatch`, `issues: write`):
  wake the service, read `/stats`, write the drift numbers to the job summary; if `drift.alert` is
  true, open or comment on the "Drift alert" issue (label `drift-alert`, mentioning both members)
  and fail the run. The decision is `scripts/check_drift_alert.py` (standard library, tested).
- README "Logging and alerts" and "Evidently drift report"; RUNBOOK drift section;
  `CHANGES_SINCE_PROPOSAL.md` item 13; `CONTRIBUTION.md` row; `AI_USAGE.md`.

**Manual**
- After the merge: run `scripts/drift_demo.py` against the live service, dispatch the workflow right
  away, and check that the run is red and the issue is open.
- Tag `v3.2-final` on the merge commit (`v3.0-final` and `v3.1-final` stay where they are).

**Acceptance**
- Evidently flags 0 of 15 features for "normal" and 13 of 15 for "new_families".
- The end-to-end test opens the "Drift alert" issue. The full test suite passes.

---

## F13: Short README and full report

Added on 4 Dec: the README had grown to about 1,600 lines. It becomes a short front page, and the
full text moves to a report with a PDF. Changes nothing in the code, the model or the API.

**Do**
- `docs/REPORT.md`: the former README, titled "DGAlert: Full Project Report", every heading kept
  (relative links gain `../`). One addition: the "Without Docker" commands in its API section.
- `scripts/build_report.py`, `requirements-report.txt`, `make report-pdf`: `docs/DGAlert_Report.pdf`
  through markdown-it-py and headless Chrome or Edge (title page, contents, page numbers, mermaid
  diagrams and the committed charts as pictures). The PDF records the SHA-256 of `docs/REPORT.md`
  (title page, PDF title, `docs/DGAlert_Report.sha256`).
- `README.md` (about 220 lines): summary and live links, project focus, architecture, quick start,
  data, results, monitoring, API, limitations, team. Every number names its committed source.
- Tests: the walkthrough and deployment tests read `docs/REPORT.md`; a new test checks every
  relative link and anchor in `README.md` and `docs/*.md`, the README's Quick start commands
  against the report, and that the PDF was built from the current report.
- `CLAUDE.md`: keep `README.md` and `docs/REPORT.md` accurate, and rebuild the PDF.

**Manual**
- Tag `v3.3-final` on the merge commit (no existing tag moves).

**Acceptance**
- The PDF is under 5 MB, with diagrams and charts as pictures. The full test suite passes.

---

## Known limitations and possible improvements (not done in this phase)

- Scoring the label below a private suffix (only flagged out of scope, since S4).
- Filtering Tranco label noise.
- Hashing `features.py` itself into the feature guard. C2 checks the feature names and the word
  list; a code change still needs a new feature version by convention.
- A hyphenated-benign false-alarm criterion (criterion 8), weighed against hyphen robustness.
- A check for control families outside the current batch, and a floor against M1 or a total drift
  budget across rounds.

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