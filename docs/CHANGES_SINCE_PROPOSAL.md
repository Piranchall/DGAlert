# Changes since the proposal

Quotes are from our Milestone 0 proposal. Each number names the committed file it comes from.

1. **Python 3.13, not 3.11.** The proposal's stack table says "Python 3.11" and
   "Docker (python:3.11-slim base)".
   - **Now:** Python 3.13 locally and in CI; the image is based on `python:3.13.18-slim-trixie`
     (`Dockerfile`).
   - **Why:** we pinned the newest releases when the project started (`requirements.txt`).
     numpy 2.5.4, shap 0.54.1 and scipy 1.18.1 declare `Requires-Python >=3.12`, so Python 3.11
     (the course's listed version) would need older pins, which we have not tested.
2. **A committed sample instead of the full UMUDGA dataset.** The proposal describes UMUDGA as
   "~30M labeled DGA domains across 50 malware families", and `prepare_data.py` as the step that
   "downloads UMUDGA + Tranco".
   - **Now:** a committed sample of 234,000 domains: up to 3,000 per family for the 46 usable
     families (138,000 DGA) plus 96,000 Tranco domains (`data/sample/SAMPLE_INFO.md`).
     `prepare_data` reads `data/sample/` and downloads nothing.
   - **Effect:** every run (local, CI, the retraining workflow) uses the same data.
3. **chrmor/DGA_domains_dataset is not used.** The proposal planned it "for fast local iteration
   and as a sanity-check source". UMUDGA is the only DGA source and Tranco the only benign source.
4. **MLflow uses SQLite stores.** The proposal planned a "local file-backed store, committed to
   repo via mlruns/".
   - **Now:** the M1 runs are a committed, read-only SQLite snapshot (`mlflow.db` + `mlruns/`). The
     retraining rounds are in a second committed store, `mlflow_kaizen/`, to which every real round
     appends its run through a reviewed PR. New local runs go to the gitignored `mlflow_local/`.
   - **Why:** MLflow 3 recommends SQLite for local tracking, and a store that every training run
     rewrites does not belong in git (review finding B2).
5. **Models are `.joblib`, not `.pkl`.** The proposal names "models/model_<timestamp>.pkl". The
   production pointer also records the file's SHA-256, and the loader checks it.
6. **`/stats` instead of `/metrics`.** The proposal's `/metrics` was to report "request count,
   average latency, and the rolling distribution of predictions".
   - **Now:** `GET /stats` returns request counts, latency and the prediction counts per label since
     the service started, cumulative rather than rolling, as JSON.
   - **Why:** the course document's Milestone 2 video instructions use `/stats`, so the endpoint
     follows the course's wording.
   - **Since F5:** `/stats` also keeps a rolling window of the last 500 in-scope predictions for
     the drift signal (item 13).
7. **`/explain` is a separate call.** The proposal said it "accompanies every /predict call".
   `/explain` is its own endpoint (the same prediction plus the SHAP contributions), and
   `/predict` returns the prediction only.
8. **No fresh Tranco sample per retraining round.** The proposal's workflow "pulls a refreshed
   Tranco benign sample" each round.
   - **Now:** every round uses the same Tranco list (`746WX`).
   - **Why:** the gate compares champion and challenger on a frozen evaluation set, and a round must
     be reproducible. With a new benign sample each round, the training data would change in two
     ways at once (a change in the false-positive rate could not be traced to the new families),
     and new benign rows could overlap the frozen evaluation set.
9. **The promotion gate was redesigned.** The proposal promotes "only if F1 on the frozen test set
   strictly improves and the sanity-test suite passes".
   - **Now:** six criteria ([Promotion gate](../README.md#promotion-gate-milestone-2)): recall on
     the new families, F1 on the seen families, false-positive rate, recall on earlier phased-in
     families, the sanity domains and the frozen hash. Both models are scored on the same rows,
     instead of comparing stored numbers. A seventh criterion, hyphen robustness, was added in the
     final phase (F3), with a one-time robustness baseline round.
   - **Why: round 1 shows the old rule would have promoted a worse model**
     (`reports/retrain/round_1_rejected.json`, Actions run 45668715690):
     - F1 on the frozen set rose from 0.8870 to 0.8952 (0.887023 → 0.895207), and the sanity
       domains passed 6/6, so the proposal's rule would have promoted the matsnu model.
     - Its false-positive rate rose from 0.1066 to 0.1235 (0.106613 → 0.123485). On mostly-benign
       real traffic that means many more false alarms.
     - The new gate rejected it on exactly that criterion.
10. **Retraining is manual, with a weekly dry run, and goes through a reviewed PR.** The proposal's
    workflow "runs on a schedule and on manual trigger", and "Promotion rebuilds and pushes a new
    Docker image tag; Render auto-deploys on the new image".
    - **Now:** real rounds start only from a manual run on `main`; the weekly scheduled run is
      always a dry run.
    - **Every real round opens a pull request** for the other member to review: a promotion (model
      plus records), whose merge builds, tests and deploys the new image through the normal CI
      pipeline, or a record-only PR for a rejection (round report and MLflow run).
    - **Why:** a model change goes through the same review and checks as a code change, and it can
      be reverted like one ([RUNBOOK.md](../RUNBOOK.md#roll-back-a-model)).
11. **Retraining uses HistGradientBoosting.** The proposal's classifier is "a scikit-learn
    gradient-boosted tree model".
    - **Now:** the retraining loop fits `HistGradientBoostingClassifier`, also gradient-boosted
      trees, with fixed parameters chosen once on the validation split.
    - **Why:** the chosen parameters fit in 10.7 s (`reports/retrain/hgb_param_search.json`),
      against 261.3 s for the final refit of the M1 `GradientBoostingClassifier`
      (`reports/m1_results.json`, review finding B6).
12. **CI does more than "runs on every push to main".** It also runs on every pull request and on
    `v*` tags, publishes the image to GHCR as `sha-<short sha>`, and a `deploy` job ships that exact
    image to Render ([CI](../README.md#ci), [Deployment](../README.md#deployment)).
13. **Evidently (listed as optional) is used offline only.** Drift is measured through per-family
    recall and ROC-AUC on the frozen evaluation set, and in `/stats` by a population stability index
    of live predictions against each model's reference (final phase, F5).
    - **Since F12:** an Evidently `DataDriftPreset` report compares the 15 features of two
      scenarios with the training data (`scripts/evidently_drift.py`, `reports/drift/`), next to the
      PSI. It runs in its own environment (`requirements-drift.txt`): evidently 0.7.23 does not
      import with the API's pandas 3.1, so it is not in the API image.
    - **Alerts:** a scheduled workflow opens a "Drift alert" issue when the `/stats` alert is on.
14. **The UMUDGA citation.** The proposal names "an accompanying paper in Computers & Security".
    The dataset itself is described in *Data in Brief* 30 (2020), 105400, which is the reference
    we use everywhere ([Citations](../README.md#citations)).
15. **Reviews.** The proposal's mitigation says "Both members review every PR". What the records
    show is in [CONTRIBUTION.md](../CONTRIBUTION.md).
16. **The gate changed again in the final phase (Option A).** Milestone 2's gate let seen F1 drop by
    at most 0.01, and it had no robustness check, while one inserted hyphen hid every DGA domain the
    M1 model detected.
    - **Now:**
      - **A seventh criterion for every round:** of the challenger's detected seen-family DGA domains
        (a sample of 2,000), at least 0.90 must still be detected after inserting 1, 2 and 3
        hyphens.
      - **A one-time `robustness_baseline` round:** it adds no families, requires the champion to
        fail that criterion and the challenger to pass it, and allows a seen-F1 drop of up to 0.02.
        It is refused once the champion passes.
      - **The challenger's threshold** is chosen on validation for a 0.10 false-positive rate.
      - **The features are the hyphen-safe `v2`.**
      - **All were fixed in merged PRs before the real rounds** (pre-registration).
    - **Why:** every fix for hyphen evasion costs seen F1, so the 0.01 limit alone would have rejected
      all of them. Threshold tuning alone is not enough: v1 + matsnu at a tuned threshold (0.5717)
      passes all six Milestone 2 criteria but still detects only 0.0080 after one hyphen
      (`reports/final/subgroup_fpr.json`).
    - **Evidence:** the baseline round (`reports/retrain/baseline_run46674015899.json`) paid −0.0137
      seen F1 (0.889092 → 0.875389). It raised robustness from 0.0 to 1.0 at k = 1, 2 and 3, and
      lowered the false-positive rate from 0.1066 to 0.0916.
    - **What it cost:** after round 3 the served model flags 21.9% of hyphenated benign domains
      (M1: 0.0%), and its seen F1 is 0.8653 (M1: 0.8891). The README's "What the rounds showed"
      lists these, and "Known limitations and possible improvements" the fixes.
17. **A rebalance fix was tested and not adopted.** After the rounds, false alarms on hyphenated
    benign domains had risen from 0.0% (M1) to 21.9% (round 3) (`reports/final/subgroup_fpr.json`).
    - **Tested (F9):** balanced class weights, against the class-balance drift that phase-in rounds
      cause, on validation and held-out halves of the phase-in pool (never the frozen set), with a
      rule declared before the run (`reports/explore/rebalance_options.json`).
    - **Why not adopted:** the hyphenated-benign FPR changed by +0.0028 (the interval includes 0)
      instead of falling by at least 0.02. The weights shifted only the prior (rank correlation of
      P(dga) 0.997), and the threshold, re-chosen for the same false-positive rate, moved with it.
    - **Also dropped:** an eighth gate criterion limiting that FPR's rise to +0.005. In retrospect it
      would have rejected every promoted round; it conflicts with the robustness criterion by
      design and would need to be weighed against it, as Option A weighed seen F1.
