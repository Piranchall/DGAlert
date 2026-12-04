# DGAlert: Full Project Report

**Flags malware-generated domain names (DGA) from the domain string alone, served as a FastAPI service.**

DGAlert classifies a domain such as `moiqidfvjjhjmndqp.in` as `benign` or `dga` (made by a malware
Domain Generation Algorithm) from 15 lexical features of its second-level label, and explains each
decision with SHAP. MLOps course project (BS CS, IBA, Fall 2026):

- **Milestone 1** (`v1.0-milestone1`): the model and the API.
- **Milestone 2:** Docker, CI, deployment to Render, `/stats` monitoring, and a retraining loop with
  a promotion gate (KaizenML) for new malware families.
- **Final phase:** hyphen-safe features, a tuned threshold, drift signals, and four retraining
  rounds; the served model is `20261201_171838` (`v2`, threshold 0.621).

Live service: **https://dgalert.onrender.com** (docs at `/docs`).

## Contents

1. [Project Focus](#project-focus)
2. [Architecture](#architecture)
3. [Quick start](#quick-start)
4. [Data](#data)
5. [Results](#results)
6. [Explainability and the drift story](#explainability-and-the-drift-story)
7. [API](#api)
8. [Logging and alerts](#logging-and-alerts)
9. [Evidently drift report](#evidently-drift-report)
10. [Docker](#docker)
11. [Deployment](#deployment)
12. [Known limitations and possible improvements](#known-limitations-and-possible-improvements)
13. [Tests](#tests)
14. [Citations](#citations)

## Project Focus

**KaizenML: automated retraining against drift.** New DGA families keep appearing, so the model is
retrained in rounds, and a retrained model replaces production only if a promotion gate accepts it.
The second focus is **explainability**: SHAP in `/explain` is how the main drift was found (matsnu).

**Why it fits.** 14 of the 46 usable UMUDGA families are held out as "future" malware (no live DGA
feed is freely available). The M1 model missed several: recall on `test_future` is 0.0494
for `matsnu`, 0.2107 for `nymaim` and 0.4315 for `simda`, against 0.8853 on its training families
(`test_seen`).

**What is built:**
- a frozen evaluation set with a committed hash ([Retraining data](#retraining-data-milestone-2));
- a promotion gate that scores the production model (champion) and the retrained one (challenger)
  on the same rows: six criteria in Milestone 2, seven since hyphen robustness was added
  ([Promotion gate](#promotion-gate-milestone-2));
- a retraining loop in GitHub Actions that opens a reviewed PR for every real round
  ([Retraining loop](#retraining-loop-milestone-2));
- hyphen-safe features (`v2`), a threshold chosen on validation for a 0.10 false-positive rate, and
  drift signals in `/stats`.

**Milestone 2's round 1 (matsnu, 26 Nov, Actions run 45668715690) was rejected:** its
false-positive rate rose from 0.1066 to 0.1235 (limit +0.005), because the model learned
"hyphen + English words = DGA" ([`round_1_rejected.md`](../reports/retrain/round_1_rejected.md),
[Changes since the proposal](CHANGES_SINCE_PROPOSAL.md)).

**Option A (final phase).** Every fix for hyphen evasion costs seen F1, so the M2 gate (seen F1 may
drop by at most 0.01) would have rejected all of them. A seventh criterion (hyphen robustness) and a
one-time **robustness baseline** round, allowed to lose up to 0.02 seen F1, were added and fixed
before any real round. The baseline round paid **−0.0137 seen F1** (0.8891 → 0.8754). In return,
the share of detected DGA domains still detected after inserting 1, 2 and 3 hyphens went from
**0.0000 to 1.0000** at each k, and the false-positive rate fell from 0.1066 to 0.0916
([`baseline_run46674015899.md`](../reports/retrain/baseline_run46674015899.md)). Then batches 1 to 3
were phased in, all promoted.

**Demo:** Actions → "Retrain" → Run workflow on `main` (*kind* and *dry_run*); the run summary shows
the gate report. For the drift signal, see [`GET /stats`](#get-stats): the served model has an
out-of-sample drift reference since the baseline round.

### Final-phase rounds: results

From [`reports/retrain/summary.md`](../reports/retrain/summary.md) (frozen eval set; every real round's
challenger, the rejected 26 Nov attempt included). *In production after* shows which model went
live.

| # | Round | Kind | Decision | Seen F1 | FPR | New-family recall | Still detected 1 / 2 / 3 hyphens | Threshold | Features | In production after |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | round 1 (matsnu), 26 Nov, rejected | `phase_in` | REJECT (false_positive_rate) | 0.8850 | 0.1235 | 0.8727 | n/a (not measured then) | 0.5 | `v1` | `20261105_062411` |
| 2 | robustness baseline, 1 Dec | `robustness_baseline` | PROMOTE | 0.8754 | 0.0916 | n/a | 1.0000 / 1.0000 / 1.0000 | 0.559 | `v2` | `20261201_150226` |
| 3 | round 1 (matsnu), 1 Dec | `phase_in` | PROMOTE | 0.8718 | 0.0926 | 0.6757 | 1.0000 / 1.0000 / 1.0000 | 0.58945 | `v2` | `20261201_163259` |
| 4 | round 2 (nymaim, simda), 1 Dec | `phase_in` | PROMOTE | 0.8664 | 0.0949 | 0.6078 | 1.0000 / 1.0000 / 1.0000 | 0.622 | `v2` | `20261201_165628` |
| 5 | round 3 (dyre, shiotob), 1 Dec | `phase_in` | PROMOTE | 0.8653 | 0.0970 | 0.9872 | 1.0000 / 1.0000 / 1.0000 | 0.621 | `v2` | `20261201_171838` |

Recall per held-out family (M1 is `20261105_062411`; #n is round n's challenger, `*` marks the
rejected one; the other control families are in `summary.md`):

| Family | Group | Phased in by | M1 | #1* | #2 | #3 | #4 | #5 |
|---|---|---|---|---|---|---|---|---|
| matsnu | phase_in | round 1 (matsnu), 1 Dec | 0.0560 | 0.8727 | 0.1935 | 0.6757 | 0.8014 | 0.7997 |
| nymaim | phase_in | round 2 (nymaim, simda), 1 Dec | 0.2053 | 0.5189 | 0.2069 | 0.3235 | 0.4943 | 0.4795 |
| simda | phase_in | round 2 (nymaim, simda), 1 Dec | 0.4288 | 0.4411 | 0.4007 | 0.3849 | 0.7294 | 0.7223 |
| dyre | phase_in | round 3 (dyre, shiotob), 1 Dec | 0.6446 | 0.4604 | 0.4653 | 0.4330 | 0.4394 | 1.0000 |
| shiotob | phase_in | round 3 (dyre, shiotob), 1 Dec | 0.7238 | 0.6952 | 0.6873 | 0.6762 | 0.6746 | 0.9746 |
| banjori | control |  | 1.0000 | 0.9920 | 0.9952 | 0.9486 | 0.9181 | 0.9021 |
| **control families (pooled)** | control | | 0.9957 | 0.9945 | 0.9909 | 0.9847 | 0.9797 | 0.9782 |

From M1 to round 3, recall on all five phased-in families rose, and the nine control families,
never phased in, went from 0.9957 to 0.9782 pooled; banjori, the largest change among them, went
from 1.0000 to 0.9021.

![Recall per held-out family across retraining rounds](../reports/retrain/summary.svg)

After a new round merges, regenerate the summary with `python -m scripts.rounds_summary` (the
round PRs do not do it).

### What the rounds showed

Every round passed its own gate. Read together, the reports show costs the gate cannot see.
Numbers are from [`summary.json`](../reports/retrain/summary.json), the round reports and
[`reports/final/subgroup_fpr.json`](../reports/final/subgroup_fpr.md) (descriptive, written after the
rounds; not gate decisions).

- **Cumulative drift.**
  - Each round stayed within its limits: seen F1 fell by 0.0036, 0.0054 and 0.0010 per round, and
    the false-positive rate rose by 0.0009, 0.0024 and 0.0021.
  - Added up, seen F1 went from 0.8891 (M1) to 0.8653, and the false-positive rate rose again from
    0.0916 (baseline) to 0.0970.
  - The gate only compares with the current champion, so it cannot see the total.
- **Class balance moves the threshold.**
  - Phase-in rounds add only DGA rows, so training goes from 0.4989 DGA (baseline) to 0.5389
    (round 3).
  - The model's base value rises from −0.1766 to +0.4460 log-odds, and the threshold chosen for a
    0.10 validation FPR rises with it, from 0.559 to 0.621.
  - `wedding-muscle.com` (a matsnu domain from the phase-in pool) under each model, from `/explain`:

    | Model | Threshold | P(dga) | Label | Base value | `hyphen_count` |
    |---|---|---|---|---|---|
    | baseline | 0.559 | 0.5309 | benign | −0.1766 | +0.0000 |
    | round 1 (matsnu) | 0.58945 | 0.5656 | benign | −0.1448 | +0.1610 |
    | round 2 (nymaim, simda) | 0.622 | 0.6327 | **dga** | +0.1927 | +0.2633 |
    | round 3 (dyre, shiotob) | 0.621 | 0.6635 | **dga** | +0.4460 | +0.2713 |

    The table shows the base-value shift; the false-alarm cost is measured on Tranco rows, e.g.
    ultimate-guitar.com (Tranco rank 1,170, P(dga) 0.7169 under the served model).

- **False alarms moved onto hyphenated sites.**
  - On the frozen set's 1,803 hyphenated benign domains, M1 flagged 0.0%. The baseline flags 14.9%
    and round 3 21.9%.
  - On the other 17,341 benign domains, the rate fell from 11.8% (M1) to 8.4% (round 3).
  - Hyphen robustness made a hyphen unable to look benign, so the cost falls on legitimate
    hyphenated domains. The single overall false-positive criterion saw only the improvement.
- **Control families.**
  - The nine families never phased in went from 0.9957 to 0.9782 pooled recall, and banjori from
    1.0000 to 0.9021.
  - The matsnu round alone lowered banjori (0.9952 → 0.9486) and dyre (0.4653 → 0.4330).
  - The gate has no check for families outside the batch.
- **Mild forgetting.** In round 3, recall on the families phased in earlier (matsnu, nymaim, simda)
  fell by 0.0079, from 0.6723 to 0.6644. That is within the 0.02 limit.
- **Threshold tuning alone was not enough.**
  - Reproduced: v1 features + matsnu, at a threshold of 0.5717 chosen for the target FPR. It
    **passes all six Milestone 2 criteria** (FPR 0.0944, matsnu 0.7487), but still detects only
    0.0080 / 0.0005 / 0.0000 after 1 / 2 / 3 hyphens.
  - The same family, two outcomes:

    | matsnu round | 26 Nov (rejected) | 1 Dec (promoted) |
    |---|---|---|
    | features, threshold | `v1`, 0.5 | `v2`, 0.58945 |
    | false-positive rate | 0.1235 | 0.0926 |
    | matsnu recall | 0.8727 | 0.6757 |
    | seen F1 | 0.8850 | 0.8718 |
    | still detected after 1 / 2 / 3 hyphens | not measured (≈0, see above) | 1.0 / 1.0 / 1.0 |
- **Class weights do not fix the hyphenated false alarms** (tested in F9, not adopted).
  - Balanced class weights were rejected by the declared rule: the hyphenated-benign FPR changed by
    +0.0028 [-0.0083, +0.0138] (the interval includes 0), instead of falling by at least 0.02.
  - They shifted only the prior (rank correlation of P(dga) 0.997), and the threshold, re-chosen
    for the same 0.10 FPR, moved with it.
  - So the extra false alarms come from what the model learned about hyphens, not from the class
    balance ([Rebalance exploration](#rebalance-exploration-f9)).
- **A hyphenated-benign criterion (criterion 8) in retrospect.** Suppose the gate had limited the
  rise of the hyphenated-benign FPR to +0.005 over the champion's (1803 frozen-set rows,
  each model at its own threshold, paired 95% intervals from
  [`subgroup_fpr.md`](../reports/final/subgroup_fpr.md)). It would have rejected every promoted
  round:

    | Round | Hyphenated-benign FPR | Rise | Within noise? | Rise at most +0.005? |
    |---|---|---|---|---|
    | robustness baseline | 0.0000 → 0.1492 | +0.1492 [+0.1331, +0.1653] | no | **fail** |
    | round 1 (matsnu) | 0.1492 → 0.1919 | +0.0427 [+0.0311, +0.0549] | no | **fail** |
    | round 2 (nymaim, simda) | 0.1919 → 0.2119 | +0.0200 [+0.0078, +0.0316] | no | **fail** |
    | round 3 (dyre, shiotob) | 0.2119 → 0.2191 | +0.0072 [-0.0006, +0.0150] | yes | **fail** |

  - Round 3's rise is within noise, yet a point limit would still have failed it.
  - **Criteria 7 and 8 conflict for a robustness change:** making the model robust to hyphens moves
    false alarms onto hyphenated domains by design. A future gate has to weigh the two explicitly,
    as Option A weighed seen F1. The criterion was not adopted
    ([Known limitations and possible improvements](#known-limitations-and-possible-improvements)).

### Rebalance exploration (F9)

Balanced class weights were tested against the class-balance drift **before any round**, on data the
gate never sees: training on `train_fit` plus half of each phased-in family's pool rows, measured
on validation and on the other halves. The rule was declared in `docs/FINAL_SLICES.md` before the
run.

```powershell
venv\Scripts\python -m scripts.explore_rebalance   # about 1 min; MLflow experiment dgalert-final-explore
```

**Outcome: keep U (unweighted).** W (balanced) against U, from
[`reports/explore/rebalance_options.md`](../reports/explore/rebalance_options.md):

| Measure (validation) | U | W | W - U |
|---|---|---|---|
| FPR, hyphenated benign (722 rows) | 0.1870 | 0.1898 | +0.0028 [-0.0083, +0.0138] |
| FPR, other benign (6860 rows) | 0.0908 | 0.0905 | -0.0003 [-0.0031, +0.0026] |
| threshold | 0.5909 | 0.5719 | -0.019 |
| base value (log-odds) | 0.2372 | 0.2040 | -0.0332 |

- **Rule condition 1 fails:** the hyphenated-benign FPR had to fall by at least 0.02; it changed by
  +0.0028, within noise. The other four conditions pass.
- **The weights changed the prior, not the ranking.**
  - P(dga) under U and W has a rank correlation of 0.997351, ROC-AUC is 0.955797 against
    0.955663, and 1.7% of validation labels change.
  - The base value fell by 0.033, and the threshold, re-chosen for the same 0.10 validation FPR,
    fell by 0.019 with it, so the shift cancels out.
- **Consequence:** no rebalance round was run, and no criterion 8 was added to the gate (both
  dropped on 2 Dec, `docs/FINAL_SLICES.md`).

What each of these costs would need is in
[Known limitations and possible improvements](#known-limitations-and-possible-improvements).

## Architecture

```mermaid
flowchart LR
    U["UMUDGA raw lists<br/>data/raw/umudga"] --> MS["scripts/make_sample.py"]
    T["Tranco top-1M (746WX)<br/>data/raw/tranco"] --> MS
    MS --> S[("data/sample/<br/>committed")]
    S --> P["src/prepare_data.py<br/>validate + features + grouped split"]
    P --> TR[("train.parquet")]
    P --> TS[("test_seen.parquet")]
    P --> TF[("test_future.parquet")]
    TR --> TN["src/train.py<br/>logreg · rf · gb (grid search)"]
    TS --> TN
    TF --> TN
    TN <--> ML[("MLflow local store<br/>mlflow_local/ (gitignored)")]
    M1[("M1 snapshot<br/>mlflow.db + mlruns/<br/>committed, read-only")] -. "copy (src.m1_snapshot)" .-> RP["src/report.py"]
    RP --> R[("reports/")]
    TN --> M["models/model_&lt;version&gt;.joblib<br/>+ models/latest.json<br/>(local candidate, gitignored)"]
    PR[("models/production/<br/>model + latest.json<br/>committed")] --> API["src/app.py (FastAPI)<br/>/predict · /explain · /health · /stats"]
    M -. "MODEL_POINTER=models/latest.json" .-> API
```

Milestone 2 adds the delivery pipeline and the retraining loop:

```mermaid
flowchart LR
    subgraph CI["GitHub Actions: ci.yml"]
        L["lint"] --> B["build + smoke test"]
        TE["test"] --> B
        B --> D["deploy.yml"]
    end
    MAIN["merge to main"] --> CI
    B -- "sha-&lt;short&gt;" --> G[("GHCR<br/>ghcr.io/piranchall/dgalert")]
    D -- "deploy hook + imgURL" --> R["Render<br/>dgalert.onrender.com"]
    G --> R
    subgraph RT["GitHub Actions: retrain.yml (manual; weekly dry run)"]
        PD["prepare_data +<br/>prepare_retrain"] --> RR["src/retrain.py<br/>next batch, fit hgb"]
        RR --> GT{"src/gate.py<br/>7 criteria on the<br/>frozen eval set"}
    end
    GT -- "promote" --> RPR["PR: retrain: round &lt;n&gt;<br/>(reviewed by the other member)"]
    GT -- "reject" --> REP["gate report +<br/>MLflow artifact"]
    RPR --> MAIN
```

- **Features** (`src/features.py`, shared by training, the API and the explainer) use only the
  second-level label (`mail.google.co.uk` → `google`, via `tldextract`). N-gram and dictionary
  features come from a fixed word list in `data/reference/`, never from training data.
- **The served model** is `models/production/`; `latest.json` records its SHA-256, which the loader
  checks (a mismatch gives 503).
- **Each model carries how it is scored:** `feature_version` (a set in `src.features.FEATURE_SETS`;
  `v1` is the 15 features), `threshold`, and `wordlist_sha256`. The API, the gate, the explainer
  and the reports score every model with its own values, and the loader refuses a model whose
  feature set or word list does not match this code. A pointer without them is read as `v1` / 0.5.
- **The M1 MLflow store** (`mlflow.db`, `mlruns/`) is committed and read-only; new runs go to the
  gitignored `mlflow_local/`.

## Quick start

Every command shown in the Milestone 2 video, in order. Needs git and Docker; steps 4 and 7 also
need the GitHub CLI (`gh`).

### 1. Clean start

```powershell
git clone https://github.com/Piranchall/DGAlert.git
cd DGAlert
docker build --build-arg GIT_SHA=$(git rev-parse --short HEAD) -t dgalert:local .
docker run --rm -d -p 8000:8000 --name dgalert dgalert:local
do { Start-Sleep 2; $s = docker inspect -f '{{.State.Health.Status}}' dgalert; $s } while ($s -eq 'starting')
Start-Process http://127.0.0.1:8000/docs
curl.exe http://127.0.0.1:8000/health
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{\"domain\": \"moiqidfvjjhjmndqp.in\"}'
```

```bash
git clone https://github.com/Piranchall/DGAlert.git
cd DGAlert
docker build --build-arg GIT_SHA=$(git rev-parse --short HEAD) -t dgalert:local .
docker run --rm -d -p 8000:8000 --name dgalert dgalert:local
while s=$(docker inspect -f '{{.State.Health.Status}}' dgalert); echo "$s"; [ "$s" = starting ]; do sleep 2; done
open http://127.0.0.1:8000/docs      # Linux: xdg-open http://127.0.0.1:8000/docs
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"domain": "moiqidfvjjhjmndqp.in"}'
```

`/health` shows `"status": "healthy"` with the built commit as `git_sha`; `/predict` returns
`"label": "dga"`. PowerShell 5.1 needs `curl.exe` (plain `curl` is `Invoke-WebRequest`) and escaped
JSON quotes; PowerShell 7.3+ takes the bash form of the body.

### 2. Docker health

```powershell
docker ps --filter name=dgalert
```

```bash
docker ps --filter name=dgalert
```

STATUS shows `(healthy)`.

### 3. Monitoring

```powershell
1..3 | % { curl.exe -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{\"domain\": \"moiqidfvjjhjmndqp.in\"}' }
curl.exe -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{\"domain\": \"google.com\"}'
curl.exe -s http://127.0.0.1:8000/stats
```

```bash
for i in 1 2 3; do curl -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"domain": "moiqidfvjjhjmndqp.in"}'; echo; done
curl -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"domain": "google.com"}'; echo
curl -s http://127.0.0.1:8000/stats; echo
```

Read in `/stats` (the counts include step 1's `/predict` call):

- `requests.by_endpoint["POST /predict"]`: `count` 5 and `avg_latency_ms`.
- `predictions.by_label`: `dga` 4, `benign` 1; `predictions.count` 5.
- `predictions.by_endpoint`: `"POST /predict"` 5, `"POST /explain"` 0 (`/explain` predictions are
  counted too).
- `requests.total` also counts the Docker health checks (see [`GET /stats`](#get-stats)).

### 4. CI

Runs: the repository's **Actions** tab (https://github.com/Piranchall/DGAlert/actions), workflow
"CI".

The failing-test demo **needs push access to this repository**: anyone else runs it in their own
fork with Actions enabled. The pull request is a draft, is closed with its branch deleted, and is
**never merged**.

```powershell
git switch main; git pull --ff-only
git switch -c demo/failing-test
py -3 -c "open('tests/test_demo_failure.py', 'w', newline='\n').write('def test_deliberately_fails() -> None:\n    assert 1 + 1 == 3  # deliberate failure for the CI demo\n')"
git add tests/test_demo_failure.py
git commit -m "test: deliberately failing test for the CI demo (do not merge)"
git push -u origin demo/failing-test
$pr = gh pr create --draft --base main --title "DEMO: failing test (do not merge)" --body "Shows CI turning red on a failing test. Closed without merging."
gh pr checks $pr --watch      # lint passes, test fails, build is skipped
git switch main
gh pr close $pr --delete-branch --comment "Demo only: closed without merging."
```

```bash
git switch main; git pull --ff-only
git switch -c demo/failing-test
python3 -c "open('tests/test_demo_failure.py', 'w', newline='\n').write('def test_deliberately_fails() -> None:\n    assert 1 + 1 == 3  # deliberate failure for the CI demo\n')"
git add tests/test_demo_failure.py
git commit -m "test: deliberately failing test for the CI demo (do not merge)"
git push -u origin demo/failing-test
pr=$(gh pr create --draft --base main --title "DEMO: failing test (do not merge)" --body "Shows CI turning red on a failing test. Closed without merging.")
gh pr checks "$pr" --watch      # lint passes, test fails, build is skipped
git switch main
gh pr close "$pr" --delete-branch --comment "Demo only: closed without merging."
```

### 5. Deployment

```powershell
curl.exe https://dgalert.onrender.com/health
curl.exe -X POST https://dgalert.onrender.com/predict -H "Content-Type: application/json" -d '{\"domain\": \"moiqidfvjjhjmndqp.in\"}'
curl.exe -X POST https://dgalert.onrender.com/explain -H "Content-Type: application/json" -d '{\"domain\": \"wedding-muscle.com\"}'
curl.exe https://dgalert.onrender.com/stats
git rev-parse --short=7 origin/main
```

```bash
curl https://dgalert.onrender.com/health
curl -X POST https://dgalert.onrender.com/predict -H "Content-Type: application/json" -d '{"domain": "moiqidfvjjhjmndqp.in"}'
curl -X POST https://dgalert.onrender.com/explain -H "Content-Type: application/json" -d '{"domain": "wedding-muscle.com"}'
curl https://dgalert.onrender.com/stats
git rev-parse --short=7 origin/main
```

- **`git_sha` in `/health`** equals the `git rev-parse` output.
- **Right after a merge** it can be one commit behind `origin/main` for a few minutes, until the
  deploy job finishes.
- **The first call** after the service has been idle can take up to about a minute.

### 6. Rollback

See [RUNBOOK.md](../RUNBOOK.md): rollback and roll-forward with
`gh workflow run deploy.yml -f tag=sha-<short sha>`.

### 7. Retraining

- **Gate summary of round 1** (rejected): the summary of run
  https://github.com/Piranchall/DGAlert/actions/runs/45668715690.
- **The final-phase rounds:** their gate summaries are in
  [`reports/retrain/`](../reports/retrain/) (`baseline_*.md`, `round_*_run*.md`).
- **A dry run** (needs write access; `models/production/` is not changed). Every batch is now phased
  in, so its job log ends with "Every batch is phased in … nothing to retrain":

```powershell
gh workflow run retrain.yml -f dry_run=true
```

```bash
gh workflow run retrain.yml -f dry_run=true
```

### 8. Cleanup

```powershell
docker rm -f dgalert
```

```bash
docker rm -f dgalert
```

## Data

### Sources

- **DGA:** UMUDGA ([Citations](#citations)), `<family>/list/10000.txt` per family.
- **Benign:** Tranco top-1M list [`746WX`](https://tranco-list.eu/list/746WX/1000000) (a 30-day
  average of several rankings, hard to manipulate).

`scripts/make_sample.py` builds the committed `data/sample/` from the raw files in `data/raw/`
(gitignored). `data/sample/SAMPLE_INFO.md` records every parameter, the Tranco SHA-256 and all drop
counts.

### Sample

| | Rows |
|---|---|
| Domains per UMUDGA family | up to 3000 (seed 42) |
| DGA rows, training families | 96000 |
| DGA rows, held-out families | 42000 |
| DGA rows, total | 138000 |
| Benign rows (Tranco) | 96000 |

- **Benign rows come evenly from Tranco's ten 100k-rank bands** (9600 per band), not the top N,
  because a resolver sees the whole long tail. Train is about 50/50.
- **Cleaning dropped** 6 `_wildcard_` rows, 1447 punycode (`xn--`) domains, 11 bare public suffixes
  and 10 domains found in both Tranco and a DGA list.

### Excluded and held-out families

- **Excluded:** `corebot`, `symmi`, `kraken_v1`, `kraken_v2` (the generated string sits in a
  dynamic-DNS subdomain the features never see) and `legit` (UMUDGA's benign list, overlapping
  Tranco).
- **Held out (simulated future malware):** `matsnu`, `nymaim`, `banjori`, `sisron`, `simda`, `dyre`,
  `padcrypt`, `shiotob`, `necurs`, `qakbot`, `tinba`, `murofet_v1`, `murofet_v2`, `murofet_v3`.
  These are 14 of the 46 usable families (about 30%): word-based, pronounceable and
  random-character families, never in M1 training.

### Split

`src/prepare_data.py` splits training families + benign 80/20 with `GroupShuffleSplit` **grouped by
second-level label** (seed 42). `test_future` is the held-out DGA rows plus the benign rows of
`test_seen` (3 held-out rows whose label occurs in train are dropped).

| Split | Rows | Benign | DGA | Benign fraction |
|---|---|---|---|---|
| train | 153627 | 76856 | 76771 | 0.5003 |
| test_seen | 38373 | 19144 | 19229 | 0.4989 |
| test_future | 61141 | 19144 | 41997 | 0.3131 |

Labels shared between train and `test_seen`: **0**. Between train and `test_future`: **0**
(`data/processed/split_report.json`).

### Retraining data (Milestone 2)

`src/prepare_retrain.py` (run after `prepare_data`) derives the retraining data from the three
splits, without changing them:

| Part | Rows | What it is |
|---|---|---|
| `train_fit` | 138248 | train minus validation: what retraining fits on (plus phased-in rows) |
| `validation` | 15379 | about 10% of train, for choosing hyperparameters |
| `phase_in_pool` | 33570 | about 80% of each held-out family, added one batch per round |
| `eval_frozen` | 46800 | `test_seen` (38373) + about 20% of each held-out family (8427): every candidate is scored on it |

- **Selection by label hash:** a label goes to the frozen slice (validation) when
  `sha256("<salt>:<label>")`, read as a fraction, is below 0.2 (0.1); salts `frozen-eval` and
  `validation`. Actual shares: 19.0% to 21.0% per held-out family, 9.1% to 11.4% per training family.
- **No leakage:** no label is shared between parts; the script stops if one is.
- **Frozen hash:** `reports/eval_frozen.json` commits the set's SHA-256 (`78f48f6b…`) and rows per
  family. The gate refuses any other set.
- **Phase-in batches** (`config.PHASE_IN_BATCHES`), worst M1 gb recall first:

| Batch | Families | M1 gb recall (`test_future`) | Pool rows | Frozen eval rows |
|---|---|---|---|---|
| 1 | matsnu | 0.049 | 2409 | 589 |
| 2 | nymaim, simda | 0.211, 0.432 | 2391, 2430 | 609, 569 |
| 3 | dyre, shiotob | 0.646, 0.740 | 2381, 2370 | 619, 630 |
| never (control) | banjori, sisron, padcrypt, necurs, qakbot, tinba, murofet_v1, murofet_v2, murofet_v3 | 0.98 to 1.00 | 21589 | 5411 |

The control families are already caught, and keeping them unseen still measures families never
trained on.

### Promotion gate (Milestone 2)

`src/gate.py` scores the champion and the challenger on the same frozen rows; it never compares
stored numbers. The challenger is promoted only if all seven criteria hold (thresholds in
`src/config.py`, boundaries inclusive):

| # | Criterion | Measured on | Rule |
|---|---|---|---|
| 1 | frozen eval hash | the whole frozen eval set | equals `sha256` in `reports/eval_frozen.json` |
| 2 | new-family recall | DGA rows of the families added this round, pooled | rises by at least 0.02 |
| 3 | seen F1 | the `test_seen` rows (training families + benign) | drops by at most 0.01 |
| 4 | false-positive rate | benign rows flagged as dga | rises by at most 0.005 |
| 5 | earlier-family recall | DGA rows of families phased in during earlier rounds, pooled | drops by at most 0.02; passes when there are none (round 1) |
| 6 | sanity domains | `config.SANITY_DOMAINS` (the same list as the sanity tests) | all classified correctly |
| 7 | hyphen robustness | a seeded sample of 2,000 seen-family DGA rows the challenger detects | at least 0.90 still detected after inserting 1, 2 and 3 hyphens, each |

- **Criterion 5 was added beyond the plan's five:** earlier families are not among the seen-F1
  rows, so losing a ~600-row family would otherwise barely show.
- **Criterion 7 (final phase, every round)** uses `src/robustness.py` and the insertion rule of
  `src/hyphens.py`: k hyphens at random interior positions, never first, last or next to another
  hyphen. Labels with no room for k hyphens are left out of the count and reported as skipped. The
  champion is measured the same way on its own detected rows and reported alongside.
  - **Why seen F1 cannot measure it:** no DGA label in the frozen eval set has a hyphen, so a model
    that one hyphen defeats loses nothing on F1. Round 1's challenger had seen F1 0.8850, but after
    1 / 2 / 3 hyphens it still detected only 0.0085 / 0.0005 / 0.0000 (the M1 champion 0.0000 each).
  - **Re-scoring round 1** (dry run, fixed threshold) gives the same REJECT, now on
    `false_positive_rate` and `hyphen_robustness`; the other criteria and values are unchanged.

**Round kinds** (`--kind`, the workflow's `kind` input):

- **`phase_in`** (default): adds the next batch; the seven criteria above.
- **`robustness_baseline`**: adds no families and does not advance the batch (trained on `train_fit`
  plus the families already phased in).
  - Criterion 2 becomes "the champion fails criterion 7 and the challenger passes it".
  - Criterion 3 allows a seen-F1 drop of up to 0.02 (`ROBUSTNESS_BASELINE_MAX_SEEN_F1_DROP`).
  - The others are unchanged.
  - **Allowed once:** it is refused before training, with the reason in the Actions job summary,
    when the champion already passes criterion 7, so the larger tolerance can only buy robustness.
  - **Why it exists (Option A):** every fix for hyphen evasion costs about 0.012 to 0.017 seen F1
    at a matched false-positive rate, so the 0.01 limit alone would reject all of them.

**Naming:**
- Phase-in rounds keep their batch number: round 1 is always matsnu, and each try is an attempt.
  `round_1_rejected.json` is round 1's first attempt (26 Nov); later ones are
  `round_1_run<id>.json`.
- The baseline round has no number: `baseline_<attempt>.json`, MLflow run `baseline`, branch
  `retrain/baseline-<attempt>`.
- `latest.json`'s `round` counts the phase-in batches done (a baseline promotion leaves it
  unchanged), and `round_kind` records which kind produced the model.

**Disclosure:** Option A and `TARGET_FPR = 0.10` were chosen after an exploratory analysis on 30 Nov
that scored options on the frozen eval set, single seed. That set is reserved for promotion
decisions, so the feature choice was made again on the validation split and half of the matsnu pool
([v2](#hyphen-safe-features-v2-final-phase)). The gate criteria, `TARGET_FPR`, the feature
definitions and the retraining configuration are fixed in merged PRs before the real rounds that
use them, and nothing is changed in response to a real round's result.
- **The decision JSON** lists every failed criterion with its values, delta and threshold, plus both
  models' metrics. ROC-AUC and PR-AUC are reported too, but **not gated**
  ([threshold-free metrics](#threshold-free-metrics)).
- **ROC and PR curve points** (about 100 per curve) for both models, overall and for the new
  families against all benign rows, with each model's operating point (`fpr`, `tpr` at its own
  threshold), are in `decision.metrics.<model>.curves` for the slides. Reported only, never gated;
  `new_families` is `null` in a round without new families.

**Bootstrap intervals (final phase; reported, never gated).** Several differences between rounds are
around 0.005, so the gate report gives 95% intervals for seen F1, false-positive rate and new-family
recall: champion, challenger and their difference (`decision.bootstrap`, `src/bootstrap.py`).

- **How they are made:** 1000 resamples of the frozen eval set (seed 42), drawn with replacement
  within each label, so every resample has as many benign and DGA rows as the set. Both models are
  scored on the same resample (paired), and the interval is the 2.5th to 97.5th percentile.
- **How to read them:** the difference is challenger − champion, the sign of the gate's deltas. It is
  **within noise** when its interval contains 0. Pairing makes the difference much tighter than the
  two models' own intervals, because most of a resample's luck is shared by both.
- **What they do not cover:**
  - only the frozen eval set is resampled;
  - training randomness is not included: another seed or another training sample could move a
    model's numbers;
  - neither is the variation of a threshold chosen on validation.

  So the real uncertainty of a comparison is larger than these intervals.
- **Cost:** about 4 s for 1000 resamples of the 46,800 frozen rows (measured locally; logged per
  round as part of `gate_time_s`).

**Round 1, re-scored with a dry run** (fixed threshold; same point values as
`round_1_rejected.json`). **None of its three differences is within noise:**

| Metric | Champion | Challenger | Difference | Within noise? |
|---|---|---|---|---|
| seen F1 | 0.8891 [0.8858, 0.8923] | 0.8850 [0.8817, 0.8880] | -0.0041 [-0.0057, -0.0024] | no |
| false-positive rate | 0.1066 [0.1023, 0.1111] | 0.1235 [0.1190, 0.1281] | 0.0169 [0.0142, 0.0196] | no |
| new-family recall | 0.0560 [0.0380, 0.0745] | 0.8727 [0.8470, 0.8990] | 0.8166 [0.7871, 0.8471] | no |

Even the small seen-F1 drop (−0.0041, within the gate's 0.01) is a real difference on this set, not
resampling noise. The false-positive rise that rejected the round is 0.0142 even at its lower
bound, 2.8 times the gate's 0.005 limit.

### Retraining loop (Milestone 2)

`src/retrain.py` runs one round:

1. **Plan:** take the next batch after the `phased_in_families` in `models/production/latest.json`.
2. **Train** a `HistGradientBoostingClassifier` (`hgb`) on `train_fit` plus the phased-in pool rows.
   The parameters are fixed in `config.HGB_PARAMS` (deterministic, about 10 s per fit). They were
   chosen once by `scripts/select_hgb_params.py` (16 grid points, F1 on `validation`): the cheapest
   point within 0.001 of the best F1 (0.8902) was learning rate 0.1, 200 iterations, 63 leaves,
   F1 0.8894. Then set the challenger's threshold (below).
3. **Gate** against the production model and **log** to MLflow (`dgalert-m2-kaizen`) in a copy of
   the committed store `mlflow_kaizen/`. Write the round report
   `reports/retrain/round_<n>_<attempt>.json` / `.md` (`<attempt>` is `run<Actions run id>` or
   `local-<UTC time>`; an earlier record is never overwritten).
4. **On promotion** (not `--dry-run`): replace the model in `models/production/`, update
   `latest.json` (`round`, `phased_in_families`, frozen hash, `feature_version`, `threshold`,
   `threshold_mode`, `target_fpr`, `validation_fpr`, `round_kind`, `drift_reference`) and
   `reports/production_model.json`. [RUNBOOK.md](../RUNBOOK.md#roll-back-a-model) covers model
   rollback.

**The challenger's threshold** (`config.RETRAIN_THRESHOLD_MODE`, `src/thresholds.py`):

- **Why:** a fixed 0.5 mixes two things on a new family: whether the model *ranks* it above benign
  domains, and whether its scores sit on the right side of 0.5. Round 1's challenger ranked
  matsnu far better (ROC-AUC 0.1876 → 0.9298) but was rejected on the false-positive rate
  (0.1066 → 0.1235) at 0.5. Each challenger should instead pick its own threshold for a declared
  false-positive rate, on data the gate never sees.
- **`"fixed"`:** the challenger uses `RETRAIN_THRESHOLD` = 0.5, as in Milestone 2 (the setting
  until F6).
- **`"target_fpr"` (the current setting since F6, switched in its own PR before the rounds that
  use it):** after training, the challenger scores the **validation split's benign rows**
  (never the frozen eval set) and gets a threshold at which at most `TARGET_FPR` = 0.10 of them
  are flagged. 0.10 was declared on 1 Dec, just below the M1 champion's frozen-set rate of 0.1066,
  so a tuned model does not raise more false alarms than M1.
- **Which threshold:** with n benign rows, at most k = floor(0.10 n) may be flagged. The (k+1)-th
  highest benign score is the cut-off; it and every lower score stay benign. Every threshold
  between the cut-off and the next higher benign score (1.0 if there is none) flags the same rows.
  The slice asked for "the smallest threshold", but that interval is open at the bottom, so the
  smallest is a float right on the cut-off, where any tiny change in a score flips a row. We take
  the **midpoint, rounded to the fewest decimals (at most 6) that keep it strictly inside**: the
  same validation rate with a margin on both sides. Rows tied at the cut-off stay benign together,
  so the achieved rate can be below 0.10; it is recorded as `validation_fpr`. If the cut-off score
  is already 1.0, no threshold can meet the target and the round stops with an error.
- **Only the challenger is tuned.** The champion is always scored with the `threshold` in its own
  `latest.json` (0.5 for the M1 gb).
- The round report records the mode, target, achieved rate and number of validation benign rows
  (`threshold_selection`), and MLflow logs `threshold_mode`, `target_fpr` and `validation_fpr`.

```powershell
venv\Scripts\python -m src.prepare_data
venv\Scripts\python -m src.prepare_retrain
venv\Scripts\python -m src.retrain --dry-run   # train and gate only; models/production/ unchanged
```

**The committed MLflow store `mlflow_kaizen/`** holds every real round's run, starting with round 1
(`781f46c2…`, Actions run 45668715690), so a promoted model's `mlflow_run_id` never expires with a
workflow artifact. Like the M1 snapshot, it is only opened through relocated copies. To browse it:

```powershell
venv\Scripts\python -m src.kaizen_store   # copies it to mlflow_kaizen_view/ and prints the `mlflow ui` command
```

A real round writes its run back into the store only in GitHub Actions or with
`--write-kaizen-store`; local runs and dry runs never change it. `python -m src.report` finds a
retrained production model's run there.

**In GitHub Actions** (`.github/workflows/retrain.yml`):
- **Real rounds are manual** (on `main`, *dry_run* unticked, *kind* `phase_in` or
  `robustness_baseline`), and **every real round opens a PR** from `retrain/round-<n>-<attempt>`
  (`retrain/baseline-<attempt>`) with `RETRAIN_PR_TOKEN` (the default `GITHUB_TOKEN` would not
  trigger CI); review goes to the other member.
  - **Promoted:** "retrain: round <n> (automated)" ("retrain: robustness baseline (automated)")
    with the model, `latest.json`, the reports and the store.
  - **Rejected:** "retrain: round <n> rejected (automated)", a record of the round report and the
    store only; `models/production/` is untouched.
  - **Refused** (a baseline round while the champion is already robust): the job fails with the
    reason in its summary; no report, no PR.
  - The bot never commits anything under `.github/`.
- **The weekly run** (Mondays 03:00 UTC) is always a dry run and never changes the store.
- **Every run** uploads its working store and round report as an artifact (90 days), and does
  nothing while a PR for its round is open.

**A rejected batch is retried unchanged:** with deterministic data and training, the same features
and parameters give the same decision, under the same round number and a new attempt id. Round 1
was rejected in the real run and in a local dry run.

**Summary of all rounds:**

```powershell
venv\Scripts\python -m scripts.rounds_summary   # writes reports/retrain/summary.json, .md and .svg
```

It reads only the committed round reports and `reports/eval_frozen.json`.
- **Per round:** kind, decision, seen F1, FPR, new-family recall, robustness after 1 / 2 / 3
  hyphens, threshold, and the model in production after it. Every real round's challenger is
  listed, rejected ones included and marked.
- **Per held-out family:** recall across rounds, starting from M1, with the control families also
  pooled.
- **A chart for the slides:** lines join the models that went live, and rejected challengers are
  hollow markers.

The summary (`reports/retrain/summary.json`, `.md`, `.svg`) and the results table in
[Project Focus](#final-phase-rounds-results) are committed. After a new round merges, regenerate
them: the round PRs do not.

## Results

Three MLflow parent runs in experiment `dgalert-m1` (seed 42, threshold 0.5 on P(dga), positive
class dga), from `reports/m1_results.json`:

| Model | Features | f1_seen | precision_seen | recall_seen | f1_future | recall_future | train_time_s |
|---|---|---|---|---|---|---|---|
| logreg | 8 basic (no dictionary / n-gram) | 0.7635 | 0.7721 | 0.7552 | 0.8414 | 0.8003 | 0.6825 |
| rf | all 15 | 0.884 | 0.8828 | 0.8852 | 0.8549 | 0.7867 | 10.487 |
| **gb** | all 15 | **0.8891** | **0.8929** | **0.8853** | **0.8584** | **0.7885** | 261.2648 |

- **logreg:** `StandardScaler` + `LogisticRegression` (C=1.0, `class_weight="balanced"`).
- **rf:** `RandomForestClassifier`, 100 trees, `class_weight="balanced"`.
- **gb:** `GradientBoostingClassifier`, grid-searched (27 points, 3-fold `GroupKFold` by label, on
  a stratified 40000-row subsample; each point is a nested MLflow run).
  - Best point: `n_estimators=200`, `max_depth=7`, `learning_rate=0.05`, CV F1 0.8841 ± 0.0026.
  - It was then refit on all of train.

**Compare recall, not F1, across test sets.** `test_seen` is 0.5011 DGA (19229 of 38373 rows) and
`test_future` 0.6869 (41997 of 61141). More positives inflate precision and F1, which is why
logreg's `f1_future` beats its `f1_seen`. Recall shows the drift: gb catches 0.8853 of seen-family
DGA domains and 0.7885 of unseen ones.

### Why gb

gb was deployed in Milestones 1 and 2 because it is **best on `f1_seen`, the metric declared in advance** (0.8891 against
0.884 for rf), its artifact is much smaller than the random forest's, and SHAP is much faster on it.
Since the robustness baseline round (1 Dec), the served model is a HistGradientBoosting model
(feature set v2; [docs/CHANGES_SINCE_PROPOSAL.md](CHANGES_SINCE_PROPOSAL.md), item 11).
Caveats:
- **The lead over rf is small** (0.0051 F1 seen, 0.0035 unseen); rf is better on `suppobox_2`,
  `vawtrak_v3` and `rovnix`.
- **The best `max_depth` (7) and `learning_rate` (0.05) sit at the grid's edges.**
- **`train_time_s` (261.2648) is the refit only;** the grid search took 357 s of the 622 s run (of
  ~11 minutes of training).

### Feature-set ablation (Milestone 2)

M1 gave logreg the 8 basic features and the trees all 15, which mixes model and features.
`python -m scripts.ablation` (`make ablation`) fits the full 2 x 2 grid on the M1 splits with M1's
parameters. The MLflow experiment is `dgalert-m2-ablation`, and the results are in
`reports/ablation.json`.

| Model | Features | f1_seen | recall_future | dyre recall (`test_future`) | matsnu recall (`test_future`) |
|---|---|---|---|---|---|
| logreg | 8 basic (M1) | 0.7635 | 0.8003 | 1.0 | 0.0587 |
| logreg | all 15 | 0.8291 | 0.8194 | 1.0 | 0.0123 |
| gb | 8 basic | 0.7861 | 0.6771 | 0.2753 | 0.0207 |
| gb | all 15 (M1) | 0.8891 | 0.7885 | 0.646 | 0.0494 |

- **The two M1 cells reproduce M1 exactly;** a rerun is byte-identical.
- **The 0.1256 `f1_seen` gap is about half features, half model:** the extra features lift logreg by
  0.0656 (0.7635 → 0.8291), and with the same 15 features gb still leads by 0.06.
- **On 15 features logreg has the higher unseen recall** (0.8194 against 0.7885) but lower seen
  precision (0.8385 against 0.8929). The features help gb more (+0.103 against +0.0656).
- **gb stayed in production for Milestone 2:** it is best on `f1_seen` even against logreg on the same features.

### Threshold-free metrics

The Milestone 1 review said:

> "Concept drift findings were well established. Predictions on unseen data were based on seen
> families. Recommendation: use ROC-AUC, especially for evaluating on unseen data."

**Recall at 0.5, a threshold fitted on the training families, mixes two effects on an unseen
family:** it is either ranked as benign (no threshold helps) or ranked correctly but below 0.5
(another threshold would catch it). **ROC-AUC separates the two:** 1.0 is a perfect ranking, 0.5
random, below 0.5 the wrong way round, independent of class balance. PR-AUC (average precision)
sits next to it, with the DGA share as baseline (0.5011 seen, 0.6869 unseen).

| Model | ROC-AUC seen | ROC-AUC unseen | PR-AUC seen | PR-AUC unseen |
|---|---|---|---|---|
| logreg (8 basic features) | 0.8648 | 0.8363 | 0.8758 | 0.9373 |
| rf | 0.9582 | 0.8779 | 0.9574 | 0.9459 |
| **gb** | **0.9634** | **0.8721** | **0.9645** | **0.9512** |

The drift shows without a threshold (gb 0.9634 → 0.8721), and on unseen families rf ranks slightly
better (0.8779).

**Per held-out family (gb):** the family's DGA rows against all 19,144 benign rows of `test_future`
(13.5% positives, so a random PR-AUC is about 0.135).

| Family | ROC-AUC | PR-AUC | Recall at 0.5 |
|---|---|---|---|
| matsnu | **0.1868** | 0.0810 | 0.0494 |
| nymaim | **0.5185** | 0.1624 | 0.2107 |
| simda | 0.7369 | 0.3820 | 0.4315 |
| dyre | 0.8929 | 0.4754 | 0.6460 |
| shiotob | 0.9180 | 0.7973 | 0.7403 |
| banjori | 0.9825 | 0.7974 | 1.0 |
| the other 8 | 0.9914 to 0.9997 | 0.9537 to 0.9978 | 0.981 to 1.0 |

- **matsnu and nymaim are ranked as benign; no threshold fixes them.** matsnu (0.1868) scores *more*
  benign than real benign domains (logreg 0.1235, rf 0.2972), and nymaim (0.5185) is at chance.
  Both need data or features, so they are the first two phase-in batches.
- **dyre and shiotob are partly a threshold problem** (ROC-AUC about 0.9, recall 0.646 and 0.7403);
  simda (0.7369 / 0.4315) is in between. No family has a high ROC-AUC with a really low recall.
- **The other nine** are ranked almost perfectly (0.9825 or more).

`reports/m1_auc.json` (with the logreg and rf tables) is written by `python -m src.report --auc`
and **regenerated locally, not in CI**: it needs `data/processed/` and the M1 model files (gb from
`models/production/`, logreg and rf from the gitignored `models/`). Each model's recomputed metrics
must first equal `m1_results.json`, and its SHA-256 is recorded.

**In the gate,** ROC-AUC and PR-AUC are reported, not gated. Round 1, recomputed with a dry run (its
six Milestone 2 criteria match the unchanged `round_1_rejected.json`):

| Rows (frozen eval set) | Champion ROC-AUC | Challenger ROC-AUC | Champion PR-AUC | Challenger PR-AUC |
|---|---|---|---|---|
| all rows | 0.9360 | 0.9534 | 0.9623 | 0.9692 |
| matsnu against benign | 0.1876 | 0.9298 | 0.0174 | 0.2060 |

Retraining fixes matsnu's ranking (0.1876 → 0.9298), but its PR-AUC stays low: 0.2060 against a
baseline of 0.0298 (589 matsnu rows among 19,144 benign). Many top-scored domains are benign, the
same false-positive problem the gate rejected.

### Per-family recall (gb)

All three models: `reports/per_family_recall.json` (for `benign`, the share predicted benign).

- **`test_seen`:**
  - **Perfect:** `fobber_v1`, `qadars`, `ramdo`, `ranbyus_v1`, `ranbyus_v2`, `zeus-newgoz`.
  - **Weakest:** `suppobox_2` 0.2228, `vawtrak_v3` 0.6054, `pizd` 0.6931, `suppobox_1` 0.697.
  - **Benign:** 0.8934.
  - **logreg, without the dictionary and n-gram features,** scores 0.0 on `pushdo`, `vawtrak_v2` and
    `vawtrak_v3` (gb 0.913, 0.8125, 0.6054).
- **`test_future`:**
  - **Caught:** `banjori`, `murofet_v1`, `murofet_v3` 1.0; `murofet_v2` and `sisron` 0.9987;
    `padcrypt` 0.998; `tinba` 0.9927; `qakbot` 0.9917; `necurs` 0.981.
  - **Missed:** see the AUC table above.

## Explainability and the drift story

`POST /explain` returns the prediction and the features that pushed it toward `dga` (positive) or
`benign` (negative). For gb these are SHAP values in log-odds, and `base_value` plus all 15
contributions equals the model's log-odds (checked in the tests).

### matsnu: "hyphen + English words = benign"

The M1 model's response (`20261105_062411`, Milestone 1) for `wedding-muscle.com`, a held-out
matsnu domain. The served model's response is under [`POST /explain`](#post-explain).

```json
{
  "domain": "wedding-muscle.com",
  "label": "benign",
  "probability": 0.0036,
  "model_version": "20261105_062411",
  "in_scope": true,
  "warning": null,
  "output_units": "log_odds",
  "base_value": -0.03691765562588492,
  "top_contributing_features": [
    {"feature": "hyphen_count", "value": 1.0, "contribution": -3.42574984061764},
    {"feature": "bigram_unseen_ratio", "value": 0.15384615384615385, "contribution": -1.021768467627285},
    {"feature": "trigram_mean_logfreq", "value": -3.9781896608308833, "contribution": -0.5972774506335715},
    {"feature": "bigram_mean_logfreq", "value": -2.837270528388683, "contribution": -0.39355988586259727},
    {"feature": "dict_coverage", "value": 1.0, "contribution": -0.30221298405663727}
  ]
}
```

- **`hyphen_count` dominates** (−3.43 log-odds, about three times the next feature).
- **No training DGA label contains a hyphen,** while many benign ones do, so the model learned
  "hyphen + English words = benign". All three models catch only about 5% of matsnu in `test_future` (gb 0.0494,
  rf 0.0457, logreg 0.0587).
- **Retraining on matsnu swaps one shortcut for another:** recall on the frozen eval set rose from
  0.056 to 0.873, but
  hyphenated benign sites were flagged too and the gate rejected it. Hyphen-insensitive features
  are the fix ([feature set v2](#hyphen-safe-features-v2-final-phase)).

### Hyphen-safe features: v2 (final phase)

`scripts/explore_hyphen_options.py` compared four fixes **without ever reading the frozen eval
set**: trained on `train_fit`, seen-family metrics on `validation`, and matsnu learnability from
the matsnu pool split by second-level label into half A (trained on) and half B (measured). Every
model is `hgb` with `HGB_PARAMS` and a threshold for a 0.10 validation false-positive rate; each
option is trained without (`round0`) and with matsnu half A.

```powershell
venv\Scripts\python -m scripts.explore_hyphen_options   # about 4 min; MLflow experiment dgalert-final-explore (local store)
```

The decision rule was declared before the first run: eligible options still detect at least 90%
of detected validation DGA domains after inserting 1, 2 and 3 hyphens (`src/hyphens.py`) **and**
classify all six sanity domains correctly, in both variants (the sanity requirement was added to
the slice's rule before the first run, since the gate requires it); then the highest matsnu recall
on half B with matsnu, ties within 0.02 going to the higher seen F1. From
[`reports/explore/hyphen_options.md`](../reports/explore/hyphen_options.md), with matsnu half A:

| Option | Seen F1 | matsnu (half B) | Still detected after 1 / 2 / 3 hyphens | Eligible |
|---|---|---|---|---|
| A: v1 | 0.8837 | 0.4162 | 0.0106 / 0.0021 / 0.0000 | no |
| B: v1 features without hyphens, no `hyphen_count` | 0.8720 | 0.1932 | 1.0 / 1.0 / 1.0 | yes |
| C: v1 + hyphenated training copies | 0.8786 | 0.4119 | 0.9294 / 0.0052 / 0.0188 | no |
| **D: B + `hyphen_count`, monotonic** | 0.8728 | **0.4477** | 1.0 / 1.0 / 1.0 | yes |

**D is registered as feature set `v2`:** the 14 v1 features computed on the label with its
hyphens removed, plus `hyphen_count` with an increasing monotonic constraint (`monotonic_cst`,
passed to the model by `src.retrain`), so inserting hyphens can never lower P(dga). Robustness
costs about 0.011 seen F1 against A. Without matsnu, D equals B exactly: no training DGA label has
a hyphen, so the constraint leaves `hyphen_count` unused. With matsnu, whose labels are 90%
hyphenated, the hyphen becomes a DGA signal, which B cannot use.

On `wedding-muscle.com` (a matsnu domain), the baseline model gives `hyphen_count` a
contribution of exactly 0.0 in `/explain`, and the matsnu round's model +0.16 log-odds. Both leave
it benign (P(dga) 0.531 < 0.559, 0.566 < 0.589), but the later rounds label it dga, correctly (0.633 and
0.664): see [What the rounds showed](#what-the-rounds-showed). Since F6, retraining uses
`RETRAIN_FEATURE_VERSION = "v2"` with `RETRAIN_THRESHOLD_MODE = "target_fpr"`, and the served model
is the round 3 model (`v2`, threshold 0.621).

**Hyphen evasion, measured.** One hyphen hid a DGA domain from the M1 model.
- **The measurement:** `scripts/hyphen_evasion.py` takes 2000 of the 17,023 `test_seen` DGA domains
  gb flags (seed 42) and inserts 1, 2 or 3 hyphens at random interior positions (the gate's
  criterion 7 rule). The share still flagged is **0.0000** for each, with none skipped.
- **The demo domain:** P(dga) drops from 0.996 to 0.0067 (`moiqidfvjjhjmndqp.in` →
  `moi-qidfvjjhjmndqp.in`, `hyphen_count` −7.50 log-odds). The same happens with the hyphen in the
  middle, as measured in Milestone 2.
- **Why:** **0 of the 76771 training DGA rows** have a hyphen, and round 1 showed that retraining on
  matsnu alone does not fix it.
- **Now:** feature set `v2` (above) removes the evasion. The served model uses v2 since the baseline
  round and still detects 1.0000 after 1, 2 and 3 hyphens. The cost moved to hyphenated benign
  domains ([what the rounds showed](#what-the-rounds-showed)).

```powershell
venv\Scripts\python -m scripts.hyphen_evasion                                         # local model, needs data/processed/
venv\Scripts\python -m scripts.hyphen_evasion --url https://dgalert.onrender.com      # live service, small sample
```

The live mode samples `--n` (default 50) DGA domains of the training families from the committed
sample and sends at most 4 × n requests (the originals, then the detected ones with 1, 2 and 3
hyphens): 200 by default, so the free instance and the `/stats` counters are not flooded.

**False alarms on hyphenated benign domains** are measured after the rounds, for M1 and every
promoted model, by:

```powershell
venv\Scripts\python -m scripts.subgroup_fpr   # local only: needs data/processed/; about 2 min
```

It writes [`reports/final/subgroup_fpr.md`](../reports/final/subgroup_fpr.md) and `.json`.
- **What it measures:** false-positive rate on the frozen set's hyphenated against non-hyphenated
  benign rows, each model at its own threshold, with bootstrap intervals.
- **Also:** each model's training class balance and base value, and `/explain` on
  `wedding-muscle.com`.
- **And a reproduction of the threshold-only dry run** (v1 + matsnu at a tuned threshold).
- **Model files:** read-only from git history, each checked against its round report's SHA-256.
- **Framing:** descriptive, not a gate decision.

### dyre and the tree models

dyre labels are one letter plus 33 hex characters (`a022b679b3dcd50dda1b4c6633662a3512`), always
34 characters long. In `test_future` the tree models miss about a third of them (gb 0.646, rf
0.641), while logreg
catches all of them (1.0).

**Correction of the M1 claim "trees cannot extrapolate":**
- **dyre is mostly inside the trained range:** 17 training labels are 34+ characters (up to 54),
  all benign. Only `digit_letter_transitions` exceeds it (5 to 27, against at most 20).
- **Length is not the cause.** Mean SHAP over gb's 1,062 dyre misses: `digit_ratio` −1.66,
  `unique_char_ratio` −1.23, `length` only −0.23. 16 hex symbols give a low unique-character ratio,
  which in long training labels was mostly benign.
- **It depends on the model:** in `test_future`, gb on the 8 basic features catches 0.2753 (all 15:
  0.646), while the
  M1 review expected about 0.89 from default HistGradientBoosting. logreg's weighted sum is pushed
  steadily toward dga.

dyre is in the third phase-in batch.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/predict` | Classify one domain: `label` (`benign` or `dga`) and P(dga) |
| `POST` | `/explain` | The same prediction plus the top 5 SHAP feature contributions |
| `GET` | `/health` | Model and explainer status: 200 `healthy` or `degraded`, 503 `unhealthy` (used by health checks) |
| `GET` | `/stats` | Request counts, latency and prediction statistics since the service started |
| `GET` | `/docs` | Interactive OpenAPI docs with request and response examples |
| `GET` | `/` | Redirects (307) to `/docs` |

The model and explainer load once at startup from `models/production/latest.json` (`MODEL_POINTER`
overrides it). If loading fails, including the SHA-256 check, the service still starts: `/health`
reports it, and `/predict` and `/explain` return 503.

**Without Docker** (Python 3.13; it serves the committed production model, so no data is needed):

```powershell
py -3.13 -m venv venv
venv\Scripts\python -m pip install -r requirements.txt
venv\Scripts\python -m uvicorn src.app:app
```

The API is then at http://127.0.0.1:8000/docs. On macOS or Linux, create the venv with
`python3.13 -m venv venv` and call `venv/bin/python` instead.

**Input:** at most 1,024 characters (checked first), then trimmed and lowercased with scheme, path,
port and trailing dot removed (`HTTP://Example.COM/path` → `example.com`). It must be a valid DNS
name (ASCII, at least one dot, labels of 1-63 letters/digits/hyphens without leading or trailing
hyphen, at most 253 characters, not a bare suffix like `co.uk`) ending in a known public suffix, so
IPs (`8.8.8.8`) and internal names (`host.local`) are rejected. Anything else gets a 422.

### Scope warnings

Valid domains the model cannot judge still get a prediction, with `"in_scope": false` and a
`warning` (counted in `/stats` as `predictions.out_of_scope`):

- **Private suffixes** (C1), e.g. `x.blogspot.com`, `x.duckdns.org`, `x.github.io`: the features see
  only the provider's label (`blogspot`). `blogspot.com` itself is in scope.
- **Punycode** (C2): any `xn--` label (`xn--bcher-kva.de`, `example.xn--p1ai`), which the ASCII
  training data does not cover.

```json
{"domain": "abcxyzqwrtplk.blogspot.com", "label": "benign", "probability": 0.0432, "model_version": "20261201_171838", "in_scope": false, "warning": "'abcxyzqwrtplk.blogspot.com' is under the private suffix 'blogspot.com' (a hosting or dynamic-DNS provider); the model only sees the label 'blogspot', so the prediction says nothing about 'abcxyzqwrtplk'."}
```

### `POST /predict`

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"domain": "moiqidfvjjhjmndqp.in"}'
```

```json
{"domain": "moiqidfvjjhjmndqp.in", "label": "dga", "probability": 0.9999, "model_version": "20261201_171838", "in_scope": true, "warning": null}
```

```json
{"domain": "teco.com.tw", "label": "benign", "probability": 0.0001, "model_version": "20261201_171838", "in_scope": true, "warning": null}
```

Both domains are from `test_seen` (`ranbyus_v2` and Tranco), never trained on. `probability` is
P(dga) to 4 decimals; `label` is `dga` at the served model's threshold or above (0.621 for
`20261201_171838`; `/health` shows it). The examples on this page were captured from a local
container of `main` at `ae9fe7f`.

Invalid input, HTTP 422. For `-bad.com`:

```json
{"detail": [{"type": "value_error", "loc": ["body", "domain"], "msg": "Value error, label '-bad' must not start or end with a hyphen", "input": "-bad.com", "ctx": {"error": {}}}]}
```

For `8.8.8.8`:

```json
{"detail": [{"type": "value_error", "loc": ["body", "domain"], "msg": "Value error, '8.8.8.8' has no known public suffix; IP addresses and internal names are not supported", "input": "8.8.8.8", "ctx": {"error": {}}}]}
```

### `POST /explain`

Same request and validation as `/predict`. The response adds `base_value`, the 5 largest
contributions, and `output_units`: `log_odds` for gb, hgb and logreg, `probability` for rf. See the
`wedding-muscle.com` example above.

```bash
curl -X POST http://127.0.0.1:8000/explain -H "Content-Type: application/json" -d '{"domain": "wedding-muscle.com"}'
```

The served model (`20261201_171838`) labels it `dga`: P(dga) 0.6635 against a threshold of 0.621,
and `hyphen_count` now pushes toward `dga` (+0.27), where M1's pushed −3.43 toward `benign`
([why](#what-the-rounds-showed)):

```json
{
  "domain": "wedding-muscle.com",
  "label": "dga",
  "probability": 0.6635,
  "model_version": "20261201_171838",
  "in_scope": true,
  "warning": null,
  "base_value": 0.44601131363208674,
  "top_contributing_features": [
    {
      "feature": "trigram_mean_logfreq",
      "value": -3.6957267066943587,
      "contribution": -0.9172130658664289
    },
    {
      "feature": "length",
      "value": 13.0,
      "contribution": 0.8018998401093504
    },
    {
      "feature": "digit_ratio",
      "value": 0.0,
      "contribution": 0.3138609227383167
    },
    {
      "feature": "hyphen_count",
      "value": 1.0,
      "contribution": 0.27125453874840877
    },
    {
      "feature": "digit_letter_transitions",
      "value": 0.0,
      "contribution": -0.12930153940391764
    }
  ],
  "output_units": "log_odds"
}
```

### `GET /health`

```json
{"status": "healthy", "model_loaded": true, "explainer_loaded": true, "git_sha": "ae9fe7f", "model_version": "20261201_171838", "feature_version": "v2", "threshold": 0.621}
```

`git_sha` is the commit the image was built from (build arg `GIT_SHA`), or `"unknown"` when it was
not set. `feature_version` and `threshold` say how the served model is scored: a domain is `dga`
when P(dga) >= `threshold`.

| `status` | HTTP | When |
|---|---|---|
| `healthy` | 200 | model and explainer loaded |
| `degraded` | 200 | model loaded but the explainer failed: `/predict` works, `/explain` returns 503 |
| `unhealthy` | 503 | no model (`{"status": "unhealthy", "model_loaded": false, "explainer_loaded": false, "git_sha": "..."}`) |

`degraded` stays 200, so the health checks do not restart a service that still answers `/predict`.

### `GET /stats`

Monitoring counters since the service started. It always returns 200; `model_version` is `null`
when there is no model. Captured after `/health`, three `/predict`, one invalid request and one
`/explain` on a fresh container:

```json
{
  "model_version": "20261201_171838",
  "started_at": "2026-12-01T18:48:31.995+00:00",
  "uptime_seconds": 10.887,
  "requests": {
    "total": 7,
    "by_status_class": {
      "2xx": 6,
      "4xx": 1
    },
    "avg_latency_ms": 59.395,
    "by_endpoint": {
      "GET /health": {
        "count": 2,
        "by_status_class": {
          "2xx": 2
        },
        "avg_latency_ms": 8.391
      },
      "POST /explain": {
        "count": 1,
        "by_status_class": {
          "2xx": 1
        },
        "avg_latency_ms": 123.091
      },
      "POST /predict": {
        "count": 4,
        "by_status_class": {
          "2xx": 3,
          "4xx": 1
        },
        "avg_latency_ms": 68.973
      }
    }
  },
  "predictions": {
    "count": 4,
    "by_endpoint": {
      "POST /predict": 3,
      "POST /explain": 1
    },
    "by_label": {
      "benign": 2,
      "dga": 2
    },
    "mean_probability_dga": 0.4267,
    "out_of_scope": 1
  },
  "drift": {
    "window": 500,
    "count": 3,
    "flag_rate": 0.6667,
    "histogram": [
      0.3333,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.3333,
      0.0,
      0.0,
      0.3333
    ],
    "psi": 4.14,
    "alert": false,
    "min_predictions": 200,
    "psi_alert": 0.2,
    "psi_clear": 0.1,
    "reference": {
      "source": "validation split, benign rows",
      "rows": 7582,
      "bins": 10,
      "histogram": [
        0.5605,
        0.1233,
        0.0678,
        0.0456,
        0.0512,
        0.0433,
        0.0451,
        0.0315,
        0.0171,
        0.0145
      ],
      "flag_rate": 0.0998,
      "feature_version": "v2",
      "threshold": 0.621
    }
  }
}
```

- **`requests`:** every request per status class and per endpoint; unknown paths (`/wp-admin`)
  go under `unmatched`.
- **`predictions`:** successful predictions from both `POST /predict` and `POST /explain` (count
  per label, mean P(dga), out of scope), with `by_endpoint` telling the two apart.
- **In memory:** counters reset on every restart, including Render spin-downs (`started_at`).
  Health checks inflate `requests.total`.

**`drift` (final phase): does the traffic look different from what the model expects?**

- **The window:** the last 500 in-scope predictions from both endpoints. Out-of-scope domains are
  left out, because the model does not really score them. For the window, `/stats` gives the flag
  rate, a 10-bin histogram of P(dga) (equal bins on [0, 1]) and the population stability index
  against the model's reference: PSI = Σ (actual − expected) · ln(actual / expected), with empty
  bins floored at 0.0001.
- **The alert** needs at least 200 predictions in the window. It uses the standard PSI bands with
  hysteresis:
  - it switches **on** when PSI ≥ 0.2 (a significant shift);
  - it switches **off** only when PSI falls below 0.1 (no shift);
  - between 0.1 and 0.2 it keeps its previous state, so a PSI hovering around 0.2 does not flap.

  The service logs one WARNING line (`dgalert.drift`) each time the alert switches on or off.
- **The reference** (`drift_reference` in the model's `latest.json`) is the histogram and flag
  rate of the **validation split's benign rows**.
  - Benign rows, because normal traffic is mostly benign; the balanced validation set would make
    normal traffic itself look like drift.
  - It must come from rows the model did not train on. A model scores its own benign training
    rows lower than unseen benign domains, so an in-sample reference would make normal traffic
    alert.
  - `src.retrain` computes it for every challenger. Retrained models are trained on `train_fit`,
    which excludes validation.
  - **The M1 model had no reference** (`reference: null`, the alert never fired): it was trained
    on all of `train`, validation included. Every retrained model brings an out-of-sample one; the
    served model's (`20261201_171838`) is from 7,582 validation benign rows, flag rate 0.0998.
  - `python -m src.drift_reference --pointer <file>` adds one to a pointer, with that warning; it
    is meant for testing the mechanics on a copy.
- **What it means and does not mean:** live traffic is unlabeled. Drift is a change in the inputs
  (more or different DGA-looking domains, a new kind of benign traffic), **not a measured drop in
  accuracy**. It says "look at the traffic", not "the model got worse".
- **In memory:** the window resets on every restart, like the counters.

**The drift demo** sends a benign-looking batch, then a DGA-heavy one, and prints `drift` after
each:

- **The benign batch** is `data/demo/drift_benign.txt`: 250 in-scope benign domains drawn (seed
  42) from the validation split, the same distribution as the reference. Domains a model trained
  on score lower than its reference and could themselves look like drift.
- **The DGA-heavy batch** is 250 training-family DGA domains from the committed sample. No
  processed data is needed.

```powershell
venv\Scripts\python -m scripts.drift_demo --url http://127.0.0.1:8000
```

It sends 500 requests and fills the window on purpose: **run it against the live service only for
the presentation.** The served model has a reference, so the demo's DGA-heavy batch switches the
alert on.

In a local Docker run with a temporary pointer copy that has an (in-sample, mechanics-only)
reference, the alert switched on:

| After | Window | Flag rate | PSI | Alert |
|---|---|---|---|---|
| the benign batch | 250 | 0.088 | 0.0579 | false |
| the DGA-heavy batch | 500 | 0.498 | 1.3791 | true |

The reference's flag rate was 0.1058. The container logged exactly one WARNING line, "drift alert
on" at 287 predictions (PSI 0.2001). Before the hysteresis, the same run logged three (on, off, on
at 287, 288 and 289 predictions).

Each request also logs one JSON line to stdout (`dgalert.access`), never the request body:

```json
{"timestamp": "2026-12-01T18:48:38.645+00:00", "method": "POST", "path": "/predict", "status": 200, "latency_ms": 198.528, "label": "dga", "probability": 0.9999}
```

On the served model (a local run on 3 Dec, reference flag rate 0.0998), the demo gives PSI 0.0580
after the benign batch (alert off) and 1.2740 after the DGA-heavy batch (alert on).

## Logging and alerts

What the service logs, where to read it, and how a drift alert reaches us (F12).

**The access log:** one JSON line per request on stdout (logger `dgalert.access`). It has the
method, path, status and latency, and for `/predict` and `/explain` the label and P(dga). **It never
logs the domain or the request body.** Two real lines from a local run on 3 Dec:

```json
{"timestamp": "2026-12-03T12:03:27.355+00:00", "method": "GET", "path": "/health", "status": 200, "latency_ms": 12.788}
{"timestamp": "2026-12-03T12:03:39.516+00:00", "method": "POST", "path": "/predict", "status": 200, "latency_ms": 306.158, "label": "benign", "probability": 0.0005}
```

**The drift WARNING:** one line each time the `/stats` drift alert switches on or off (logger
`dgalert.drift`, stderr). The real line from the same run, while the drift demo's DGA-heavy batch
was arriving:

```text
drift alert on: PSI 0.2031 over the last 290 in-scope predictions (on at >= 0.2, off below 0.1; flag rate 0.2069, reference flag rate 0.0998)
```

At startup the service also logs the model it loaded, or why it could not load one (for example a
failed SHA-256 check), and whether the model has a drift reference.

**Where to read the logs:**
- **Live service:** Render dashboard → the `dgalert` service → **Logs** (live tail and recent
  history). The free instance keeps no long-term log store.
- **Local container:** `docker logs dgalert` (add `-f` to follow).
- **Local `uvicorn`:** the terminal it runs in.

**The alert notification:** [`.github/workflows/drift-alert.yml`](../.github/workflows/drift-alert.yml)
runs every 6 hours and on demand (`workflow_dispatch`):
1. It wakes the service (retries `/health` for up to 2 minutes) and reads `/stats`.
2. `scripts/check_drift_alert.py` writes the PSI, window count, flag rate and reference flag rate
   to the run's job summary, and decides from `drift.alert`.
3. If the alert is on:
   - it opens an issue titled **"Drift alert"** with the label `drift-alert`, or comments on the
     open one;
   - the issue mentions both members, so GitHub emails both;
   - it **fails the run**, so it shows red in Actions.
4. What to do next is in [RUNBOOK.md](../RUNBOOK.md#when-the-drift-alert-fires). Close the issue once
   it is handled.

**The limitation:** the drift window lives in the service's memory and resets on every restart.
The free instance sleeps after about 15 idle minutes, and the check itself wakes it. **So the
scheduled check only sees the predictions made since the last restart, and usually finds an empty
window.** It reports drift that builds up while the service is running; it is not round-the-clock
monitoring.

**End-to-end test** (sends 500 requests to the live service):

```powershell
venv\Scripts\python -m scripts.drift_demo --url https://dgalert.onrender.com
gh workflow run drift-alert.yml        # right away, before the service can sleep
gh run watch                           # pick the run; it ends red when the alert is on
gh issue list --label drift-alert
```

## Evidently drift report

The PSI in `/stats` watches one number, the model's score. [Evidently](https://github.com/evidentlyai/evidently)'s
`DataDriftPreset` checks the inputs instead: each of the 15 features, compared with the training
data, column by column (F12, offline).

- **Reference:** 5,000 rows of `train`.
- **Scenario "normal":** 5,000 rows of `test_seen`, the families the model trained on.
- **Scenario "new_families":** 2,500 benign rows and 2,500 matsnu, nymaim and simda rows of
  `test_future`, families the training data never contains.
- **Sampling:** `random_state=0` everywhere; the summary is the same on every run.

| Scenario | Drifted features | Share |
|---|---|---|
| normal | **0 of 15** | 0.0 |
| new_families | **13 of 15** | 0.8667 |

- **How Evidently decides:** for each feature it picks a test. Here it used the normed Wasserstein
  distance for 13 features and the Jensen-Shannon distance for `hyphen_count` and `is_dict_word`,
  each with a threshold of 0.1.
- **What drifts:** the word-based families shift the language and dictionary features most
  (`dict_coverage` 0.495, `longest_consonant_run` 0.437, `longest_dict_word_ratio` 0.404).
- **What does not:** `unique_char_ratio` (0.057) and `is_dict_word` (0.006).
- **Normal traffic:** every feature stays at or below 0.044.

The reports are in [`reports/drift/`](../reports/drift/): `evidently_normal.html` and
`evidently_new_families.html` (interactive, open in a browser, about 4.7 MB each) and
`evidently_summary.json` (each feature's method, threshold, score and verdict).

**How to run it:** evidently 0.7.23 does not import with the API's pandas 3.1, so it has its own
environment (`requirements-drift.txt`, gitignored `.venv-drift`) and is not in the API image. It
needs `data/processed/` (`python -m src.prepare_data`).

```powershell
py -3.13 -m venv .venv-drift
.venv-drift\Scripts\python -m pip install -r requirements-drift.txt
.venv-drift\Scripts\python -m scripts.evidently_drift     # about 40 s
```

## Docker

[Quick start](#quick-start) builds and runs the image. `make docker-build` and `make docker-run`
do the same on Linux/macOS.

- **Image:** multi-stage build on `python:3.13.18-slim-trixie` (pinned patch release), with only
  `requirements-api.txt` (no mlflow, pytest or ruff), `src/`, `data/reference/` and
  `models/production/`. About 705 MB unpacked (161 MB compressed).
- **Non-root user** `dgalert` (uid 10001); `NUMBA_CACHE_DIR=/tmp/numba_cache` for shap.
- **Port** `0.0.0.0:${PORT:-8000}`, so Render's `PORT` works
  (`docker run --rm -e PORT=9000 -p 9000:9000 dgalert:local`).
- **Health check:** `/health` via Python's `urllib`, every 2 s while starting, then every 10 s;
  `healthy` and `degraded` pass.
- **Logs:** one JSON line per request (`docker logs dgalert`).

## Deployment

The API runs on Render (free instance) at **https://dgalert.onrender.com**. It runs the prebuilt
image `ghcr.io/piranchall/dgalert` from GHCR (no build on Render), with health-check path `/health`.
The live calls are in [Quick start, step 5](#5-deployment).

**Every merge to `main` deploys itself:**
1. CI's `build` smoke-tests the image and pushes it as `sha-<short sha>` and `main` ([CI](#ci)).
2. The `deploy` job (`.github/workflows/deploy.yml`) checks the image exists, then calls the deploy
   hook (secret `RENDER_DEPLOY_HOOK`) with `imgURL=ghcr.io/piranchall/dgalert:sha-<short sha>`, so
   Render runs exactly the tested image.
3. It polls `/health` every 10 seconds until `git_sha` is the merged commit (timeout about 10
   minutes).

- **Rollback / roll-forward:** the same workflow by hand, no Render login
  (`gh workflow run deploy.yml -f tag=sha-<short sha>`); see [RUNBOOK.md](../RUNBOOK.md), which also
  covers model rollbacks and failing health checks.
- **Version tags (`v*`)** publish an image but do not deploy.
- **Cold starts:** a free instance sleeps after about 15 idle minutes; the next request can wait up
  to about a minute, and `/stats` restarts from zero.

- **Web demo:** [frontend/](../frontend/README.md) is a static page deployed on Vercel that calls
  this API through an `/api` rewrite; its URL is the repository's website link.

## Known limitations and possible improvements

Each item says what is missing, why it matters, and what the fix would be. None of the fixes was
run in this project unless it says so.

- **Lexical features only.**
  - *Missing:* DNS, WHOIS and traffic signals; the model sees only the second-level label.
  - *Why it matters:* word-based DGAs look like real names. The training family `suppobox_2` is
    caught at 0.2228 in `test_seen`, and M1 caught 0.0494 of `matsnu` in `test_future`.
  - *Fix:* add resolution features (NXDOMAIN rate, domain age), with a data source the project does
    not have.
- **Dynamic-DNS families are out of scope.**
  - *Missing:* `corebot`, `symmi`, `kraken_v1` and `kraken_v2` put the generated string in a
    subdomain (`x.ddns.net`), which a second-level-label model never sees.
  - *Why it matters:* they are not detected at all.
  - *Fix:* score the label below known dynamic-DNS suffixes, as a new feature version with its own
    round.
- **Private suffixes and punycode are only flagged.**
  - *Missing:* for `x.blogspot.com` the model scores `blogspot`, and `xn--` labels were excluded from
    training (1447 domains); both return `in_scope: false` with a warning.
  - *Why it matters:* the prediction says nothing about the part of the name that varies.
  - *Fix:* score the label below a private suffix and decode punycode, as a new feature version,
    retrained and gated like any other.
- **Tranco label noise.**
  - *Missing:* Tranco ranks popularity, not safety, and 90% of benign rows come from below the top
    100,000, where names look more random.
  - *Why it matters:* some "benign" rows are machine-generated-looking and may be malicious
    (`zpsczg.cn`, flagged in round 1), so part of the false-positive rate (M1 0.1066, served model
    0.0970) may be label noise; how much is not measured.
  - *Fix:* filter or cross-check the tail against a blocklist, and measure how the rate changes.
- **The choice of `TARGET_FPR`.**
  - *Missing:* 0.10 was declared before the rounds, just below M1's 0.1066, not derived from the
    cost of a false alarm.
  - *Why it matters:* false alarms dominate when DGA is rare. With 1% DGA, M1 finds about 89 of 100
    DGA domains but flags about 1,055 of 9,900 benign ones, so only about 7.7% of alerts are real
    (88.53 / (88.53 + 1055.34)).
  - *Fix:* set the target from the alert cost and the expected DGA share, and report precision at
    that share, as its own pre-registered change.
- **Single-seed results.**
  - *Missing:* every model, round and exploration used seed 42. The bootstrap intervals cover only
    the frozen-set sampling, not training randomness or the threshold choice.
  - *Why it matters:* differences of about 0.005 between rounds may not hold under another seed.
  - *Fix:* rerun the rounds' training with several seeds and report the spread.
- **The 30 Nov disclosure.**
  - *Missing:* a design choice made without the frozen eval set. Option A and `TARGET_FPR` were
    chosen after an exploratory analysis that scored options on it, and it is reserved for
    promotion decisions.
  - *Why it matters:* the set the gate decides on had already informed the design.
  - *Fix, partly done:* the feature choice was made again on validation and half the matsnu pool
    (F2), and every setting was fixed in merged PRs before the real rounds
    ([Promotion gate](#promotion-gate-milestone-2)). Fully, it would need a fresh held-out set for
    later decisions.
- **No check for control families.**
  - *Missing:* the gate measures only the families of the current batch and those phased in
    earlier.
  - *Why it matters:* the nine families never phased in went from 0.9957 to 0.9782 pooled recall,
    and banjori from 1.0000 to 0.9021, without any criterion noticing.
  - *Fix:* a per-family criterion, e.g. no control family drops by more than 0.02 against the
    champion.
- **No floor against M1 and no total drift budget.**
  - *Missing:* every criterion compares the challenger with the current champion only.
  - *Why it matters:* each round passed its limits, yet seen F1 went from 0.8891 (M1) to 0.8653 and
    the false-positive rate rose from 0.0916 to 0.0970 after the baseline
    ([What the rounds showed](#what-the-rounds-showed)).
  - *Fix:* also compare each challenger with M1 (for example, seen F1 at least M1's − 0.02), or
    give the rounds a total budget.
- **False alarms on hyphenated benign domains.**
  - *Missing:* nothing in the gate watches them. Their false-positive rate went from 0.0% (M1) to
    14.9% (baseline) and 21.9% (round 3), while other benign domains fell from 11.8% to 8.4%.
  - *Why it matters:* robustness moved false alarms onto legitimate hyphenated sites
    (for example ultimate-guitar.com, Tranco rank 1,170, P(dga) 0.7169), and the overall false-positive criterion saw
    only an improvement.
  - *Fix, tested and not adopted:* balanced class weights (F9). The declared rule kept the
    unweighted model: the hyphenated-benign FPR changed by +0.0028 [-0.0083, +0.0138] instead of falling by
    0.02, because the weights moved only the prior and the tuned threshold moved with it. A fix has
    to change what the model learns about hyphens, for example with more hyphenated benign training
    rows.
- **No hyphenated-benign criterion (criterion 8).**
  - *Missing:* a limit on the rise of the hyphenated-benign FPR, e.g. +0.005 over the champion's.
  - *Why it matters:* in retrospect it would have rejected every promoted round (baseline +0.1492,
    round 1 +0.0427, round 2 +0.0200, round 3 +0.0072; [table](#what-the-rounds-showed)).
  - *Fix:* weigh it against hyphen robustness explicitly, as Option A weighed seen F1 (a one-time
    allowance for a robustness round, then a strict limit), fixed before the rounds that use it.

## Tests

From a Python 3.13 venv with `requirements.txt` installed:

```powershell
venv\Scripts\python -m pytest -q
venv\Scripts\ruff check src tests scripts
venv\Scripts\ruff format --check src tests scripts
```

The tests need no raw data or trained candidates (they train tiny models on `data/sample/`), read
the M1 snapshot only through temporary copies, and fail if the committed `mlflow.db` hash changes.
`@pytest.mark.sanity` tests check the committed production model (`teco.com.tw` benign,
`moiqidfvjjhjmndqp.in` dga); run them alone with `pytest -m sanity`.

### CI

GitHub Actions (`.github/workflows/ci.yml`, Ubuntu, Python 3.13) runs on every pull request, on
pushes to `main` and on `v*` tags. `lint`, `test` and `build` are the required checks:

| Job | What it does |
|---|---|
| `lint` | `ruff check` and `ruff format --check` with the pinned ruff |
| `test` | `pytest -q`, including the sanity tests on the production model |
| `build` | after `lint` and `test`: builds the image with `GIT_SHA`, waits until healthy, checks that `/health` shows the commit and `/predict` labels `moiqidfvjjhjmndqp.in` as `dga` |
| `deploy` | pushes to `main` only, after `build`: runs `deploy.yml` with the image's `sha-` tag ([Deployment](#deployment)) |

On pushes to `main` and `v*` tags, `build` pushes **the image it just tested** to GHCR as
`ghcr.io/piranchall/dgalert:sha-<short sha>`, plus `:main` or the version tag (e.g.
`:v2.0-milestone2`). Pull requests never push.

| File | Covers |
|---|---|
| `tests/test_config.py` | paths, local MLflow store and overrides, gitignored folders, seed, disjoint family lists |
| `tests/test_features.py` | normalization, label extraction, every feature, dictionary split |
| `tests/test_prepare_data.py` | validation drops, grouped split, held-out families only in `test_future`, identical reruns |
| `tests/test_prepare_retrain.py` | hash rule, no shared labels, shares per family, stable membership, M1 counts unchanged, frozen report and hash |
| `tests/test_train.py` | tiny training run, MLflow runs, `latest.json` promotion, reports, committed store refused |
| `tests/test_m1_snapshot.py` | snapshot hash unchanged, relocated copy, `reports/` rebuilt equal, production report matches the pointer |
| `tests/test_gate.py` | promote; reject on each criterion alone; boundaries; earlier-family criterion; AUCs reported but never gated; ROC / PR curve points and operating points, `null` without new families; end to end; criterion 7 pass and fail, seeded sample; baseline promote, reject and refusal; the 0.02 seen-F1 tolerance for the baseline kind only; bootstrap intervals reported with the gate's point values, never changing a decision, no new-family recall in a baseline round |
| `tests/test_retrain.py` | batch planning; promotion, rejection and dry run on a small setup; a second round; what a promoted and a rejected real round write to the store; dry and local runs leave it unchanged; records never overwritten; threshold modes (fixed never chooses the threshold from validation, `target_fpr` chooses on validation benign rows only, the champion is never re-tuned); round kinds (baseline adds no families, keeps the round number, `baseline_<attempt>` names, refused before training, refusal in the job summary); the bootstrap table in the round summary and its MLflow metrics; every challenger's drift reference in the report and the promoted `latest.json` |
| `tests/test_bootstrap.py` | `src/bootstrap.py`: hand-computed point values, zero-width intervals for an always-right model, identical models within noise, label counts kept per resample, weighted metrics equal explicit resampling, seeded, no new-family recall without new families |
| `tests/test_thresholds.py` | `choose_threshold`: hand-computed examples, ties, target 0 and 1, a benign score of 1.0, the rounding fallback, exact `k` for float targets, properties on random scores |
| `tests/test_retrain_workflow.py` | `retrain.yml`: dry-run defaults, `main` only, permissions, a PR for every real round (promoted or rejected) without duplicates, nothing under `.github/`, token and reviewer; the `kind` choice input passed to `src.retrain`, branch prefix per kind |
| `tests/test_rounds_summary.py` | `scripts/rounds_summary.py` on synthetic reports in both formats: order (legacy first, then Actions run id), labels, production after each round, per-family and pooled control recall, local attempts and dry runs refused, deterministic outputs, valid SVG with lines only through live models, reads only committed reports; and on the real committed reports |
| `tests/test_subgroup_fpr.py` | `scripts/subgroup_fpr.py`: hyphen split, subgroup FPR and intervals on a hand example, model files from the commit that added them (read-only git, mocked), a mismatching SHA-256 refused, M1 then the promoted models in order, the committed report consistent with the round reports and its Markdown, the threshold-only dry run reproduced (0.5717 / 0.0944 / 0.7487: passes the six M2 criteria, fails robustness) |
| `tests/test_rebalance.py` | `src.subgroups` on hand-made rows; the class weight reaches the model (config, explicit `None`); the declared rule choosing W, at its exact boundaries, and keeping U when each condition fails alone; the committed report follows the rule and its Markdown; `scripts/explore_rebalance.py` never opens the frozen eval set (poisoned file, patched readers, source scan), is deterministic, and splits halves by label over the phase-in families only |
| `tests/test_kaizen_store.py` | the committed `mlflow_kaizen/` store: round 1 matches its report, relocated copies only, two rounds appended and read back, `src.report` finds a run there, the view command |
| `tests/test_ablation.py` | the 2 x 2 grid, feature sets, M1 parameters, deterministic report, MLflow runs |
| `tests/test_metrics.py` | ROC-AUC / PR-AUC on hand-computed examples, per-family scoring, the M1 AUC report and its checks |
| `tests/test_readme_walkthrough.py` | Quick start: step order, both shells per step, one container name, `127.0.0.1`, `/stats` counts, CI demo as a closed draft, links and workflow inputs |
| `tests/test_feature_versions.py` | feature-set registry, word-list hash independent of line endings, the loader's three refusals and `v1` / 0.5 defaults, the gate scoring two models with their own feature sets and thresholds, `/predict` using the metadata's threshold |
| `tests/test_api_texts.py` | one API version (3.0.0), no stale `/docs` texts (threshold, units per model type), example versions equal the served model with a placeholder fallback, `/health` feature version and threshold, unchanged `/predict` and `/explain` fields |
| `tests/test_model_loader.py` | pointer loading and override, SHA-256 check, version warning, the committed production model |
| `tests/test_app.py` | `/health` and `/predict`: success, 503 cases, every 422 rule |
| `tests/test_monitoring.py` | `/stats` counters, latency, label counts, `unmatched`, thread safety, JSON access log |
| `tests/test_drift.py` | PSI on a hand-computed example and with empty bins, bins, the window size, alert on and off, hysteresis (no switch while PSI moves between 0.1 and 0.2, one on and one off over a full sequence), no alert below 200, no reference never alerts, the reference on validation benign rows; `/stats` drift switching on with one WARNING line, `/explain` counted and out-of-scope skipped, a mismatched reference ignored, the committed M1 pointer has none; `src.drift_reference` changes only the pointer; the demo's batches |
| `tests/test_check_drift_alert.py` | `scripts/check_drift_alert.py`: alert only on `drift.alert` true, the status line (alert, no alert, too few predictions, no reference), the job summary, the issue body with both members mentioned, `GITHUB_OUTPUT` and exit code 0 |
| `tests/test_drift_alert_workflow.py` | `drift-alert.yml`: every 6 hours and on demand, `contents: read` and `issues: write`, the live URL, waking for 2 minutes, the helper's decision, the issue step only on alert with `GH_TOKEN`, a comment on an open issue, failing after the issue, no `pip install` |
| `tests/test_evidently_drift.py` | `scripts/evidently_drift.py` without evidently: the 15 columns equal `FEATURE_NAMES`, no evidently or `src.features` import at module level, frame sizes, sources and families, determinism, Evidently's verdict per method, parsing a result and checking its `DriftedColumnsCount`, the committed summary (0 and 13 of 15) |
| `tests/test_hardening.py` | scope warnings (C1, C2), `degraded` health (C3), input limit (C4), `output_units` (C5), `/` redirect (C6) |
| `tests/test_ci.py` | CI jobs, triggers, pinned ruff, permissions, publishing rules, smoke test, deploy job |
| `tests/test_deploy_workflow.py` | `deploy.yml` triggers, tag format, image check, hook from the secret, wait and timeout; README and RUNBOOK |
| `tests/test_docker.py` | `GIT_SHA` in `/health`; `Dockerfile` and `.dockerignore` checks |
| `tests/test_explain.py` | `/explain` shape and agreement with `/predict`; SHAP additivity for gb, hgb, rf and logreg |
| `tests/test_hyphen_evasion.py` | hyphenated domains keep the suffix; live candidates are training-family DGA domains; live mode sends at most 4 x n requests and skips labels without room (fake service, no network) |
| `tests/test_robustness.py` | `src/robustness.py`: fragile and hyphen-blind models, only detected labels checked, seeded order-independent sample, skipped labels never pass, a real v2 model robust and a v1 model not |
| `tests/test_hyphens.py` | `insert_hyphens`: exactly k hyphens, never leading, trailing or adjacent, seeded and order independent, `None` without room |
| `tests/test_hyphen_safe_features.py` | v1 values unchanged (golden hash), v2 is option D, hyphen-free features unchanged by inserted hyphens, P(dga) never lowered by hyphens, `monotonic_cst` passed by `src.retrain`, `/explain` for a v2 model |
| `tests/test_explore_hyphen_options.py` | never opens the frozen eval set (poisoned file, patched readers, source scan), deterministic report, grouped matsnu halves, augmentation, the decision rule, the committed report follows it |

## Citations

- **UMUDGA**: M. Zago, M. Gil Pérez, G. Martínez Pérez. "UMUDGA: A dataset for profiling
  algorithmically generated domain names in botnet detection." *Data in Brief* 30 (2020), 105400.
  DOI [10.1016/j.dib.2020.105400](https://doi.org/10.1016/j.dib.2020.105400).
  Dataset: Mendeley Data, DOI [10.17632/y8ph45msv8.1](https://doi.org/10.17632/y8ph45msv8.1) (MIT
  licence). This is the reference used throughout the project, slides included.
- **Tranco**: V. Le Pochat, T. Van Goethem, S. Tajalizadehkhoob, M. Korczyński, W. Joosen.
  "Tranco: A Research-Oriented Top Sites Ranking Hardened Against Manipulation." *NDSS* 2019.
  List `746WX`: https://tranco-list.eu/list/746WX/1000000
- **SCOWL** (Spell Checker Oriented Word Lists), K. Atkinson, version 2020.12.07, size 50,
  American English: http://wordlist.aspell.net/. Licence in `data/reference/SCOWL-LICENSE.txt`.
- **tldextract**, J. Kurkowski: https://github.com/john-kurkowski/tldextract
- **SHAP**: S. M. Lundberg, S.-I. Lee. "A Unified Approach to Interpreting Model Predictions."
  *NeurIPS* 2017. S. M. Lundberg et al. "From local explanations to global understanding with
  explainable AI for trees." *Nature Machine Intelligence* 2 (2020).
- **scikit-learn**: F. Pedregosa et al. "Scikit-learn: Machine Learning in Python." *JMLR* 12
  (2011), 2825-2830.
- **MLflow**: M. Zaharia et al. "Accelerating the Machine Learning Lifecycle with MLflow."
  *IEEE Data Engineering Bulletin* 41(4), 2018.
- **FastAPI**, S. Ramírez: https://fastapi.tiangolo.com

## Licence

MIT, see [LICENSE](../LICENSE). Team: Piranchal (29050) and Muhammad Hussain (28985).
