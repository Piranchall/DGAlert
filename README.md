# DGAlert

**Flags malware-generated domain names (DGA) from the domain string alone, and retrains safely when
new malware families appear.**

DGAlert classifies a domain such as `moiqidfvjjhjmndqp.in` as `benign` or `dga` (made by a malware
domain generation algorithm) from 15 lexical features of its second-level label, and explains each
decision with SHAP. A retraining loop adds new malware families in rounds, and a promotion gate
lets a retrained model replace production only if it beats the current one on a frozen evaluation
set. MLOps course project (BS CS, IBA, Fall 2026) by Piranchal Mukesh and Muhammad Hussain.

- **Web demo:** https://dgalert.vercel.app
- **Live API:** https://dgalert.onrender.com/docs (free instance: the first call after an idle
  period can take about a minute)
- **Full report:** [docs/REPORT.md](docs/REPORT.md) (PDF: [docs/DGAlert_Report.pdf](docs/DGAlert_Report.pdf)).
  Every detail, command and number behind this page is there.

## Contents

1. [Project focus](#project-focus)
2. [Architecture](#architecture)
3. [Quick start](#quick-start)
4. [Data](#data)
5. [Results](#results)
6. [Monitoring, logging and alerts](#monitoring-logging-and-alerts)
7. [API](#api)
8. [Known limitations](#known-limitations)
9. [Team, citations and licence](#team-citations-and-licence)

## Project focus

**KaizenML: small, checked improvements to the model, each one reviewed like code.**

- New DGA families keep appearing. 14 families are held out as stand-ins for malware that does not
  exist yet, and the retraining loop adds them in rounds.
- Each round trains a challenger and scores it against the production model (the champion) on the
  same frozen rows. The gate has seven criteria, among them: learn the new families, keep the old
  ones, raise no extra false alarms, and survive inserted hyphens. A promoted model comes back as a
  pull request that the other member reviews, and goes through CI again.
- SHAP explanations (`/explain`) are how the main weakness was found: the first model treated a
  hyphen as a sign of a benign domain, so one inserted hyphen hid malware. The final feature set
  (`v2`) makes that impossible.

Details: [Project Focus](docs/REPORT.md#project-focus) and
[Promotion gate](docs/REPORT.md#promotion-gate-milestone-2) in the report.

## Architecture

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

Every change reaches production through a reviewed pull request. CI lints, tests and builds the
image, smoke-tests it, pushes **the image it tested** to GHCR and deploys it to Render, where
`/health` shows the commit it runs. The retraining workflow fits a challenger on the next batch of
families and runs the gate; a promoted model is committed to `models/production/` through its own
pull request. The data and training pipeline is in the report's
[Architecture](docs/REPORT.md#architecture).

## Quick start

With Docker (from the report's [Quick start](docs/REPORT.md#quick-start), step 1):

```powershell
git clone https://github.com/Piranchall/DGAlert.git
cd DGAlert
docker build --build-arg GIT_SHA=$(git rev-parse --short HEAD) -t dgalert:local .
docker run --rm -d -p 8000:8000 --name dgalert dgalert:local
curl.exe http://127.0.0.1:8000/health
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{\"domain\": \"moiqidfvjjhjmndqp.in\"}'
```

```bash
git clone https://github.com/Piranchall/DGAlert.git
cd DGAlert
docker build --build-arg GIT_SHA=$(git rev-parse --short HEAD) -t dgalert:local .
docker run --rm -d -p 8000:8000 --name dgalert dgalert:local
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"domain": "moiqidfvjjhjmndqp.in"}'
```

`/predict` returns `"label": "dga"`. Without Docker (Python 3.13, the committed model, no data
needed):

```powershell
py -3.13 -m venv venv
venv\Scripts\python -m pip install -r requirements.txt
venv\Scripts\python -m uvicorn src.app:app
```

The full walkthrough (monitoring, CI, deployment, rollback, retraining) is the report's
[Quick start](docs/REPORT.md#quick-start); the tests are in [Tests](docs/REPORT.md#tests).

## Data

- **UMUDGA** (Zago et al., 2020): 46 usable DGA families, 3,000 names each, **138,000 malware
  names**. It is a fixed research dataset: no live malware feed is freely available.
- **Tranco** (list `746WX`): **96,000 benign domains**, spread evenly over the ten 100k-rank bands
  of the top 1M. Tranco publishes a new list every day; we use one fixed list.
- **14 families are held out** (matsnu, nymaim, banjori, sisron, simda, dyre, padcrypt, shiotob,
  necurs, qakbot, tinba, murofet_v1/v2/v3) and never used in the first model's training. 32
  families train it. The split is grouped by second-level label, so no label is in two splits.
- **The frozen evaluation set** (46,800 rows: 19,144 benign and 27,656 DGA) is the first model's
  `test_seen` plus fixed slices of the held-out families. Its SHA-256 is committed, and every round
  scores champion and challenger on exactly these rows.

Source: `data/sample/SAMPLE_INFO.md`, `reports/eval_frozen.json`. Details:
[Data](docs/REPORT.md#data).

## Results

**The first model and the production model, on the frozen evaluation set (46,800 rows):**

| Model | Accuracy | ROC-AUC | Recall | False-positive rate |
|---|---|---|---|---|
| First model (M1: gb `20261105_062411`, threshold 0.5) | 0.8712 | 0.9360 | 0.8558 | 0.1066 |
| Production (round 3: hgb `20261201_171838`, `v2`, threshold 0.621) | 0.8775 | 0.9598 | 0.8599 | 0.0970 |

Source: M1 is the champion in `reports/retrain/baseline_run46674015899.json`; production is the
challenger in `reports/retrain/round_3_run46701309508.json` (also `reports/production_model.json`);
class counts from `reports/eval_frozen.json`. The gate reports do not store accuracy, so it is
computed: accuracy = (recall × 27,656 + (1 − FPR) × 19,144) / 46,800.

**Recall on the five phased-in families:**

| Family | First model | Production | Added in |
|---|---|---|---|
| matsnu | 0.0560 | 0.7997 | round 1 |
| nymaim | 0.2053 | 0.4795 | round 2 |
| simda | 0.4288 | 0.7223 | round 2 |
| dyre | 0.6446 | 1.0000 | round 3 |
| shiotob | 0.7238 | 0.9746 | round 3 |

Source: `reports/retrain/summary.md` (frozen set; columns M1 and #5).

**Five real retraining rounds, four promoted:**

| # | Round | Decision | Seen F1 | FPR | Hyphen-robust |
|---|---|---|---|---|---|
| 1 | round 1 (matsnu), 26 Nov | rejected: false-positive rate | 0.8850 | 0.1235 | not measured |
| 2 | robustness baseline (`v2` features), 1 Dec | promoted | 0.8754 | 0.0916 | 1.0 |
| 3 | round 1 (matsnu), 1 Dec | promoted | 0.8718 | 0.0926 | 1.0 |
| 4 | round 2 (nymaim, simda), 1 Dec | promoted | 0.8664 | 0.0949 | 1.0 |
| 5 | round 3 (dyre, shiotob), 1 Dec | promoted | 0.8653 | 0.0970 | 1.0 |

Source: `reports/retrain/summary.md`. "Hyphen-robust" is the share of detected DGA names still
detected after 1, 2 and 3 inserted hyphens (the first model: 0.0). What the gate could not see is
in [What the rounds showed](docs/REPORT.md#what-the-rounds-showed).

## Monitoring, logging and alerts

- **Live drift signal (`/stats`):** a population stability index (PSI) of the last 500 in-scope
  predictions against the served model's reference. The alert switches on at PSI 0.2 and off below
  0.1. The drift demo moves it from 0.0580 (normal traffic) to 1.2740 (half DGA traffic). Source:
  [`GET /stats`](docs/REPORT.md#get-stats).
- **Evidently drift report (offline):** `DataDriftPreset` on the 15 features against the training
  data finds **0 of 15** features drifted for traffic like the training families and **13 of 15**
  when half the rows are matsnu, nymaim and simda. Source: `reports/drift/evidently_summary.json`;
  [Evidently drift report](docs/REPORT.md#evidently-drift-report).
- **Logs:** one JSON line per request (method, path, status, latency, label, P(dga); never the
  domain) and one WARNING line each time the drift alert switches. Read them in Render's Logs or
  with `docker logs dgalert`.
- **Alerts:** the `drift-alert.yml` workflow reads `/stats` every 6 hours. When the alert is on, it
  opens a "Drift alert" issue that emails both members and fails the run. It was tested end to end
  on the live service (issue #90). The drift window resets when the free instance restarts, so the
  check only sees predictions since then. Source:
  [Logging and alerts](docs/REPORT.md#logging-and-alerts).

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/predict` | `label` (`benign` or `dga`) and P(dga) for one domain |
| `POST` | `/explain` | The same, plus the top 5 SHAP feature contributions |
| `GET` | `/health` | Model status and the commit the service runs (`git_sha`) |
| `GET` | `/stats` | Request counts, latency, label counts and the drift signal |
| `GET` | `/docs` | Interactive OpenAPI docs |

Request bodies, validation and examples: [API](docs/REPORT.md#api).

## Known limitations

- **False alarms moved onto hyphenated benign domains.** Making the model hyphen-proof raised their
  false-positive rate from 0.0% (M1) to 21.9% (round 3), while other benign domains fell from 11.8%
  to 8.4% (`reports/final/subgroup_fpr.json`). No gate criterion watches this subgroup.
- **The gate compares each round only with the current champion.** Each round stayed within its
  limit, but seen F1 drifted from 0.8891 (M1) to 0.8653 in total (M1's from the champion in
  `reports/retrain/baseline_run46674015899.json`, round 3's from `reports/retrain/summary.json`).
- **Lexical features only.** The model sees the name, not DNS traffic, registration data or timing;
  dynamic-DNS families are out of scope.
- **Single seed, fixed data.** The results come from one split and one seed, on a fixed sample of
  UMUDGA and one Tranco list.

All limitations, with what each fix would need:
[Known limitations and possible improvements](docs/REPORT.md#known-limitations-and-possible-improvements).

## Team, citations and licence

- **Team:** Piranchal Mukesh (29050) and Muhammad Hussain (28985). Who did what, PR by PR:
  [CONTRIBUTION.md](CONTRIBUTION.md). How AI tools were used: [AI_USAGE.md](AI_USAGE.md).
- **Operations:** [RUNBOOK.md](RUNBOOK.md) (deploy, rollback, drift alert). Changes since the
  proposal: [docs/CHANGES_SINCE_PROPOSAL.md](docs/CHANGES_SINCE_PROPOSAL.md).
- **Citations:** UMUDGA (Zago, Gil Pérez, Martínez Pérez, *Data in Brief* 30, 2020,
  [10.1016/j.dib.2020.105400](https://doi.org/10.1016/j.dib.2020.105400)); Tranco (Le Pochat et
  al., *NDSS* 2019, list [`746WX`](https://tranco-list.eu/list/746WX/1000000)); SHAP (Lundberg and
  Lee, *NeurIPS* 2017); SCOWL, tldextract, scikit-learn, MLflow and FastAPI. Full references:
  [Citations](docs/REPORT.md#citations).
- **Licence:** MIT, see [LICENSE](LICENSE).
