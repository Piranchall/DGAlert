"""Tests for src.gate: promote, and reject on each criterion separately.

Most tests use lookup models on a synthetic frozen eval set: every row has unique feature values,
and a model predicts dga exactly for the rows it was given, so each test controls which rows each
model gets right and fails one criterion while the others pass. One end-to-end test trains two
small real models on data/sample.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingClassifier

from src import config
from src import gate as gate_module
from src import metrics as metrics_module
from src.features import FEATURE_NAMES, extract_features
from src.gate import BaselineRefusedError, committed_sha256, decide, write_decision
from src.model_loader import ModelInfo
from src.prepare_retrain import content_hash

GROUP_SIZES = {"benign": 200, "fam_a": 200, "matsnu": 100, "nymaim": 100}
NEW, PRIOR = ["matsnu"], ["nymaim"]
CRITERIA = [
    "frozen_eval_hash",
    "new_family_recall",
    "seen_f1",
    "false_positive_rate",
    "prior_family_recall",
    "sanity_domains",
    "hyphen_robustness",
]


def features_key(values) -> tuple[float, ...]:
    return tuple(float(v) for v in values)


SANITY_KEYS = {
    domain: (features_key(extract_features(domain)), label)
    for domain, label in config.SANITY_DOMAINS
}


class LookupModel:
    """P(dga) = 1 for the feature rows in dga_keys, else 0 (scikit-learn predict_proba shape).

    Hyphen probes (criterion 7) are real v1 features of hyphenated synthetic labels, which match no
    key: a robust model flags every row with 1 to 3 hyphens (the synthetic rows have hyphen_count
    above 1,000,000), a non-robust one none of them.
    """

    def __init__(self, dga_keys: set[tuple[float, ...]], robust: bool = True) -> None:
        self.dga_keys = dga_keys
        self.robust = robust

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        hyphens = x["hyphen_count"].to_numpy() if "hyphen_count" in x else np.zeros(len(x))
        p = np.array(
            [
                1.0 if features_key(row) in self.dga_keys or (self.robust and 1 <= h <= 3) else 0.0
                for row, h in zip(x.to_numpy(), hyphens, strict=True)
            ]
        )
        return np.column_stack([1 - p, p])


def synthetic_eval() -> pd.DataFrame:
    """Frozen-eval-like frame; every row has unique feature values (row id + column offset)."""
    rows, i = [], 0
    for family, n in GROUP_SIZES.items():
        for _ in range(n):
            label = "benign" if family == "benign" else "dga"
            features = [1_000_000 + i * 100 + c for c in range(len(FEATURE_NAMES))]
            rows.append([f"row{i}.com", f"row{i}", family, label, *features])
            i += 1
    return pd.DataFrame(rows, columns=["domain", "sld", "family", "label", *FEATURE_NAMES])


EVAL = synthetic_eval()
EVAL_HASH = content_hash(EVAL)


def model(
    benign_fp: int = 10,
    seen_tp: int = 180,
    new_tp: int = 10,
    prior_tp: int = 80,
    sanity_ok: bool = True,
    robust: bool = True,
) -> LookupModel:
    """A model flagging the first N rows of each group as dga (counts out of GROUP_SIZES)."""
    keys: set[tuple[float, ...]] = set()
    for family, n in (
        ("benign", benign_fp),
        ("fam_a", seen_tp),
        ("matsnu", new_tp),
        ("nymaim", prior_tp),
    ):
        rows = EVAL[EVAL["family"] == family].head(n)
        keys |= {features_key(r) for r in rows[FEATURE_NAMES].to_numpy()}
    for domain, (key, label) in SANITY_KEYS.items():
        wrong = not sanity_ok and domain == "google.com"
        if (label == "dga") != wrong:
            keys.add(key)
    return LookupModel(keys, robust)


CHAMPION = model()


V1 = ModelInfo("v1", 0.5, tuple(FEATURE_NAMES))  # how the M1 models are scored
BOTH_V1 = {"champion_info": V1, "challenger_info": V1}


def run(challenger: LookupModel, prior: list[str] | None = None, **kwargs) -> dict:
    return decide(
        CHAMPION,
        challenger,
        EVAL,
        NEW,
        PRIOR if prior is None else prior,
        expected_sha256=kwargs.get("expected_sha256", EVAL_HASH),
        **BOTH_V1,
    )


def reason(decision: dict, name: str) -> dict:
    return next(r for r in decision["reasons"] if r["name"] == name)


# ---------------------------------------------------------------------------
# Promote, and reject on each criterion separately
# ---------------------------------------------------------------------------


def test_promotes_a_better_challenger() -> None:
    decision = run(model(new_tp=50))
    assert decision["promote"] is True
    assert decision["failed"] == []
    assert [r["name"] for r in decision["reasons"]] == CRITERIA
    new = reason(decision, "new_family_recall")
    assert (new["champion"], new["challenger"], new["delta"]) == (0.1, 0.5, 0.4)


def test_threshold_free_metrics_are_reported_but_not_criteria() -> None:
    decision = run(model(new_tp=50))
    assert [r["name"] for r in decision["reasons"]] == CRITERIA  # still exactly six
    champion = decision["metrics"]["champion"]["threshold_free"]
    # Scores are 0 or 1. matsnu vs benign: 10/100 flagged against 10/200 benign flagged, so
    # P(pos > neg) = 0.1 * 0.95 = 0.095, ties 0.1 * 0.05 + 0.9 * 0.95 = 0.86, AUC 0.095 + 0.43.
    assert champion["new_families"]["roc_auc"] == 0.525
    assert set(champion) == {"overall", "new_families", "prior_families"}
    assert set(champion["prior_families"]) == {"roc_auc", "pr_auc"}
    challenger = decision["metrics"]["challenger"]["threshold_free"]
    assert challenger["new_families"]["roc_auc"] > champion["new_families"]["roc_auc"]


def test_threshold_free_has_no_earlier_families_entry_in_round_one() -> None:
    decision = run(model(new_tp=50), prior=[])
    assert decision["metrics"]["champion"]["threshold_free"]["prior_families"] is None


def test_threshold_free_metrics_cannot_reject(monkeypatch: pytest.MonkeyPatch) -> None:
    # Even an AUC of 0 for every model and every row group leaves the decision to the six criteria.
    worst = {"roc_auc": 0.0, "pr_auc": 0.0}
    monkeypatch.setattr(gate_module, "threshold_free", lambda y, p: dict(worst))
    monkeypatch.setattr(
        gate_module, "against_benign", lambda df, p, f: {**worst, "positives": 1, "benign": 1}
    )
    decision = run(model(new_tp=50))
    assert decision["promote"] is True
    assert decision["failed"] == []
    assert decision["metrics"]["challenger"]["threshold_free"]["overall"] == worst


@pytest.mark.parametrize(
    ("criterion", "challenger", "expected_sha256"),
    [
        ("frozen_eval_hash", model(new_tp=50), "0" * 64),
        ("new_family_recall", model(new_tp=11), None),  # +0.01 < +0.02
        ("seen_f1", model(new_tp=50, seen_tp=170), None),  # F1 0.9231 -> 0.8947
        ("false_positive_rate", model(new_tp=50, benign_fp=12), None),  # 0.05 -> 0.06
        ("prior_family_recall", model(new_tp=50, prior_tp=77), None),  # 0.80 -> 0.77
        ("sanity_domains", model(new_tp=50, sanity_ok=False), None),  # google.com flagged
        ("hyphen_robustness", model(new_tp=50, robust=False), None),  # 0.0 after hyphens
    ],
)
def test_rejects_on_each_criterion_alone(
    criterion: str, challenger: LookupModel, expected_sha256: str | None
) -> None:
    decision = run(challenger, expected_sha256=expected_sha256 or EVAL_HASH)
    assert decision["promote"] is False
    assert decision["failed"] == [criterion]
    assert reason(decision, criterion)["message"]


def test_rejection_lists_every_failed_criterion() -> None:
    decision = run(model(new_tp=10, benign_fp=40, sanity_ok=False))
    assert decision["failed"] == [
        "new_family_recall",
        "seen_f1",
        "false_positive_rate",
        "sanity_domains",
    ]
    sanity = reason(decision, "sanity_domains")
    assert "google.com" in sanity["message"]
    assert (sanity["champion"], sanity["challenger"]) == ("6/6", "5/6")


# ---------------------------------------------------------------------------
# Boundaries (inclusive)
# ---------------------------------------------------------------------------


def test_new_family_recall_gain_of_exactly_the_threshold_passes() -> None:
    assert reason(run(model(new_tp=12)), "new_family_recall")["passed"]  # 0.10 -> 0.12
    assert not reason(run(model(new_tp=11)), "new_family_recall")["passed"]


def test_fpr_rise_of_exactly_the_threshold_passes() -> None:
    assert reason(run(model(new_tp=50, benign_fp=11)), "false_positive_rate")["passed"]  # +0.005
    assert not reason(run(model(new_tp=50, benign_fp=12)), "false_positive_rate")["passed"]


def test_prior_recall_drop_of_exactly_the_threshold_passes() -> None:
    assert reason(run(model(new_tp=50, prior_tp=78)), "prior_family_recall")["passed"]  # -0.02
    assert not reason(run(model(new_tp=50, prior_tp=77)), "prior_family_recall")["passed"]


def test_seen_f1_small_drop_passes() -> None:
    within = reason(run(model(new_tp=50, seen_tp=177)), "seen_f1")  # 0.9231 -> 0.9147
    assert within["passed"] and -config.GATE_MAX_SEEN_F1_DROP <= within["delta"] < 0
    assert not reason(run(model(new_tp=50, seen_tp=175)), "seen_f1")["passed"]


def test_thresholds_from_config() -> None:
    assert config.GATE_MIN_NEW_FAMILY_RECALL_GAIN == 0.02
    assert config.GATE_MAX_SEEN_F1_DROP == 0.01
    assert config.GATE_MAX_FPR_RISE == 0.005
    assert config.GATE_MAX_PRIOR_RECALL_DROP == 0.02
    thresholds = run(model(new_tp=50))["thresholds"]
    assert thresholds["max_prior_family_recall_drop"] == config.GATE_MAX_PRIOR_RECALL_DROP


# ---------------------------------------------------------------------------
# Prior families (the sixth criterion)
# ---------------------------------------------------------------------------


def test_prior_family_criterion_passes_when_there_are_none() -> None:
    # Round 1: nothing was phased in earlier. Even a collapse on nymaim does not count then.
    decision = run(model(new_tp=50, prior_tp=0), prior=[])
    prior = reason(decision, "prior_family_recall")
    assert prior["passed"] and prior["champion"] is None and prior["challenger"] is None
    assert "no families phased in" in prior["message"]
    assert decision["promote"] is True


def test_prior_family_collapse_is_invisible_to_seen_f1() -> None:
    # Why the sixth criterion exists: earlier families are held out, so not in the seen-F1 rows.
    # Losing one completely leaves seen F1 unchanged; only the sixth criterion catches it.
    decision = run(model(new_tp=50, prior_tp=0))
    assert decision["failed"] == ["prior_family_recall"]
    assert reason(decision, "seen_f1")["delta"] == 0.0
    overall = decision["metrics"]
    assert overall["challenger"]["overall"]["f1"] < overall["champion"]["overall"]["f1"]


# ---------------------------------------------------------------------------
# Scored on the rows, never on stored numbers; configuration errors
# ---------------------------------------------------------------------------


def test_stored_metrics_are_ignored() -> None:
    challenger = model(new_tp=10)
    challenger.f1_seen = 1.0  # what a stored-number comparison would read
    challenger.recall_future = 1.0
    assert run(challenger)["failed"] == ["new_family_recall"]


def test_default_expected_hash_is_the_committed_one() -> None:
    committed = json.loads(config.EVAL_FROZEN_REPORT_PATH.read_text(encoding="utf-8"))
    assert committed_sha256() == committed["sha256"]
    # synthetic set: other hash
    decision = decide(CHAMPION, model(new_tp=50), EVAL, NEW, PRIOR, **BOTH_V1)
    assert decision["failed"] == ["frozen_eval_hash"]
    assert decision["eval_frozen"]["expected_sha256"] == committed["sha256"]


@pytest.mark.parametrize(
    ("new", "prior", "message"),
    [
        ([], [], "new_families is empty"),
        (["simda"], [], "no DGA rows"),
        (["matsnu"], ["simda"], "no DGA rows"),
        (["matsnu"], ["matsnu"], "both new and phased in earlier"),
    ],
)
def test_configuration_errors_raise(new: list[str], prior: list[str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        decide(CHAMPION, CHAMPION, EVAL, new, prior, expected_sha256=EVAL_HASH, **BOTH_V1)


def test_decision_json_is_deterministic(tmp_path: Path) -> None:
    first, second = run(model(new_tp=50)), run(model(new_tp=50))
    assert first == second
    path = tmp_path / "gate" / "decision.json"
    write_decision(first, path)
    assert json.loads(path.read_text(encoding="utf-8")) == first
    metrics = first["metrics"]
    assert set(metrics) == {"champion", "challenger"}
    assert set(metrics["champion"]["per_family_recall"]) == set(GROUP_SIZES)
    assert set(metrics["champion"]["overall"]) == {"precision", "recall", "f1"}


# ---------------------------------------------------------------------------
# End to end: two small real models on data/sample
# ---------------------------------------------------------------------------


def featurized(domains: pd.DataFrame) -> pd.DataFrame:
    x = pd.DataFrame([extract_features(d) for d in domains["domain"]], columns=FEATURE_NAMES)
    return pd.concat([domains.reset_index(drop=True), x], axis=1)


def test_end_to_end_with_real_models() -> None:
    benign = pd.read_csv(config.TRANCO_SAMPLE_PATH).sample(300, random_state=config.SEED)
    dga = pd.read_csv(config.UMUDGA_SAMPLE_PATH)
    seen = dga[dga["family"].isin(["chinad", "locky", "ramnit"])].sample(300, random_state=1)
    matsnu = dga[dga["family"] == "matsnu"].sample(300, random_state=2)
    rows = pd.concat(
        [
            benign[["domain"]].assign(family="benign", label="benign"),
            seen[["domain", "family"]].assign(label="dga"),
            matsnu[["domain", "family"]].assign(label="dga"),
        ],
        ignore_index=True,
    )
    data = featurized(rows).assign(sld=lambda d: d["domain"].str.split(".").str[0])
    # Halves: even rows train, odd rows evaluate. matsnu training rows only go to the challenger.
    train, eval_frozen = data.iloc[::2], data.iloc[1::2].reset_index(drop=True)
    old = train[train["family"] != "matsnu"]
    params = {"n_estimators": 20, "max_depth": 2, "random_state": config.SEED}
    champion = GradientBoostingClassifier(**params).fit(old[FEATURE_NAMES], old["label"] == "dga")
    challenger = GradientBoostingClassifier(**params).fit(
        train[FEATURE_NAMES], train["label"] == "dga"
    )

    decision = decide(
        champion,
        challenger,
        eval_frozen,
        ["matsnu"],
        [],
        expected_sha256=content_hash(eval_frozen),
        **BOTH_V1,
    )
    new = reason(decision, "new_family_recall")
    assert new["challenger"] > new["champion"]
    assert decision["eval_frozen"]["rows"] == len(eval_frozen)
    assert [r["name"] for r in decision["reasons"]] == CRITERIA
    # The gate's number is the challenger's own predictions on these rows.
    matsnu_rows = eval_frozen.loc[eval_frozen["family"] == "matsnu", FEATURE_NAMES]
    proba = challenger.predict_proba(matsnu_rows)[:, 1]
    assert new["challenger"] == round(float((proba >= config.DGA_THRESHOLD).mean()), 6)


# ---------------------------------------------------------------------------
# ROC and PR curve points with each model's operating point (F1, reported only)
# ---------------------------------------------------------------------------


def test_curves_are_reported_with_each_models_operating_point() -> None:
    decision = run(model(new_tp=50))
    champion = decision["metrics"]["champion"]["curves"]
    challenger = decision["metrics"]["challenger"]["curves"]
    # Champion: 10 of 200 benign flagged; 180 + 10 + 80 of 400 DGA rows; 10 of 100 matsnu rows.
    assert champion["overall"]["operating_point"] == {"threshold": 0.5, "fpr": 0.05, "tpr": 0.675}
    assert champion["new_families"]["operating_point"] == {
        "threshold": 0.5,
        "fpr": 0.05,
        "tpr": 0.1,
    }
    assert challenger["new_families"]["operating_point"]["tpr"] == 0.5
    for part in ("overall", "new_families"):
        roc, pr = challenger[part]["roc"], challenger[part]["pr"]
        assert (roc["fpr"][0], roc["tpr"][0]) == (0.0, 0.0)
        assert (roc["fpr"][-1], roc["tpr"][-1]) == (1.0, 1.0)
        assert len(roc["fpr"]) == len(roc["tpr"]) and len(pr["recall"]) == len(pr["precision"])
    json.dumps(decision, allow_nan=False)  # valid JSON: no inf thresholds


def test_curves_have_about_100_points_and_are_deterministic() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 5000)
    p = np.clip(rng.normal(0.35 + 0.3 * y, 0.2), 0, 1)
    first = metrics_module.curves(y, p, 0.5)
    assert first == metrics_module.curves(y, p, 0.5)
    assert 90 <= len(first["roc"]["fpr"]) <= metrics_module.CURVE_POINTS
    assert 90 <= len(first["pr"]["recall"]) <= metrics_module.CURVE_POINTS
    assert first["roc"]["fpr"] == sorted(first["roc"]["fpr"])  # thinning keeps the curve order
    assert first["operating_point"]["tpr"] == round(float((p[y == 1] >= 0.5).mean()), 6)


def test_curves_are_none_for_one_class_and_for_a_round_without_new_families() -> None:
    assert metrics_module.curves(np.zeros(5), np.linspace(0, 1, 5), 0.5) is None
    # F3's robustness baseline round has no new families: no curve, no error.
    scores = gate_module.score(CHAMPION, V1, EVAL, [], PRIOR)
    assert scores["curves"]["new_families"] is None
    assert scores["curves"]["overall"] is not None


def test_curves_never_change_the_decision(monkeypatch: pytest.MonkeyPatch) -> None:
    challenger = model(new_tp=50)
    with_curves = run(challenger)
    monkeypatch.setattr(gate_module, "curves", lambda *args, **kwargs: None)
    without = run(challenger)
    assert without["reasons"] == with_curves["reasons"]
    assert without["promote"] == with_curves["promote"]


# ---------------------------------------------------------------------------
# Criterion 7 (hyphen robustness) and the robustness baseline round (F3)
# ---------------------------------------------------------------------------

BASELINE_CRITERIA = [
    "frozen_eval_hash",
    "robustness_baseline",
    "seen_f1",
    "false_positive_rate",
    "prior_family_recall",
    "sanity_domains",
    "hyphen_robustness",
]
FRAGILE_CHAMPION = model(robust=False)  # like the v1 models: one hyphen hides every detection


def baseline(champion: LookupModel, challenger: LookupModel, **kwargs) -> dict:
    return decide(
        champion,
        challenger,
        EVAL,
        [],
        PRIOR,
        expected_sha256=EVAL_HASH,
        kind="robustness_baseline",
        **BOTH_V1,
        **kwargs,
    )


def test_criterion_7_passes_and_reports_the_champion_alongside() -> None:
    decision = decide(
        FRAGILE_CHAMPION, model(new_tp=50), EVAL, NEW, PRIOR, expected_sha256=EVAL_HASH, **BOTH_V1
    )
    assert decision["promote"] is True
    r = reason(decision, "hyphen_robustness")
    assert (r["champion"], r["challenger"], r["threshold"]) == (0.0, 1.0, 0.9)
    assert "1.0000 / 1.0000 / 1.0000" in r["message"] and "champion 0.0000" in r["message"]
    challenger = decision["metrics"]["challenger"]["hyphen_robustness"]
    # its own detected seen-family DGA rows: 180 fam_a rows (held-out families never count)
    assert (challenger["detected"], challenger["sampled"]) == (180, 180)
    assert set(challenger["by_k"]) == {"1", "2", "3"}
    assert all(v["skipped"] == 0 for v in challenger["by_k"].values())
    assert decision["thresholds"]["hyphen_robustness_min"] == config.HYPHEN_ROBUSTNESS_MIN


def test_criterion_7_fails_for_a_fragile_challenger() -> None:
    decision = run(model(new_tp=50, robust=False))
    assert decision["failed"] == ["hyphen_robustness"]
    assert reason(decision, "hyphen_robustness")["challenger"] == 0.0


def test_criterion_7_uses_a_seeded_sample_of_the_configured_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "HYPHEN_ROBUSTNESS_SAMPLE", 50)
    first = run(model(new_tp=50))["metrics"]["challenger"]["hyphen_robustness"]
    assert (first["detected"], first["sampled"]) == (180, 50)
    assert run(model(new_tp=50))["metrics"]["challenger"]["hyphen_robustness"] == first


def test_robustness_baseline_promotes_when_only_the_challenger_is_robust() -> None:
    decision = baseline(FRAGILE_CHAMPION, model(seen_tp=175))  # seen F1 drops by 0.014
    assert decision["kind"] == "robustness_baseline"
    assert [r["name"] for r in decision["reasons"]] == BASELINE_CRITERIA
    assert decision["promote"] is True, decision["failed"]
    assert reason(decision, "seen_f1")["threshold"] == 0.02
    assert decision["thresholds"]["max_seen_f1_drop"] == 0.02
    assert decision["new_families"] == []
    assert decision["metrics"]["challenger"]["curves"]["new_families"] is None


def test_robustness_baseline_rejects_a_challenger_that_is_not_robust() -> None:
    decision = baseline(FRAGILE_CHAMPION, model(robust=False))
    assert decision["promote"] is False
    assert decision["failed"] == ["robustness_baseline", "hyphen_robustness"]


def test_robustness_baseline_still_rejects_on_the_other_criteria() -> None:
    decision = baseline(FRAGILE_CHAMPION, model(benign_fp=12))  # FPR 0.05 -> 0.06
    assert decision["failed"] == ["false_positive_rate"]
    decision = baseline(FRAGILE_CHAMPION, model(seen_tp=165))  # seen F1 drop 0.04 > 0.02
    assert decision["failed"] == ["seen_f1"]


def test_robustness_baseline_is_refused_when_the_champion_already_passes() -> None:
    with pytest.raises(BaselineRefusedError, match="champion already passes criterion 7"):
        baseline(model(robust=True), model(seen_tp=175))


def test_the_0_02_seen_f1_tolerance_applies_to_the_baseline_kind_only() -> None:
    challenger = model(new_tp=50, seen_tp=175)  # seen F1 0.9231 -> 0.9091
    phase_in = run(challenger)
    assert phase_in["failed"] == ["seen_f1"]
    assert reason(phase_in, "seen_f1")["threshold"] == 0.01
    assert "seen_f1" not in baseline(FRAGILE_CHAMPION, model(seen_tp=175))["failed"]


@pytest.mark.parametrize(
    ("new", "kind", "message"),
    [
        (["matsnu"], "robustness_baseline", "adds no families"),
        ([], "phase_in", "new_families is empty"),
        (["matsnu"], "retune", "unknown round kind"),
    ],
)
def test_kind_and_families_must_match(new: list[str], kind: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        decide(
            FRAGILE_CHAMPION,
            model(),
            EVAL,
            new,
            PRIOR,
            expected_sha256=EVAL_HASH,
            kind=kind,
            **BOTH_V1,
        )


# ---------------------------------------------------------------------------
# Bootstrap intervals (F4, reported only)
# ---------------------------------------------------------------------------


def test_bootstrap_intervals_are_reported_with_the_gates_point_values() -> None:
    decision = run(model(new_tp=50))
    bootstrap = decision["bootstrap"]
    assert (bootstrap["resamples"], bootstrap["confidence"]) == (1000, 0.95)
    for name in ("seen_f1", "false_positive_rate", "new_family_recall"):
        m = bootstrap["metrics"][name]
        assert m["champion"]["point"] == decision["metrics"]["champion"][name]
        assert m["challenger"]["point"] == decision["metrics"]["challenger"][name]
        assert m["champion"]["low"] <= m["champion"]["point"] <= m["champion"]["high"]
    new = bootstrap["metrics"]["new_family_recall"]["difference"]
    assert new["point"] == 0.4 and new["within_noise"] is False  # 0.1 -> 0.5 on 100 rows
    json.dumps(decision, allow_nan=False)
    assert "pred" not in decision["metrics"]["champion"]  # per-row predictions stay internal
    assert run(model(new_tp=50))["bootstrap"] == bootstrap  # deterministic


def test_bootstrap_never_changes_the_decision(monkeypatch: pytest.MonkeyPatch) -> None:
    challenger = model(new_tp=50, benign_fp=12)
    with_bootstrap = run(challenger)
    monkeypatch.setattr(gate_module, "bootstrap_for", lambda *args, **kwargs: None)
    without = run(challenger)
    assert without["reasons"] == with_bootstrap["reasons"]
    assert without["failed"] == with_bootstrap["failed"] == ["false_positive_rate"]


def test_bootstrap_has_no_new_family_recall_in_a_baseline_round() -> None:
    decision = baseline(FRAGILE_CHAMPION, model(seen_tp=175))
    m = decision["bootstrap"]["metrics"]
    assert m["new_family_recall"]["difference"] is None
    assert m["seen_f1"]["difference"]["point"] == reason(decision, "seen_f1")["delta"]
