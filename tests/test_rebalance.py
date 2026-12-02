"""F9: src.subgroups, the class weight in src.retrain, and scripts/explore_rebalance.py.

The exploration runs on a tiny processed folder built from data/sample; it must never open the
frozen evaluation set (a poisoned copy is there, and every way of reading it is patched to fail).
"""

import builtins
import copy
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import explore_rebalance as er
from src import config, subgroups
from src.features import second_level_label
from src.retrain import fit_challenger

SMALL_HGB = {"max_iter": 20, "early_stopping": False, "random_state": config.SEED}
FORBIDDEN = "eval_frozen"


# ---------------------------------------------------------------------------
# src.subgroups
# ---------------------------------------------------------------------------


def test_is_hyphenated_on_hand_made_rows() -> None:
    slds = pd.Series(["wedding-muscle", "google", "a-b-c", "teco", "x--y"])
    assert subgroups.is_hyphenated(slds).tolist() == [True, False, True, False, True]


def test_subgroup_fpr_on_hand_made_rows() -> None:
    reference = np.array([True, False, False, False, False])  # 1 of 5 benign rows flagged
    model = np.array([True, True, True, False, False])  # 3 of 5
    result = subgroups.subgroup_fpr(reference, model)
    assert (result["rows"], result["flagged"]) == (5, 3)
    assert result["false_positive_rate"]["point"] == 0.6
    assert result["difference_from_reference"]["point"] == 0.4
    same = subgroups.subgroup_fpr(reference, reference)["difference_from_reference"]
    assert same == {"point": 0.0, "low": 0.0, "high": 0.0, "within_noise": True}


# ---------------------------------------------------------------------------
# The class weight reaches the model
# ---------------------------------------------------------------------------


def tiny_rows() -> pd.DataFrame:
    labels = ["google", "wikipedia", "github", "qxxsoxcwrcplo", "moiqidfvjjhjmndqp", "abcxyzqwr"]
    return pd.DataFrame({"sld": labels * 5, "label": ["benign"] * 3 * 5 + ["dga"] * 3 * 5})


def test_class_weight_from_config_reaches_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    assert config.RETRAIN_CLASS_WEIGHT is None  # F10 switches it, only if F9 chose W
    unweighted = fit_challenger(tiny_rows(), SMALL_HGB, "v2")
    assert unweighted.class_weight is None
    monkeypatch.setattr(config, "RETRAIN_CLASS_WEIGHT", "balanced")
    weighted = fit_challenger(tiny_rows(), SMALL_HGB, "v2")
    assert weighted.class_weight == "balanced"
    explicit = fit_challenger(tiny_rows(), SMALL_HGB, "v2", class_weight=None)
    assert explicit.class_weight is None  # an explicit None overrides the config


# ---------------------------------------------------------------------------
# The declared rule, each condition failing on its own
# ---------------------------------------------------------------------------


def option(seen_f1=0.87, recall=0.70, robustness=(1.0, 1.0, 1.0), wrong=()) -> dict:
    return {
        "seen_f1": seen_f1,
        "half_b_recall_pooled": recall,
        "robustness": dict(zip(("1", "2", "3"), robustness, strict=True)),
        "sanity_wrong": list(wrong),
    }


U = option()
GOOD_FPR = {"U": 0.19, "W": 0.16}  # falls by 0.03


def test_rule_chooses_w_when_all_conditions_hold() -> None:
    decision = er.decide(U, option(seen_f1=0.861, recall=0.681), GOOD_FPR)
    assert decision["chosen"] == "W"
    assert all(c["passed"] for c in decision["conditions"])


def test_rule_accepts_each_boundary_exactly() -> None:
    w = option(seen_f1=0.86, recall=0.68, robustness=(0.9, 0.9, 0.9))
    assert er.decide(U, w, {"U": 0.19, "W": 0.17})["chosen"] == "W"


@pytest.mark.parametrize(
    ("w", "fpr", "failing"),
    [
        (option(), {"U": 0.19, "W": 0.18}, 0),  # hyphenated FPR falls by only 0.01
        (option(seen_f1=0.859), GOOD_FPR, 1),  # seen F1 drops by 0.011
        (option(recall=0.679), GOOD_FPR, 2),  # pooled recall drops by 0.021
        (option(robustness=(1.0, 0.89, 1.0)), GOOD_FPR, 3),  # robustness below 0.90 at k = 2
        (option(wrong=("google.com",)), GOOD_FPR, 4),  # a sanity domain wrong
    ],
)
def test_rule_keeps_u_when_one_condition_fails(w: dict, fpr: dict, failing: int) -> None:
    decision = er.decide(U, w, fpr)
    assert decision["chosen"] == "U"
    assert [i for i, c in enumerate(decision["conditions"]) if not c["passed"]] == [failing]


def test_the_committed_report_follows_the_rule() -> None:
    report = json.loads(config.REBALANCE_OPTIONS_REPORT_PATH.read_text(encoding="utf-8"))
    fpr = {name: report["subgroups"]["hyphenated"][name]["point"] for name in ("U", "W")}
    options = copy.deepcopy(report["options"])
    assert er.decide(options["U"], options["W"], fpr) == report["decision"]
    assert report["rule"] == er.RULE
    md = config.REBALANCE_OPTIONS_REPORT_PATH.with_suffix(".md").read_text(encoding="utf-8")
    assert md.replace("\r\n", "\n") == er.markdown(report)


# ---------------------------------------------------------------------------
# The script on a tiny processed folder: never the frozen evaluation set, deterministic
# ---------------------------------------------------------------------------


def rows_of(domains: pd.Series, family: str, label: str) -> pd.DataFrame:
    return pd.DataFrame(
        {"sld": domains.map(second_level_label), "family": family, "label": label}
    ).reset_index(drop=True)


@pytest.fixture(scope="module")
def processed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    benign = pd.read_csv(config.TRANCO_SAMPLE_PATH).sample(700, random_state=31)["domain"]
    dga = pd.read_csv(config.UMUDGA_SAMPLE_PATH)

    def family(name: str, n: int) -> pd.Series:
        return dga[dga["family"] == name].sample(n, random_state=32)["domain"]

    seen = pd.concat(
        [rows_of(family(f, 150), f, "dga") for f in ("chinad", "locky", "suppobox_1")],
        ignore_index=True,
    ).sample(frac=1, random_state=33)
    out = tmp_path_factory.mktemp("processed")
    pd.concat(
        [rows_of(benign.iloc[:450], "benign", "benign"), seen.iloc[:300]], ignore_index=True
    ).to_parquet(out / config.TRAIN_FIT_PATH.name, index=False)
    pd.concat(
        [rows_of(benign.iloc[450:], "benign", "benign"), seen.iloc[300:]], ignore_index=True
    ).to_parquet(out / config.VALIDATION_PATH.name, index=False)
    pd.concat(
        [rows_of(family(f, 60), f, "dga") for f in er.PHASE_IN_FAMILIES], ignore_index=True
    ).to_parquet(out / config.PHASE_IN_POOL_PATH.name, index=False)
    (out / config.EVAL_FROZEN_PATH.name).write_bytes(b"poisoned: must never be read")
    return out


@pytest.fixture
def guarded(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []
    real_read_parquet, real_open = pd.read_parquet, builtins.open
    real_read_bytes, real_read_text = Path.read_bytes, Path.read_text

    def check(path) -> None:
        seen.append(str(path))
        if FORBIDDEN in str(path):
            raise AssertionError(f"the script opened {path}")

    def read_parquet(path, *args, **kwargs):
        check(path)
        return real_read_parquet(path, *args, **kwargs)

    def open_(file, *args, **kwargs):
        check(file)
        return real_open(file, *args, **kwargs)

    def read_bytes(self):
        check(self)
        return real_read_bytes(self)

    def read_text(self, *args, **kwargs):
        check(self)
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", read_parquet)
    monkeypatch.setattr(builtins, "open", open_)
    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    monkeypatch.setattr(Path, "read_text", read_text)
    return seen


def run_into(folder: Path, processed: Path) -> dict:
    return er.run(
        processed,
        folder / "rebalance_options.json",
        tracking_uri=config.sqlite_uri(folder / "mlflow.db"),
        artifact_dir=folder / "mlruns",
        params=SMALL_HGB,
    )


def test_never_opens_the_frozen_eval_set_and_is_deterministic(
    tmp_path: Path, processed: Path, guarded: list[str]
) -> None:
    first = run_into(tmp_path / "one", processed)
    second = run_into(tmp_path / "two", processed)
    assert not any(FORBIDDEN in path for path in guarded)
    assert any(config.VALIDATION_PATH.name in path for path in guarded)
    for name in ("rebalance_options.json", "rebalance_options.md"):
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "two" / name).read_bytes()
    assert first == second
    assert set(first["options"]) == {"U", "W"}
    assert (
        first["options"]["U"]["training_dga_share"] == first["options"]["W"]["training_dga_share"]
    )
    assert first["decision"]["chosen"] in ("U", "W")


def test_the_source_never_names_the_frozen_eval_set() -> None:
    source = inspect.getsource(er)
    assert FORBIDDEN not in source and "EVAL_FROZEN" not in source


def test_halves_are_grouped_by_label_and_cover_only_phase_in_families() -> None:
    pool = pd.DataFrame(
        {
            "sld": [f"label{i % 50}" for i in range(300)],
            "family": (er.PHASE_IN_FAMILIES * 60)[:300],
            "label": "dga",
        }
    )
    pool.loc[0, "family"] = "banjori"  # a control family: never used
    a, b = er.split_halves(pool)
    assert set(a["sld"]).isdisjoint(set(b["sld"]))
    assert len(a) + len(b) == 299
    assert "banjori" not in set(a["family"]) | set(b["family"])
