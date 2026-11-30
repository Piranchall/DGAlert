"""Tests for scripts/explore_hyphen_options.py on a tiny processed folder built from data/sample.

The script must never open the frozen evaluation set: the folder holds a poisoned copy, and every
way of reading it is patched to fail.
"""

import builtins
import copy
import inspect
from pathlib import Path

import pandas as pd
import pytest

from scripts import explore_hyphen_options as explore
from src import config
from src.features import second_level_label

SMALL_HGB = {"max_iter": 20, "early_stopping": False, "random_state": config.SEED}
FORBIDDEN = "eval_frozen"


def rows_of(domains: pd.Series, family: str, label: str) -> pd.DataFrame:
    return pd.DataFrame(
        {"sld": domains.map(second_level_label), "family": family, "label": label}
    ).reset_index(drop=True)


@pytest.fixture(scope="module")
def processed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    benign = pd.read_csv(config.TRANCO_SAMPLE_PATH).sample(600, random_state=21)["domain"]
    dga = pd.read_csv(config.UMUDGA_SAMPLE_PATH)

    def family(name: str, n: int) -> pd.Series:
        return dga[dga["family"] == name].sample(n, random_state=22)["domain"]

    seen = [rows_of(family(f, 150), f, "dga") for f in ("chinad", "locky", "suppobox_1")]
    seen_rows = pd.concat(seen, ignore_index=True).sample(frac=1, random_state=23)
    out = tmp_path_factory.mktemp("processed")
    train = pd.concat(
        [rows_of(benign.iloc[:400], "benign", "benign"), seen_rows.iloc[:300]], ignore_index=True
    )
    validation = pd.concat(
        [rows_of(benign.iloc[400:], "benign", "benign"), seen_rows.iloc[300:]], ignore_index=True
    )
    pool = pd.concat(
        [
            rows_of(family("matsnu", 200), "matsnu", "dga"),
            rows_of(family("nymaim", 50), "nymaim", "dga"),
        ],
        ignore_index=True,
    )
    train.to_parquet(out / config.TRAIN_FIT_PATH.name, index=False)
    validation.to_parquet(out / config.VALIDATION_PATH.name, index=False)
    pool.to_parquet(out / config.PHASE_IN_POOL_PATH.name, index=False)
    (out / config.EVAL_FROZEN_PATH.name).write_bytes(b"poisoned: must never be read")
    return out


@pytest.fixture
def guarded(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Fail on any attempt to open a path containing "eval_frozen"; returns every path read."""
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
    return explore.run(
        processed,
        folder / "hyphen_options.json",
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
    assert any(config.VALIDATION_PATH.name in path for path in guarded)  # the guard sees reads
    for name in ("hyphen_options.json", "hyphen_options.md"):
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "two" / name).read_bytes()
    assert first == second
    assert set(first["options"]) == {"A", "B", "C", "D"}
    for option in first["options"].values():
        assert set(option["variants"]) == {"round0", "with_matsnu"}
    assert (
        "added to the slice's declared rule on 1 Dec, before the first run"
        in (first["rule"]["amendment"])
    )


def test_the_source_never_names_the_frozen_eval_set() -> None:
    source = inspect.getsource(explore)
    assert FORBIDDEN not in source and "EVAL_FROZEN" not in source


def test_matsnu_halves_are_grouped_by_label_and_seeded() -> None:
    pool = pd.DataFrame(
        {
            "sld": [f"label{i % 40}" for i in range(200)],
            "family": ["matsnu"] * 160 + ["nymaim"] * 40,
            "label": "dga",
        }
    )
    half_a, half_b = explore.matsnu_halves(pool)
    assert set(half_a["sld"]).isdisjoint(set(half_b["sld"]))
    assert len(half_a) + len(half_b) == 160
    assert 0 < len(half_a) < 160
    again_a, _ = explore.matsnu_halves(pool.sample(frac=1, random_state=1))
    assert set(again_a["sld"]) == set(half_a["sld"])


def test_augment_adds_one_hyphen_copies_of_ten_percent_of_dga_rows() -> None:
    rows = pd.DataFrame(
        {"sld": [f"qxkzw{i}abc" for i in range(100)] + [f"benign{i}" for i in range(50)]}
    ).assign(label=["dga"] * 100 + ["benign"] * 50, family="x")
    out = explore.augment(rows)
    copies = out.iloc[len(rows) :]
    assert len(copies) == 10 and (copies["label"] == "dga").all()
    assert (copies["sld"].str.count("-") == 1).all()
    assert explore.augment(rows).equals(out)


# ---------------------------------------------------------------------------
# Decision rule on hand-made results
# ---------------------------------------------------------------------------


def variant(evasion=(1.0, 1.0, 1.0), sanity_wrong=(), matsnu=0.5, f1=0.87) -> dict:
    return {
        "evasion": {str(k): {"still_detected": v} for k, v in zip((1, 2, 3), evasion, strict=True)},
        "sanity_wrong": list(sanity_wrong),
        "matsnu_recall_half_b": matsnu,
        "seen_f1": f1,
    }


def option(**with_matsnu) -> dict:
    return {"variants": {"round0": variant(), "with_matsnu": variant(**with_matsnu)}}


def test_rule_takes_the_highest_matsnu_recall_among_eligible_options() -> None:
    options = {
        "A": option(evasion=(0.0, 0.0, 0.0), matsnu=0.9),
        "B": option(matsnu=0.25),
        "D": option(matsnu=0.676),
    }
    decision = explore.decide(options)
    assert decision["eligible"] == ["B", "D"]
    assert decision["chosen"] == "D"
    assert "A" in decision["ineligible"]


def test_rule_breaks_a_tie_within_0_02_by_seen_f1() -> None:
    options = {"B": option(matsnu=0.66, f1=0.875), "D": option(matsnu=0.676, f1=0.871)}
    decision = explore.decide(options)
    assert decision["tied"] == ["B", "D"]
    assert decision["chosen"] == "B"


def test_rule_requires_robustness_in_both_variants_and_all_sanity_domains() -> None:
    round0_fails = option(matsnu=0.9)
    round0_fails["variants"]["round0"] = variant(evasion=(0.95, 0.89, 0.95))
    sanity_fails = option(matsnu=0.8, sanity_wrong=["google.com"])
    options = {"B": option(matsnu=0.2), "C": round0_fails, "D": sanity_fails}
    decision = explore.decide(options)
    assert decision["chosen"] == "B"
    assert decision["ineligible"]["C"] == ["round0: 0.89 still detected with 2 hyphen(s) (< 0.9)"]
    assert decision["ineligible"]["D"] == ["with_matsnu: sanity domains wrong: google.com"]


def test_rule_accepts_exactly_0_90_and_picks_c_when_it_alone_qualifies() -> None:
    options = {
        "A": option(evasion=(0.0, 0.0, 0.0)),
        "C": option(evasion=(0.9, 0.9, 0.9), matsnu=0.7),
    }
    assert explore.decide(options)["chosen"] == "C"


def test_rule_reports_no_choice_when_nothing_is_eligible() -> None:
    decision = explore.decide({"A": option(evasion=(0.0, 0.0, 0.0))})
    assert decision["chosen"] is None
    assert decision["reason"] == "no option meets the eligibility requirements"


def test_the_committed_report_follows_the_rule() -> None:
    import json

    report = json.loads(config.HYPHEN_OPTIONS_REPORT_PATH.read_text(encoding="utf-8"))
    assert explore.decide(copy.deepcopy(report["options"])) == report["decision"]
    assert report["rule"] == explore.RULE
