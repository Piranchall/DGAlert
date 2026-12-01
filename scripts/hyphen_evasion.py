"""How easily hyphens hide a DGA domain from a model (src.robustness, the gate's criterion 7 rule).

Local (default): takes the test_seen DGA domains the served model (models/production/, or
MODEL_POINTER) labels dga, a seeded sample of N_DOMAINS (seed 42), inserts k = 1, 2 and 3 hyphens at
random interior positions (src.hyphens; never first, last or next to another hyphen) and prints the
share still labelled dga for each k. Also counts the training DGA rows whose second-level label has
a hyphen, which explains the v1 result. Needs data/processed/ (python -m src.prepare_data).

Live (--url): the same check against a running service through POST /predict, on a small sample so
a free instance and the /stats drift window are not flooded. It needs no processed data: candidates
are the committed sample's DGA domains of the training families. Of --n candidates (default
config.LIVE_EVASION_SAMPLE = 50) it sends the originals, then each detected one with k = 1, 2 and 3
hyphens: at most 4 x n requests (200 by default).

Labels with no room for k hyphens are left out of numerator and denominator and shown as skipped.

Run with: python -m scripts.hyphen_evasion [--url https://dgalert.onrender.com] [--n 50]
"""

import argparse
import json
import urllib.request
from collections.abc import Callable

import pandas as pd

from src import config
from src.features import public_suffix, second_level_label
from src.hyphens import insert_hyphens
from src.model_loader import load_model, model_info
from src.robustness import detected_labels, robustness_profile, sample

N_DOMAINS = config.HYPHEN_ROBUSTNESS_SAMPLE  # 2000, as in the gate
KS = config.HYPHEN_ROBUSTNESS_KS


def hyphenated_domain(domain: str, k: int, seed: int | str = config.SEED) -> str | None:
    """The domain with k hyphens inserted into its second-level label (None without room)."""
    label = insert_hyphens(second_level_label(domain), k, seed)
    return None if label is None else f"{label}.{public_suffix(domain)}"


def format_share(result: dict) -> str:
    share = "n/a" if result["still_detected"] is None else f"{result['still_detected']:.4f}"
    return f"{share} (checked {result['checked']}, skipped {result['skipped']})"


# ---------------------------------------------------------------------------
# Local
# ---------------------------------------------------------------------------


def local() -> None:
    model, metadata = load_model()
    info = model_info(metadata)
    print(
        f"model {metadata['version']} ({metadata['model_type']}), features "
        f"{info.feature_version}, threshold {info.threshold}"
    )
    test_seen = pd.read_parquet(config.TEST_SEEN_PATH)
    dga = test_seen[test_seen["label"] == "dga"]
    detected = detected_labels(model, info, dga["sld"])
    profile = robustness_profile(model, info, detected, KS, N_DOMAINS, config.SEED)
    print(
        f"test_seen DGA domains labelled dga: {profile['detected']} of {len(dga)}; "
        f"sampled {profile['sampled']} (seed {config.SEED})"
    )
    for k, result in profile["by_k"].items():
        print(f"still labelled dga after inserting {k} hyphen(s): {format_share(result)}")
    example = "moiqidfvjjhjmndqp.in"
    print(f"example: {example} -> {hyphenated_domain(example, 1)}")

    train = pd.read_parquet(config.TRAIN_PATH, columns=["sld", "label"])
    train_dga = train[train["label"] == "dga"]
    with_hyphen = int(train_dga["sld"].str.contains("-", regex=False).sum())
    print(f"training DGA rows with a hyphen in the label: {with_hyphen} of {len(train_dga)}")


# ---------------------------------------------------------------------------
# Live
# ---------------------------------------------------------------------------


def http_post(url: str, payload: dict, timeout: float = 60.0) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def live_candidates() -> list[str]:
    """The committed sample's DGA domains of the training families (no processed data needed)."""
    dga = pd.read_csv(config.UMUDGA_SAMPLE_PATH)
    held = set(config.HELD_OUT_FAMILIES) | set(config.EXCLUDED_FAMILIES)
    return dga.loc[~dga["family"].isin(held), "domain"].tolist()


def live_robustness(
    url: str,
    candidates: list[str],
    n: int = config.LIVE_EVASION_SAMPLE,
    seed: int = config.SEED,
    post: Callable[[str, dict], dict] = http_post,
) -> dict:
    """Of a seeded sample of n candidates, the ones the service labels dga, and per k the share
    still labelled dga after inserting k hyphens. At most n + 3 x (detected) requests."""
    endpoint = url.rstrip("/") + "/predict"
    picked = sample(candidates, n, seed)

    def is_dga(domain: str) -> bool:
        return post(endpoint, {"domain": domain})["label"] == "dga"

    detected = [d for d in picked if is_dga(d)]
    by_k = {}
    for k in KS:
        hyphenated = [hyphenated_domain(d, k, seed) for d in detected]
        kept = [h for h in hyphenated if h is not None]
        still = sum(is_dga(h) for h in kept)
        by_k[str(k)] = {
            "still_detected": round(still / len(kept), 6) if kept else None,
            "checked": len(kept),
            "skipped": len(hyphenated) - len(kept),
            "example": kept[0] if kept else None,
        }
    return {"sampled": len(picked), "detected": len(detected), "by_k": by_k}


def live(url: str, n: int) -> None:
    result = live_robustness(url, live_candidates(), n)
    print(f"{url}: {result['detected']} of {result['sampled']} sampled DGA domains labelled dga")
    for k, r in result["by_k"].items():
        print(f"still labelled dga after inserting {k} hyphen(s): {format_share(r)}")
        if r["example"]:
            print(f"  example: {r['example']}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", help="base URL of a running service (live mode)")
    parser.add_argument(
        "--n",
        type=int,
        default=config.LIVE_EVASION_SAMPLE,
        help="live mode: sampled DGA domains (at most 4 x n requests)",
    )
    args = parser.parse_args(argv)
    if args.url:
        live(args.url, args.n)
    else:
        local()


if __name__ == "__main__":
    main()
