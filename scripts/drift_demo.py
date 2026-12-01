"""Show the /stats drift signal switching on: python -m scripts.drift_demo --url <service>.

1. Sends a benign-looking batch: data/demo/drift_benign.txt, 250 in-scope benign domains drawn
   (seeded) from the validation split's benign rows, the same distribution as a model's drift
   reference. It should not alert. (Domains a model trained on score lower than its reference and
   could look like drift, so the batch is not drawn from the training rows.)
2. Prints /stats drift.
3. Sends a DGA-heavy batch: 250 DGA domains of the training families from the committed sample.
4. Prints /stats drift again: the window now holds half DGA traffic, and the alert switches on
   (for a model with a reference; a model without one, like the M1 model, never alerts).

Sends 500 requests by default, which fills the 500-prediction window on purpose: run it against
the live service only for the presentation. Needs no processed data.

The committed benign list is written once with --write-benign-list (needs data/processed/).
"""

import argparse
import json
import urllib.request
from collections.abc import Callable

import pandas as pd

from scripts.hyphen_evasion import http_post, live_candidates
from src import config
from src.robustness import sample
from src.scope import check_scope


def http_get(url: str, timeout: float = 60.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.load(response)


def benign_batch(n: int = config.DRIFT_DEMO_BATCH) -> list[str]:
    lines = config.DRIFT_DEMO_BENIGN_PATH.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()][:n]


def dga_batch(n: int = config.DRIFT_DEMO_BATCH, seed: int = config.SEED) -> list[str]:
    return sample(live_candidates(), n, seed)


def write_benign_list(n: int = config.DRIFT_DEMO_BATCH, seed: int = config.SEED) -> list[str]:
    """Draw the committed benign batch from the validation split's in-scope benign rows."""
    validation = pd.read_parquet(config.VALIDATION_PATH, columns=["domain", "label"])
    domains = validation.loc[validation["label"] == "benign", "domain"]
    in_scope = [d for d in domains if check_scope(d)[0]]
    batch = sample(in_scope, n, seed)
    config.DRIFT_DEMO_BENIGN_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.DRIFT_DEMO_BENIGN_PATH.write_text("\n".join(batch) + "\n", encoding="utf-8")
    return batch


def summary(drift: dict) -> str:
    psi = "null" if drift["psi"] is None else f"{drift['psi']:.4f}"
    reference = drift["reference"]
    reference_rate = "none (never alerts)" if reference is None else reference["flag_rate"]
    return (
        f"window {drift['count']}/{drift['window']}, flag rate {drift['flag_rate']}, PSI {psi} "
        f"(on at >= {drift['psi_alert']}, off below {drift['psi_clear']}), alert "
        f"{drift['alert']}; reference flag rate "
        f"{reference_rate}"
    )


def run_demo(
    url: str,
    benign: list[str],
    dga: list[str],
    post: Callable[[str, dict], dict] = http_post,
    get: Callable[[str], dict] = http_get,
) -> list[dict]:
    """Send both batches; returns /stats drift after each."""
    base = url.rstrip("/")
    results = []
    for name, batch in (("benign-looking", benign), ("DGA-heavy", dga)):
        for domain in batch:
            post(f"{base}/predict", {"domain": domain})
        drift = get(f"{base}/stats")["drift"]
        print(f"after the {name} batch ({len(batch)} domains): {summary(drift)}")
        results.append(drift)
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", help="base URL of a running service")
    parser.add_argument("--benign", type=int, default=config.DRIFT_DEMO_BATCH)
    parser.add_argument("--dga", type=int, default=config.DRIFT_DEMO_BATCH)
    parser.add_argument(
        "--write-benign-list",
        action="store_true",
        help=f"write {config.DRIFT_DEMO_BENIGN_PATH.name} from data/processed/validation.parquet",
    )
    args = parser.parse_args(argv)
    if args.write_benign_list:
        batch = write_benign_list(args.benign)
        print(f"wrote {len(batch)} domains to {config.DRIFT_DEMO_BENIGN_PATH}")
        return
    if not args.url:
        parser.error("--url is required (or --write-benign-list)")
    run_demo(args.url, benign_batch(args.benign), dga_batch(args.dga))


if __name__ == "__main__":
    main()
