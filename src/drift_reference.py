"""Add a /stats drift reference to a model pointer (latest.json): python -m src.drift_reference.

The reference (src.drift) is the P(dga) histogram and flag rate of the validation split's benign
rows. It must come from rows the model did not train on. Retraining (src.retrain) computes it for
every challenger, so a retrained production model already has one. The M1 model was trained on all
of train, validation included: its reference would be in-sample and could make normal traffic
alert, so the committed M1 pointer has none (and the served M1 model never alerts).

This command is for other pointers and for testing the mechanics, e.g. on a temporary copy:

    python -m src.drift_reference --pointer <copy of latest.json>

It only changes the pointer's drift_reference field; the model file and its SHA-256 are unchanged.
Needs data/processed/ (python -m src.prepare_data, then python -m src.prepare_retrain).
"""

import argparse
import json
from pathlib import Path

from src import config
from src.drift import drift_reference
from src.model_loader import load_model, model_info
from src.retrain import load_validation

WARNING = (
    "WARNING: a drift reference must come from rows the model did not train on. The validation "
    "split is 10% of train: a model trained on all of train (the M1 models) gets an in-sample "
    "reference that can make normal traffic alert. Do not commit it for such a model."
)
M1_MODEL_TYPES = ("logreg", "rf", "gb")  # src.train's model types, trained on all of train


def add_reference(pointer: Path, processed_dir: Path = config.PROCESSED_DIR) -> dict:
    """Compute the reference for the pointer's model and write it into the pointer."""
    model, metadata = load_model(pointer)
    reference = drift_reference(model, model_info(metadata), load_validation(processed_dir))
    data = json.loads(pointer.read_text(encoding="utf-8"))
    data["drift_reference"] = reference
    pointer.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pointer", type=Path, default=config.PRODUCTION_MODEL_POINTER)
    parser.add_argument("--processed-dir", type=Path, default=config.PROCESSED_DIR)
    args = parser.parse_args(argv)
    print(WARNING)
    data = add_reference(args.pointer, args.processed_dir)
    if data.get("model_type") in M1_MODEL_TYPES:
        print(
            f"WARNING: {data['version']} is a {data['model_type']} model from src.train, trained "
            "on all of train: this reference is in-sample. Use it only to test the mechanics."
        )
    reference = data["drift_reference"]
    print(
        f"{args.pointer}: drift_reference from {reference['rows']} validation benign rows, "
        f"flag rate {reference['flag_rate']}, histogram {reference['histogram']}"
    )


if __name__ == "__main__":
    main()
