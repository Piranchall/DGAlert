"""The committed MLflow store of the retraining rounds (mlflow_kaizen/: mlflow.db + mlruns/).

Every real retraining round appends its MLflow run here, so a promoted model's mlflow_run_id (in
models/production/latest.json) and every rejected round stay visible from a clone, not only in a
workflow artifact that expires after 90 days.

As with the M1 snapshot (src.m1_snapshot), nothing opens the committed files directly: MLflow stores
artifact locations as absolute paths of the machine that wrote them, so every use works on a copy
that src.mlflow_store relocates to this machine. Unlike the M1 snapshot, the store has no fixed
hash, because real rounds change it on purpose.

- prepare_copy(dest): a fresh relocated copy; a round logs into it (config.KAIZEN_WORK_DIR).
- write_back(copy_dir): the copy's database and any new run folders go back into mlflow_kaizen/.
  src.retrain does this only for real rounds, and only in GitHub Actions or with
  --write-kaizen-store; dry runs never do.

Run with: python -m src.kaizen_store   (copies the store and prints the `mlflow ui` command)
"""

import argparse
import shutil
from pathlib import Path

from src import config
from src.m1_snapshot import ARTIFACT_DIR_NAME, DB_NAME, mlflow_ui_command
from src.mlflow_store import relocate_mlflow_store


def prepare_copy(
    dest: Path = config.KAIZEN_WORK_DIR,
    store_dir: Path = config.KAIZEN_STORE_DIR,
    experiment_name: str = config.MLFLOW_KAIZEN_EXPERIMENT_NAME,
) -> str:
    """Make a fresh, relocated copy of the store in dest and return its tracking URI.

    dest is emptied first. An empty store (no database yet) gives an empty copy, in which MLflow
    creates the database on first use.
    """
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    store_db, store_artifacts = Path(store_dir) / DB_NAME, Path(store_dir) / ARTIFACT_DIR_NAME
    copy_db, copy_artifacts = dest / DB_NAME, dest / ARTIFACT_DIR_NAME
    if store_db.is_file():
        shutil.copyfile(store_db, copy_db)
    if store_artifacts.is_dir():
        shutil.copytree(store_artifacts, copy_artifacts)
    else:
        copy_artifacts.mkdir()
    relocate_mlflow_store(copy_db, copy_artifacts, experiment_name)
    return config.sqlite_uri(copy_db)


def write_back(copy_dir: Path, store_dir: Path = config.KAIZEN_STORE_DIR) -> list[str]:
    """Copy the database and new run folders of a working copy back into the committed store.

    Existing run folders are never overwritten (a run's artifacts do not change after it ends).
    Returns the names of the run folders that were added.
    """
    copy_dir, store_dir = Path(copy_dir), Path(store_dir)
    (store_dir / ARTIFACT_DIR_NAME).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(copy_dir / DB_NAME, store_dir / DB_NAME)
    added = []
    for run_folder in sorted((copy_dir / ARTIFACT_DIR_NAME).iterdir()):
        target = store_dir / ARTIFACT_DIR_NAME / run_folder.name
        if run_folder.is_dir() and not target.exists():
            shutil.copytree(run_folder, target)
            added.append(run_folder.name)
    return added


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Copy the committed retraining MLflow store to a working folder for viewing."
    )
    parser.add_argument("--dest", type=Path, default=config.KAIZEN_VIEW_DIR)
    args = parser.parse_args(argv)
    tracking_uri = prepare_copy(args.dest)
    print(f"Retraining MLflow store copied to {args.dest.resolve()}")
    print("View it with (venv activated):")
    print(f"  {mlflow_ui_command(tracking_uri)}")


if __name__ == "__main__":
    main()
