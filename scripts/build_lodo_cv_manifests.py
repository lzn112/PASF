from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIELDNAMES = [
    "path",
    "subject_id",
    "recording_id",
    "dataset",
    "domain",
    "channel_set",
    "n_epochs",
    "sampling_rate",
    "epoch_sec",
]


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def project_relative(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def summarize(rows: list[dict[str, str]]) -> dict[str, Any]:
    datasets = Counter(str(row["dataset"]) for row in rows)
    epochs = sum(int(row["n_epochs"]) for row in rows)
    subjects = {str(row["subject_id"]) for row in rows}
    return {
        "records": len(rows),
        "subjects": len(subjects),
        "epochs": int(epochs),
        "datasets": {key: int(datasets[key]) for key in sorted(datasets)},
    }


def build_subject_folds(rows: list[dict[str, str]], *, seed: int, n_folds: int) -> list[dict[str, list[str] | int]]:
    by_subject: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_subject[str(row["subject_id"])].append(row)
    subjects = sorted(by_subject)
    if len(subjects) < n_folds:
        raise ValueError(f"Need at least {n_folds} subjects for {n_folds}-fold CV, got {len(subjects)}.")
    rng = random.Random(seed)
    rng.shuffle(subjects)
    bins: list[list[str]] = [[] for _ in range(n_folds)]
    for idx, subject in enumerate(subjects):
        bins[idx % n_folds].append(subject)
    folds: list[dict[str, list[str] | int]] = []
    all_subjects = set(subjects)
    for fold_idx, val_subjects_raw in enumerate(bins, start=1):
        val_subjects = set(val_subjects_raw)
        train_subjects = all_subjects - val_subjects
        folds.append(
            {
                "fold": fold_idx,
                "train": sorted(train_subjects),
                "val": sorted(val_subjects),
            }
        )
    return folds


def rows_for_subjects(rows: list[dict[str, str]], subjects: set[str]) -> list[dict[str, str]]:
    return [row for row in rows if str(row["subject_id"]) in subjects]


def main() -> int:
    parser = argparse.ArgumentParser(description="Build multi-fold leave-one-dataset-out manifests from a combined manifest.")
    parser.add_argument("--combined-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stem", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-folds", type=int, default=5)
    args = parser.parse_args()

    combined_manifest = args.combined_manifest.resolve()
    output_dir = args.output_dir.resolve()
    rows = read_manifest(combined_manifest)
    if not rows:
        raise SystemExit(f"Manifest is empty: {combined_manifest}")
    missing = set(FIELDNAMES) - set(rows[0])
    if missing:
        raise SystemExit(f"Manifest is missing columns: {sorted(missing)}")

    stem = args.stem or combined_manifest.stem
    datasets = sorted({str(row["dataset"]) for row in rows})
    rows_by_dataset = {dataset: [row for row in rows if str(row["dataset"]) == dataset] for dataset in datasets}
    folds_by_dataset = {
        dataset: build_subject_folds(dataset_rows, seed=args.seed + 1009 * dataset_idx, n_folds=args.n_folds)
        for dataset_idx, (dataset, dataset_rows) in enumerate(rows_by_dataset.items())
    }

    runs: list[dict[str, Any]] = []
    for target_dataset in datasets:
        source_datasets = [dataset for dataset in datasets if dataset != target_dataset]
        target_rows = rows_by_dataset[target_dataset]
        holdout_dir = output_dir / f"holdout_{target_dataset}"
        target_test_path = holdout_dir / f"{stem}_target_{target_dataset}_test.csv"
        write_manifest(target_test_path, target_rows)

        fold_runs: list[dict[str, Any]] = []
        for fold_idx in range(1, args.n_folds + 1):
            fold_dir = holdout_dir / f"fold{fold_idx}"
            train_rows_all: list[dict[str, str]] = []
            val_rows_all: list[dict[str, str]] = []
            per_source: dict[str, Any] = {}
            for source_dataset in source_datasets:
                fold_spec = folds_by_dataset[source_dataset][fold_idx - 1]
                train_subjects = set(str(item) for item in fold_spec["train"])
                val_subjects = set(str(item) for item in fold_spec["val"])
                source_rows = rows_by_dataset[source_dataset]
                train_rows = rows_for_subjects(source_rows, train_subjects)
                val_rows = rows_for_subjects(source_rows, val_subjects)
                train_rows_all.extend(train_rows)
                val_rows_all.extend(val_rows)

                source_train_path = fold_dir / f"{stem}_source_{source_dataset}_fold{fold_idx}_train.csv"
                source_val_path = fold_dir / f"{stem}_source_{source_dataset}_fold{fold_idx}_val.csv"
                write_manifest(source_train_path, train_rows)
                write_manifest(source_val_path, val_rows)
                per_source[source_dataset] = {
                    "train_manifest": project_relative(source_train_path),
                    "val_manifest": project_relative(source_val_path),
                    "train": summarize(train_rows),
                    "val": summarize(val_rows),
                }

            train_path = fold_dir / f"{stem}_source_fold{fold_idx}_train.csv"
            val_path = fold_dir / f"{stem}_source_fold{fold_idx}_val.csv"
            write_manifest(train_path, train_rows_all)
            write_manifest(val_path, val_rows_all)
            fold_runs.append(
                {
                    "fold": fold_idx,
                    "train_manifest": project_relative(train_path),
                    "val_manifest": project_relative(val_path),
                    "target_test_manifest": project_relative(target_test_path),
                    "per_source_manifests": per_source,
                    "train": summarize(train_rows_all),
                    "val": summarize(val_rows_all),
                    "target_test": summarize(target_rows),
                }
            )

        runs.append(
            {
                "name": f"holdout_{target_dataset}",
                "target_dataset": target_dataset,
                "source_datasets": source_datasets,
                "target_test_manifest": project_relative(target_test_path),
                "target_test": summarize(target_rows),
                "folds": fold_runs,
            }
        )

    summary = {
        "combined_manifest": project_relative(combined_manifest),
        "output_dir": project_relative(output_dir),
        "stem": stem,
        "seed": int(args.seed),
        "n_folds": int(args.n_folds),
        "datasets": datasets,
        "combined": summarize(rows),
        "runs": runs,
    }
    summary_path = output_dir / f"{stem}_lodo_{args.n_folds}fold_summary.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
