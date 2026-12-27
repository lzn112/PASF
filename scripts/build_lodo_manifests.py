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


def subject_split(rows: list[dict[str, str]], *, seed: int, val_ratio: float) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    by_subject: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_subject[str(row["subject_id"])].append(row)
    subjects = sorted(by_subject)
    rng = random.Random(seed)
    rng.shuffle(subjects)
    n_val = max(1, int(round(len(subjects) * val_ratio))) if len(subjects) > 1 else len(subjects)
    n_val = min(len(subjects) - 1, n_val) if len(subjects) > 1 else n_val
    val_subjects = set(subjects[-n_val:])
    train_subjects = set(subjects[:-n_val])
    train_rows = [row for subject in sorted(train_subjects) for row in by_subject[subject]]
    val_rows = [row for subject in sorted(val_subjects) for row in by_subject[subject]]
    return train_rows, val_rows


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


def main() -> int:
    parser = argparse.ArgumentParser(description="Build leave-one-dataset-out manifests from a combined manifest.")
    parser.add_argument("--combined-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stem", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.2)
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

    runs: list[dict[str, Any]] = []
    for target_idx, target_dataset in enumerate(datasets):
        source_datasets = [dataset for dataset in datasets if dataset != target_dataset]
        run_dir = output_dir / f"holdout_{target_dataset}"
        target_rows = rows_by_dataset[target_dataset]
        source_all_rows = [row for dataset in source_datasets for row in rows_by_dataset[dataset]]

        train_rows: list[dict[str, str]] = []
        val_rows: list[dict[str, str]] = []
        per_source: dict[str, Any] = {}
        for source_idx, source_dataset in enumerate(source_datasets):
            source_rows = rows_by_dataset[source_dataset]
            source_train, source_val = subject_split(
                source_rows,
                seed=args.seed + 1000 * target_idx + source_idx,
                val_ratio=args.val_ratio,
            )
            train_rows.extend(source_train)
            val_rows.extend(source_val)
            source_train_path = run_dir / f"{stem}_source_{source_dataset}_train.csv"
            source_val_path = run_dir / f"{stem}_source_{source_dataset}_val.csv"
            write_manifest(source_train_path, source_train)
            write_manifest(source_val_path, source_val)
            per_source[source_dataset] = {
                "train_manifest": project_relative(source_train_path),
                "val_manifest": project_relative(source_val_path),
                "train": summarize(source_train),
                "val": summarize(source_val),
            }

        source_all_path = run_dir / f"{stem}_source_all.csv"
        train_path = run_dir / f"{stem}_source_train.csv"
        val_path = run_dir / f"{stem}_source_val.csv"
        target_test_path = run_dir / f"{stem}_target_{target_dataset}_test.csv"
        write_manifest(source_all_path, source_all_rows)
        write_manifest(train_path, train_rows)
        write_manifest(val_path, val_rows)
        write_manifest(target_test_path, target_rows)

        runs.append(
            {
                "name": f"holdout_{target_dataset}",
                "target_dataset": target_dataset,
                "source_datasets": source_datasets,
                "source_all_manifest": project_relative(source_all_path),
                "train_manifest": project_relative(train_path),
                "val_manifest": project_relative(val_path),
                "target_test_manifest": project_relative(target_test_path),
                "per_source_manifests": per_source,
                "source_all": summarize(source_all_rows),
                "train": summarize(train_rows),
                "val": summarize(val_rows),
                "target_test": summarize(target_rows),
            }
        )

    summary = {
        "combined_manifest": project_relative(combined_manifest),
        "output_dir": project_relative(output_dir),
        "stem": stem,
        "seed": int(args.seed),
        "val_ratio": float(args.val_ratio),
        "datasets": datasets,
        "combined": summarize(rows),
        "runs": runs,
    }
    summary_path = output_dir / f"{stem}_lodo_summary.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
