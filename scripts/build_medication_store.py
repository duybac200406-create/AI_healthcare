from __future__ import annotations

import argparse
from pathlib import Path

from ai_healthcare.services.medication_data_store import (
    MedicationDatabaseBuilder,
    MedicationStoreError,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build a local SQLite index from downloaded RxNorm, OnSIDES, DDInter and openFDA data."
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("data/local/medication_sources"),
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("data/local/medication_sources/medication_store.sqlite3"),
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Replace an existing generated SQLite database. Original source files are never modified.",
    )
    args = parser.parse_args()

    try:
        report = MedicationDatabaseBuilder(
            source_root=args.source_root,
            database_path=args.database,
        ).build(replace=args.replace)
    except MedicationStoreError as exc:
        parser.exit(2, f"ERROR: {exc}\n")

    print("========== MEDICATION STORE BUILD COMPLETE ==========")
    print(f"DATABASE: {report.database_path}")
    for name, count in sorted(report.counts.items()):
        print(f"{name}: {count:,}")
    print(f"DATABASE SIZE MB: {report.database_path.stat().st_size / 1024**2:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
