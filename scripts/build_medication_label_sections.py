"""Build data/local/medication_sources/label_sections_v1.sqlite3 (patient label sections).

Reads the raw openFDA label JSON files already on disk; the main medication
store is not touched (user decision 2026-12-07).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from ai_healthcare.services.medication_label_sections import build_label_sections


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("data/local/medication_sources/openfda/label"))
    parser.add_argument("--database", type=Path,
                        default=Path("data/local/medication_sources/label_sections_v1.sqlite3"))
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    start = time.time()
    report = build_label_sections(args.source_dir, args.database, replace=args.replace)
    print(f"files={report.files} read={report.records_read} kept={report.records_kept} "
          f"seconds={time.time() - start:.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
