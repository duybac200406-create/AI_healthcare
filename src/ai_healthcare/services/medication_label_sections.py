"""Patient-facing openFDA label sections kept in a separate SQLite file.

The main medication store (``medication_store.sqlite3``) keeps 15 professional
label sections. It drops the parts written for patients (directions, breast-
feeding, "do not use", Medication Guides) and the pharmacologic class. Those
are needed to answer everyday questions ("trước hay sau ăn?", "đang cho con bú
có dùng được không?", "thuốc này là thuốc gì?").

This module builds a second, read-only SQLite file from the same raw openFDA
label JSON files already on disk, keyed by the same ``label_id``. The main
store is never modified (user decision 2026-12-07). openFDA label text is a US
government work in the public domain (https://open.fda.gov/license/).
"""

from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

PATIENT_SECTIONS = (
    "purpose",
    "active_ingredient",
    "directions",
    "do_not_use",
    "ask_doctor",
    "ask_doctor_or_pharmacist",
    "stop_use",
    "when_using",
    "pregnancy_or_breast_feeding",
    "nursing_mothers",
    "lactation",
    "information_for_patients",
    "spl_medguide",
    "spl_patient_package_insert",
    "precautions",
    "general_precautions",
    "mechanism_of_action",
)

_DDL = """
CREATE TABLE IF NOT EXISTS label_extra (
    label_id TEXT PRIMARY KEY,
    product_type TEXT,
    substance_count INTEGER NOT NULL,
    pharm_class_epc_json TEXT NOT NULL,
    sections_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS build_manifest (
    source_file TEXT PRIMARY KEY,
    size_bytes INTEGER NOT NULL,
    mtime_utc TEXT NOT NULL,
    records_read INTEGER NOT NULL,
    records_kept INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS build_info (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def _text_list(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def extract_record(record: dict[str, Any], index: int, file_name: str) -> tuple | None:
    """Row for one raw openFDA label, or None when it has nothing to add."""
    openfda = record.get("openfda") if isinstance(record.get("openfda"), dict) else {}
    sections = {name: _text_list(record.get(name)) for name in PATIENT_SECTIONS}
    sections = {name: texts for name, texts in sections.items() if texts}
    pharm_class = _text_list(openfda.get("pharm_class_epc"))
    if not sections and not pharm_class:
        return None
    # Same id rule as MedicationDatabaseBuilder._load_openfda, so rows join.
    label_id = str(record.get("id") or record.get("set_id") or f"{file_name}:{index}")
    product_type = ", ".join(_text_list(openfda.get("product_type"))) or None
    substances = _text_list(openfda.get("substance_name"))
    return (
        label_id,
        product_type,
        len(substances),
        json.dumps(pharm_class, ensure_ascii=False),
        json.dumps(sections, ensure_ascii=False),
    )


def _records(path: Path, ijson) -> Iterator[dict[str, Any]]:
    with path.open("rb") as handle:
        for item in ijson.items(handle, "results.item"):
            if isinstance(item, dict):
                yield item


@dataclass(frozen=True)
class LabelSectionsBuildReport:
    files: int
    records_read: int
    records_kept: int


def build_label_sections(source_dir: Path, database: Path, *, replace: bool = False) -> LabelSectionsBuildReport:
    import ijson  # streamed: each raw file is 0.6-0.7 GB

    files = sorted(Path(source_dir).glob("drug-label-*.json"))
    if not files:
        raise FileNotFoundError(f"No raw openFDA label files in {source_dir}")
    database = Path(database)
    if database.exists():
        if not replace:
            raise FileExistsError(f"{database} exists; pass replace=True to rebuild it")
        database.unlink()
    tmp = database.with_suffix(".building")
    if tmp.exists():
        tmp.unlink()
    connection = sqlite3.connect(tmp)
    try:
        connection.executescript(_DDL)
        total_read = total_kept = 0
        for path in files:
            read = kept = 0
            batch: list[tuple] = []
            for index, record in enumerate(_records(path, ijson), start=1):
                read += 1
                row = extract_record(record, index, path.name)
                if row is not None:
                    batch.append(row)
                if len(batch) >= 1000:
                    connection.executemany("INSERT OR REPLACE INTO label_extra VALUES (?,?,?,?,?)", batch)
                    kept += len(batch)
                    batch = []
            if batch:
                connection.executemany("INSERT OR REPLACE INTO label_extra VALUES (?,?,?,?,?)", batch)
                kept += len(batch)
            stat = path.stat()
            connection.execute(
                "INSERT INTO build_manifest VALUES (?,?,?,?,?)",
                (path.name, stat.st_size,
                 datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(), read, kept),
            )
            connection.commit()
            total_read += read
            total_kept += kept
        connection.executemany("INSERT INTO build_info VALUES (?,?)", [
            ("built_utc", datetime.now(timezone.utc).isoformat()),
            ("sections", ",".join(PATIENT_SECTIONS)),
            ("source", "openFDA drug label bulk files (public domain, https://open.fda.gov/license/)"),
            ("id_rule", "record.id or record.set_id, as in MedicationDatabaseBuilder"),
        ])
        connection.commit()
    finally:
        connection.close()
    os.replace(tmp, database)
    return LabelSectionsBuildReport(len(files), total_read, total_kept)


class LabelSections:
    """Read-only lookups by label_id."""

    def __init__(self, database: Path) -> None:
        database = Path(database)
        if not database.is_file():
            raise FileNotFoundError(f"Label sections database not found: {database}")
        self._connection = sqlite3.connect(
            f"file:{database.as_posix()}?mode=ro", uri=True, check_same_thread=False
        )

    def get(self, label_id: str) -> dict[str, Any] | None:
        row = self._connection.execute(
            "SELECT product_type, substance_count, pharm_class_epc_json, sections_json "
            "FROM label_extra WHERE label_id = ?", (str(label_id),),
        ).fetchone()
        if row is None:
            return None
        return {
            "product_type": row[0],
            "substance_count": row[1],
            "pharm_class_epc": json.loads(row[2]),
            "sections": json.loads(row[3]),
        }

    def close(self) -> None:
        self._connection.close()
