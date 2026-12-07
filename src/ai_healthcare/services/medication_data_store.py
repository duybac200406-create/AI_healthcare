"""Local, source-traceable medication data store.

The store is built from downloaded RxNorm, OnSIDES, DDInter and openFDA files.
It does not generate, augment, or fabricate clinical records.
"""
from __future__ import annotations

import csv
import json
import re
from difflib import SequenceMatcher
import sqlite3
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence


class MedicationStoreError(RuntimeError):
    """Raised when medication source data cannot be imported or queried."""


OPENFDA_LABEL_SECTIONS = (
    "boxed_warning",
    "indications_and_usage",
    "dosage_and_administration",
    "contraindications",
    "warnings",
    "warnings_and_cautions",
    "adverse_reactions",
    "drug_interactions",
    "use_in_specific_populations",
    "pregnancy",
    "pediatric_use",
    "geriatric_use",
    "overdosage",
    "clinical_pharmacology",
    "drug_abuse_and_dependence",
)


DDL = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS source_manifest (
    source_name TEXT NOT NULL,
    relative_path TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    record_count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (source_name, relative_path)
);

CREATE TABLE IF NOT EXISTS rxnorm_terms (
    rxcui TEXT NOT NULL,
    term TEXT NOT NULL,
    normalized_term TEXT NOT NULL,
    tty TEXT NOT NULL,
    language TEXT,
    source_vocab TEXT NOT NULL,
    suppress TEXT,
    PRIMARY KEY (rxcui, term, tty, language)
);
CREATE INDEX IF NOT EXISTS idx_rxnorm_terms_normalized
    ON rxnorm_terms(normalized_term);
CREATE INDEX IF NOT EXISTS idx_rxnorm_terms_rxcui
    ON rxnorm_terms(rxcui);
CREATE INDEX IF NOT EXISTS idx_rxnorm_terms_tty
    ON rxnorm_terms(tty);

CREATE TABLE IF NOT EXISTS onsides_products (
    label_id TEXT PRIMARY KEY,
    source TEXT,
    source_product_name TEXT,
    source_product_id TEXT,
    source_label_url TEXT
);
CREATE INDEX IF NOT EXISTS idx_onsides_product_name
    ON onsides_products(source_product_name);

CREATE TABLE IF NOT EXISTS onsides_product_rxnorm (
    label_id TEXT NOT NULL,
    rxnorm_product_id TEXT NOT NULL,
    PRIMARY KEY (label_id, rxnorm_product_id)
);
CREATE INDEX IF NOT EXISTS idx_onsides_product_rxnorm_id
    ON onsides_product_rxnorm(rxnorm_product_id);

CREATE TABLE IF NOT EXISTS onsides_rxnorm_ingredients (
    rxcui TEXT PRIMARY KEY,
    rxnorm_name TEXT,
    rxnorm_term_type TEXT
);
CREATE TABLE IF NOT EXISTS onsides_rxnorm_products (
    rxcui TEXT PRIMARY KEY,
    rxnorm_name TEXT,
    rxnorm_term_type TEXT
);
CREATE TABLE IF NOT EXISTS onsides_product_ingredients (
    product_id TEXT NOT NULL,
    ingredient_id TEXT NOT NULL,
    PRIMARY KEY (product_id, ingredient_id)
);
CREATE INDEX IF NOT EXISTS idx_onsides_product_ingredients_ingredient
    ON onsides_product_ingredients(ingredient_id);

CREATE TABLE IF NOT EXISTS meddra_terms (
    meddra_id TEXT PRIMARY KEY,
    meddra_name TEXT,
    meddra_term_type TEXT
);
CREATE TABLE IF NOT EXISTS onsides_adverse_effects (
    product_label_id TEXT NOT NULL,
    effect_id TEXT,
    label_section TEXT,
    effect_meddra_id TEXT,
    match_method TEXT,
    pred0 TEXT,
    pred1 TEXT
);
CREATE INDEX IF NOT EXISTS idx_onsides_effect_label
    ON onsides_adverse_effects(product_label_id);
CREATE INDEX IF NOT EXISTS idx_onsides_effect_meddra
    ON onsides_adverse_effects(effect_meddra_id);

CREATE TABLE IF NOT EXISTS ddinter_interactions (
    drug_a_id TEXT,
    drug_a TEXT NOT NULL,
    normalized_drug_a TEXT NOT NULL,
    drug_b_id TEXT,
    drug_b TEXT NOT NULL,
    normalized_drug_b TEXT NOT NULL,
    level TEXT,
    source_file TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ddinter_pair
    ON ddinter_interactions(normalized_drug_a, normalized_drug_b);
CREATE INDEX IF NOT EXISTS idx_ddinter_a
    ON ddinter_interactions(normalized_drug_a);
CREATE INDEX IF NOT EXISTS idx_ddinter_b
    ON ddinter_interactions(normalized_drug_b);

CREATE TABLE IF NOT EXISTS fda_labels (
    label_id TEXT PRIMARY KEY,
    set_id TEXT,
    effective_time TEXT,
    brand_names_json TEXT NOT NULL,
    generic_names_json TEXT NOT NULL,
    manufacturer_names_json TEXT NOT NULL,
    product_ndcs_json TEXT NOT NULL,
    rxcuis_json TEXT NOT NULL,
    dosage_forms_json TEXT NOT NULL,
    routes_json TEXT NOT NULL,
    substance_names_json TEXT NOT NULL,
    sections_json TEXT NOT NULL,
    source_file TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_fda_labels_set_id ON fda_labels(set_id);
CREATE TABLE IF NOT EXISTS fda_label_rxnorm (
    label_id TEXT NOT NULL,
    rxcui TEXT NOT NULL,
    PRIMARY KEY (label_id, rxcui)
);
CREATE INDEX IF NOT EXISTS idx_fda_label_rxnorm_rxcui
    ON fda_label_rxnorm(rxcui);

CREATE TABLE IF NOT EXISTS fda_ndc_products (
    product_ndc TEXT,
    brand_name TEXT,
    generic_name TEXT,
    labeler_name TEXT,
    dosage_form TEXT,
    route_json TEXT NOT NULL,
    active_ingredients_json TEXT NOT NULL,
    marketing_status TEXT,
    raw_json TEXT NOT NULL,
    source_file TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_fda_ndc_brand ON fda_ndc_products(brand_name);
CREATE INDEX IF NOT EXISTS idx_fda_ndc_generic ON fda_ndc_products(generic_name);
CREATE INDEX IF NOT EXISTS idx_fda_ndc_code ON fda_ndc_products(product_ndc);

CREATE TABLE IF NOT EXISTS fda_other_records (
    dataset TEXT NOT NULL,
    record_id TEXT NOT NULL,
    raw_json TEXT NOT NULL,
    source_file TEXT NOT NULL,
    PRIMARY KEY (dataset, record_id)
);
"""


_SALT_WORDS = frozenset({
    "hydrochloride", "hcl", "sodium", "potassium", "maleate", "sulfate", "besylate", "mesylate",
    "citrate", "tartrate", "succinate", "fumarate", "acetate", "phosphate", "bromide", "hydrobromide",
    "dihydrate", "monohydrate", "magnesium", "calcium", "disodium", "bitartrate", "hyclate",
})


def _strip_salt(name: str) -> str:
    """'sertraline hydrochloride' -> 'sertraline' (DDInter stores ingredient bases)."""
    words = name.split()
    while len(words) > 1 and words[-1] in _SALT_WORDS:
        words.pop()
    return " ".join(words)


def normalize_drug_name(value: str) -> str:
    """Normalize a drug name for conservative exact matching."""
    if not isinstance(value, str):
        return ""
    text = unicodedata.normalize("NFKD", value.casefold())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return " ".join(re.findall(r"[a-z0-9]+", text))


def _json(value: Any) -> str:
    return json.dumps(value if value is not None else [], ensure_ascii=False, separators=(",", ":"))


def _float_text(value: Any) -> str | None:
    if value is None or value == "":
        return None
    return str(value)


def _batches(rows: Iterable[tuple], size: int = 5000) -> Iterator[list[tuple]]:
    batch: list[tuple] = []
    for row in rows:
        batch.append(row)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def _require_csv_header(path: Path, expected: set[str]) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
    missing = expected - fields
    if missing:
        raise MedicationStoreError(
            f"Unexpected CSV schema in {path}: missing columns {sorted(missing)}"
        )
    return list(fields)


@dataclass(frozen=True)
class MedicationBuildReport:
    database_path: Path
    counts: dict[str, int]


class MedicationDatabaseBuilder:
    """Build a SQLite database from the original downloaded source files."""

    def __init__(self, source_root: Path, database_path: Path) -> None:
        self.source_root = Path(source_root)
        self.database_path = Path(database_path)
        if not self.source_root.is_dir():
            raise MedicationStoreError(f"Source directory does not exist: {self.source_root}")

    def build(self, *, replace: bool = False) -> MedicationBuildReport:
        try:
            import ijson  # type: ignore
        except ImportError as exc:
            raise MedicationStoreError(
                "Large openFDA JSON files are streamed with ijson. Install it using: pip install ijson"
            ) from exc

        if self.database_path.exists() and not replace:
            raise MedicationStoreError(
                f"Database already exists: {self.database_path}. Use --replace only when you intend to rebuild it."
            )

        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.database_path.with_suffix(self.database_path.suffix + ".building")
        if temporary_path.exists():
            temporary_path.unlink()

        connection = sqlite3.connect(temporary_path)
        counts: dict[str, int] = {}
        try:
            connection.executescript(DDL)
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("PRAGMA synchronous = NORMAL")
            connection.execute("PRAGMA temp_store = MEMORY")

            counts["rxnorm_terms"] = self._load_rxnorm(connection)
            counts.update(self._load_onsides(connection))
            counts["ddinter_interactions"] = self._load_ddinter(connection)
            counts.update(self._load_openfda(connection, ijson))

            connection.commit()
            integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
            if integrity != "ok":
                raise MedicationStoreError(f"SQLite integrity check failed: {integrity}")
            connection.execute("PRAGMA optimize")
            connection.commit()
        except Exception:
            connection.rollback()
            connection.close()
            for suffix in ("", "-wal", "-shm"):
                candidate = Path(str(temporary_path) + suffix)
                if candidate.exists():
                    candidate.unlink()
            raise
        else:
            connection.close()

        # Path.replace maps to an atomic replace on the same filesystem.
        # The original database is kept intact until the new build passes integrity_check.
        temporary_path.replace(self.database_path)
        return MedicationBuildReport(self.database_path, counts)

    def _record_source(
        self, connection: sqlite3.Connection, source_name: str, path: Path, record_count: int
    ) -> None:
        relative = str(path.relative_to(self.source_root)).replace("\\", "/")
        connection.execute(
            "INSERT OR REPLACE INTO source_manifest(source_name, relative_path, size_bytes, record_count) VALUES (?, ?, ?, ?)",
            (source_name, relative, path.stat().st_size, record_count),
        )

    def _load_rxnorm(self, connection: sqlite3.Connection) -> int:
        path = self.source_root / "rxnorm" / "rrf" / "RXNCONSO.RRF"
        if not path.exists():
            raise MedicationStoreError(f"Missing RxNorm file: {path}")
        total = 0
        rows: list[tuple] = []
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle, delimiter="|", quoting=csv.QUOTE_NONE)
            for fields in reader:
                # RxNorm RXNCONSO fields: RXCUI, LAT, ..., SAB, TTY, ..., STR, ..., SUPPRESS.
                if len(fields) < 17:
                    continue
                rxcui, language, vocabulary, tty, term, suppress = (
                    fields[0], fields[1], fields[11], fields[12], fields[14], fields[16]
                )
                if vocabulary != "RXNORM" or not rxcui or not term or suppress == "Y":
                    continue
                normalized = normalize_drug_name(term)
                if not normalized:
                    continue
                rows.append((rxcui, term, normalized, tty, language, vocabulary, suppress))
                if len(rows) >= 10000:
                    connection.executemany(
                        "INSERT OR IGNORE INTO rxnorm_terms VALUES (?, ?, ?, ?, ?, ?, ?)", rows
                    )
                    total += len(rows)
                    rows.clear()
            if rows:
                connection.executemany(
                    "INSERT OR IGNORE INTO rxnorm_terms VALUES (?, ?, ?, ?, ?, ?, ?)", rows
                )
                total += len(rows)
        self._record_source(connection, "RxNorm RXNCONSO", path, total)
        connection.commit()
        return connection.execute("SELECT COUNT(*) FROM rxnorm_terms").fetchone()[0]

    def _load_csv_table(
        self,
        connection: sqlite3.Connection,
        *,
        relative_path: str,
        source_name: str,
        required: set[str],
        table: str,
        columns: Sequence[str],
        transform,
    ) -> int:
        path = self.source_root / relative_path
        if not path.exists():
            raise MedicationStoreError(f"Missing required source file: {path}")
        _require_csv_header(path, required)
        placeholders = ",".join("?" for _ in columns)
        sql = f"INSERT OR IGNORE INTO {table} ({','.join(columns)}) VALUES ({placeholders})"
        total = 0
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for batch in _batches((transform(row) for row in reader), size=5000):
                connection.executemany(sql, batch)
                total += len(batch)
        self._record_source(connection, source_name, path, total)
        connection.commit()
        return total

    def _load_onsides(self, connection: sqlite3.Connection) -> dict[str, int]:
        counts: dict[str, int] = {}
        counts["onsides_products"] = self._load_csv_table(
            connection,
            relative_path="onsides/csv/product_label.csv",
            source_name="OnSIDES product labels",
            required={"label_id", "source", "source_product_name", "source_product_id", "source_label_url"},
            table="onsides_products",
            columns=("label_id", "source", "source_product_name", "source_product_id", "source_label_url"),
            transform=lambda r: (r["label_id"], r["source"], r["source_product_name"], r["source_product_id"], r["source_label_url"]),
        )
        counts["onsides_product_rxnorm"] = self._load_csv_table(
            connection,
            relative_path="onsides/csv/product_to_rxnorm.csv",
            source_name="OnSIDES product to RxNorm",
            required={"label_id", "rxnorm_product_id"},
            table="onsides_product_rxnorm",
            columns=("label_id", "rxnorm_product_id"),
            transform=lambda r: (r["label_id"], r["rxnorm_product_id"]),
        )
        counts["onsides_rxnorm_ingredients"] = self._load_csv_table(
            connection,
            relative_path="onsides/csv/vocab_rxnorm_ingredient.csv",
            source_name="OnSIDES RxNorm ingredient vocabulary",
            required={"rxnorm_id", "rxnorm_name", "rxnorm_term_type"},
            table="onsides_rxnorm_ingredients",
            columns=("rxcui", "rxnorm_name", "rxnorm_term_type"),
            transform=lambda r: (r["rxnorm_id"], r["rxnorm_name"], r["rxnorm_term_type"]),
        )
        counts["onsides_rxnorm_products"] = self._load_csv_table(
            connection,
            relative_path="onsides/csv/vocab_rxnorm_product.csv",
            source_name="OnSIDES RxNorm product vocabulary",
            required={"rxnorm_id", "rxnorm_name", "rxnorm_term_type"},
            table="onsides_rxnorm_products",
            columns=("rxcui", "rxnorm_name", "rxnorm_term_type"),
            transform=lambda r: (r["rxnorm_id"], r["rxnorm_name"], r["rxnorm_term_type"]),
        )
        counts["onsides_product_ingredients"] = self._load_csv_table(
            connection,
            relative_path="onsides/csv/vocab_rxnorm_ingredient_to_product.csv",
            source_name="OnSIDES RxNorm product ingredient mapping",
            required={"product_id", "ingredient_id"},
            table="onsides_product_ingredients",
            columns=("product_id", "ingredient_id"),
            transform=lambda r: (r["product_id"], r["ingredient_id"]),
        )
        counts["meddra_terms"] = self._load_csv_table(
            connection,
            relative_path="onsides/csv/vocab_meddra_adverse_effect.csv",
            source_name="OnSIDES MedDRA vocabulary",
            required={"meddra_id", "meddra_name", "meddra_term_type"},
            table="meddra_terms",
            columns=("meddra_id", "meddra_name", "meddra_term_type"),
            transform=lambda r: (r["meddra_id"], r["meddra_name"], r["meddra_term_type"]),
        )
        counts["onsides_adverse_effects"] = self._load_csv_table(
            connection,
            relative_path="onsides/csv/product_adverse_effect.csv",
            source_name="OnSIDES product adverse effects",
            required={"product_label_id", "effect_id", "label_section", "effect_meddra_id", "match_method", "pred0", "pred1"},
            table="onsides_adverse_effects",
            columns=("product_label_id", "effect_id", "label_section", "effect_meddra_id", "match_method", "pred0", "pred1"),
            transform=lambda r: (r["product_label_id"], r["effect_id"], r["label_section"], r["effect_meddra_id"], r["match_method"], _float_text(r["pred0"]), _float_text(r["pred1"])),
        )
        return counts

    def _load_ddinter(self, connection: sqlite3.Connection) -> int:
        folder = self.source_root / "ddinter"
        files = sorted(folder.glob("*.csv"))
        if len(files) != 8:
            raise MedicationStoreError(
                f"Expected 8 DDInter CSV files, found {len(files)} in {folder}"
            )
        total = 0
        for path in files:
            file_count = 0
            _require_csv_header(path, {"DDInterID_A", "Drug_A", "DDInterID_B", "Drug_B", "Level"})
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                rows = (
                    (
                        row["DDInterID_A"], row["Drug_A"], normalize_drug_name(row["Drug_A"]),
                        row["DDInterID_B"], row["Drug_B"], normalize_drug_name(row["Drug_B"]),
                        row["Level"], path.name,
                    )
                    for row in reader
                    if row.get("Drug_A") and row.get("Drug_B")
                )
                for batch in _batches(rows):
                    connection.executemany(
                        "INSERT INTO ddinter_interactions(drug_a_id, drug_a, normalized_drug_a, drug_b_id, drug_b, normalized_drug_b, level, source_file) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        batch,
                    )
                    total += len(batch)
                    file_count += len(batch)
            self._record_source(connection, "DDInter 2.0", path, file_count)
        connection.commit()
        return total

    def _stream_openfda_records(self, path: Path, ijson) -> Iterator[dict[str, Any]]:
        with path.open("rb") as handle:
            for item in ijson.items(handle, "results.item"):
                if isinstance(item, dict):
                    yield item

    def _load_openfda(self, connection: sqlite3.Connection, ijson) -> dict[str, int]:
        counts: dict[str, int] = {}
        openfda_root = self.source_root / "openfda"
        if not openfda_root.is_dir():
            raise MedicationStoreError(f"Missing openFDA source directory: {openfda_root}")

        label_files = sorted((openfda_root / "label").glob("*.json"))
        if not label_files:
            raise MedicationStoreError("No extracted openFDA label JSON files were found.")
        label_count = 0
        for path in label_files:
            file_count = 0
            batch: list[tuple] = []
            map_batch: list[tuple] = []
            for index, record in enumerate(self._stream_openfda_records(path, ijson), start=1):
                openfda = record.get("openfda") or {}
                if not isinstance(openfda, dict):
                    openfda = {}
                label_id = str(record.get("id") or record.get("set_id") or f"{path.name}:{index}")
                rxcuis = openfda.get("rxcui") or []
                sections = {name: record.get(name, []) for name in OPENFDA_LABEL_SECTIONS if record.get(name)}
                batch.append((
                    label_id,
                    record.get("set_id"),
                    record.get("effective_time"),
                    _json(openfda.get("brand_name")),
                    _json(openfda.get("generic_name")),
                    _json(openfda.get("manufacturer_name")),
                    _json(openfda.get("product_ndc")),
                    _json(rxcuis),
                    _json(openfda.get("dosage_form")),
                    _json(openfda.get("route")),
                    _json(openfda.get("substance_name")),
                    _json(sections),
                    path.name,
                ))
                for rxcui in rxcuis:
                    if rxcui:
                        map_batch.append((label_id, str(rxcui)))
                if len(batch) >= 500:
                    self._insert_fda_label_batches(connection, batch, map_batch)
                    label_count += len(batch)
                    file_count += len(batch)
                    batch, map_batch = [], []
            if batch:
                self._insert_fda_label_batches(connection, batch, map_batch)
                label_count += len(batch)
                file_count += len(batch)
            self._record_source(connection, "openFDA drug label", path, file_count)
            connection.commit()
        counts["fda_labels"] = label_count

        ndc_files = sorted((openfda_root / "ndc").glob("*.json"))
        ndc_count = 0
        for path in ndc_files:
            file_count = 0
            rows = []
            for record in self._stream_openfda_records(path, ijson):
                active = record.get("active_ingredients") or []
                rows.append((
                    record.get("product_ndc"),
                    record.get("brand_name"),
                    record.get("generic_name"),
                    record.get("labeler_name"),
                    record.get("dosage_form"),
                    _json(record.get("route")),
                    _json(active),
                    record.get("marketing_status"),
                    _json(record),
                    path.name,
                ))
                if len(rows) >= 1000:
                    connection.executemany(
                        "INSERT INTO fda_ndc_products VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows
                    )
                    ndc_count += len(rows)
                    file_count += len(rows)
                    rows.clear()
            if rows:
                connection.executemany(
                    "INSERT INTO fda_ndc_products VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows
                )
                ndc_count += len(rows)
                file_count += len(rows)
            self._record_source(connection, "openFDA NDC", path, file_count)
            connection.commit()
        counts["fda_ndc_products"] = ndc_count

        for dataset in ("drugsfda", "orangebook", "shortages", "enforcement"):
            dataset_files = sorted((openfda_root / dataset).glob("*.json"))
            loaded = 0
            for path in dataset_files:
                file_count = 0
                rows = []
                for index, record in enumerate(self._stream_openfda_records(path, ijson), start=1):
                    record_id = str(
                        record.get("id")
                        or record.get("application_number")
                        or record.get("product_ndc")
                        or f"{path.name}:{index}"
                    )
                    rows.append((dataset, record_id, _json(record), path.name))
                    if len(rows) >= 1000:
                        connection.executemany(
                            "INSERT OR REPLACE INTO fda_other_records VALUES (?, ?, ?, ?)", rows
                        )
                        loaded += len(rows)
                        file_count += len(rows)
                        rows.clear()
                if rows:
                    connection.executemany(
                        "INSERT OR REPLACE INTO fda_other_records VALUES (?, ?, ?, ?)", rows
                    )
                    loaded += len(rows)
                    file_count += len(rows)
                self._record_source(connection, f"openFDA {dataset}", path, file_count)
                connection.commit()
            counts[f"fda_{dataset}"] = loaded
        return counts

    @staticmethod
    def _insert_fda_label_batches(
        connection: sqlite3.Connection, labels: list[tuple], mappings: list[tuple]
    ) -> None:
        connection.executemany(
            "INSERT OR REPLACE INTO fda_labels VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            labels,
        )
        if mappings:
            connection.executemany(
                "INSERT OR IGNORE INTO fda_label_rxnorm VALUES (?, ?)", mappings
            )


@dataclass(frozen=True)
class RxNormMatch:
    rxcui: str
    term: str
    tty: str
    normalized_term: str


@dataclass(frozen=True)
class RxNormSuggestion:
    """A spelling candidate that must be confirmed by the user."""

    query_term: str
    match: RxNormMatch
    similarity: float


class MedicationDataStore:
    """Read-only query interface used by MedicationAgent."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = Path(database_path)
        if not self.database_path.is_file():
            raise MedicationStoreError(f"Medication database not found: {self.database_path}")
        self._connection = sqlite3.connect(
            f"file:{self.database_path.resolve().as_posix()}?mode=ro", uri=True
        )
        self._connection.row_factory = sqlite3.Row
        try:
            self._connection.execute("SELECT 1 FROM rxnorm_terms LIMIT 1").fetchone()
        except sqlite3.Error as exc:
            self.close()
            raise MedicationStoreError("Medication database schema is missing or invalid.") from exc

    def close(self) -> None:
        if getattr(self, "_connection", None) is not None:
            self._connection.close()
            self._connection = None

    def __enter__(self) -> "MedicationDataStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def counts(self) -> dict[str, int]:
        tables = (
            "rxnorm_terms", "onsides_products", "onsides_product_rxnorm",
            "onsides_adverse_effects", "ddinter_interactions", "fda_labels",
            "fda_ndc_products", "fda_other_records",
        )
        return {
            table: int(self._connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            for table in tables
        }

    def find_mentions(self, message: str, *, max_mentions: int = 6) -> tuple[RxNormMatch, ...]:
        """Find explicit RxNorm names using exact normalized n-gram matches.

        Longest names win. This deliberately favors precision over fuzzy matching
        so a weak spelling match cannot silently select a different medicine.
        """
        normalized = normalize_drug_name(message)
        tokens = normalized.split()
        if not tokens:
            return ()
        # Keep query work bounded for long conversational turns.
        tokens = tokens[:80]
        candidates: set[str] = set()
        max_words = min(7, len(tokens))
        for width in range(max_words, 0, -1):
            for start in range(0, len(tokens) - width + 1):
                phrase = " ".join(tokens[start:start + width])
                if len(phrase) >= 3:
                    candidates.add(phrase)
        matches: list[RxNormMatch] = []
        # Query in bounded batches to stay below SQLite parameter limits.
        candidate_list = sorted(
            candidates,
            key=lambda value: (-len(value.split()), -len(value), value),
        )
        tty_rank = {
            "IN": 0, "PIN": 1, "SCD": 2, "SBD": 3,
            "MIN": 4, "BN": 5, "SCDG": 6, "SBDG": 7,
        }
        rows_all: list[sqlite3.Row] = []
        for batch_start in range(0, len(candidate_list), 400):
            batch = candidate_list[batch_start:batch_start + 400]
            placeholders = ",".join("?" for _ in batch)
            rows_all.extend(self._connection.execute(
                f"SELECT rxcui, term, tty, normalized_term FROM rxnorm_terms "
                f"WHERE normalized_term IN ({placeholders}) "
                "AND tty IN ('IN','PIN','SCD','SBD','MIN','BN','SCDG','SBDG','GPCK','BPCK')",
                batch,
            ).fetchall())
        rows_all.sort(key=lambda row: (
            -len(row["normalized_term"].split()),
            -len(row["normalized_term"]),
            tty_rank.get(row["tty"], 99),
            row["normalized_term"],
            row["rxcui"],
        ))
        # One best RxCUI per exact alias prevents a single word such as
        # "aspirin" from filling the result list with several product concepts.
        best_by_alias: dict[str, sqlite3.Row] = {}
        for row in rows_all:
            best_by_alias.setdefault(row["normalized_term"], row)

        seen_rxcui: set[str] = set()
        accepted_spans: list[str] = []
        for row in best_by_alias.values():
            normalized_term = row["normalized_term"]
            # Prefer the longest exact phrase; do not emit its shorter sub-term too.
            if any(
                f" {normalized_term} " in f" {span} "
                for span in accepted_spans
            ):
                continue
            if row["rxcui"] in seen_rxcui:
                continue
            seen_rxcui.add(row["rxcui"])
            accepted_spans.append(normalized_term)
            matches.append(RxNormMatch(
                rxcui=row["rxcui"], term=row["term"], tty=row["tty"],
                normalized_term=normalized_term,
            ))
            if len(matches) >= max_mentions:
                return tuple(matches)
        return tuple(matches)

    def suggest_mentions(
        self,
        message: str,
        *,
        max_suggestions: int = 3,
        min_similarity: float = 0.82,
    ) -> tuple[RxNormSuggestion, ...]:
        """Suggest likely RxNorm spelling corrections without auto-selecting them.

        Only short prefix-bounded candidate sets are compared. Suggestions are
        never treated as identified medicines until the user confirms them.
        """
        normalized = normalize_drug_name(message)
        tokens = list(dict.fromkeys(re.findall(r"[a-z0-9]+", normalized)))
        stopwords = {
            "thuoc", "thuocnao", "dung", "uống", "uong", "tac", "dung", "phu",
            "side", "effect", "effects", "adverse", "reaction", "medicine",
            "medication", "drug", "drugs", "interact", "interaction", "voi",
            "co", "khong", "cua", "toi", "ban", "cho", "biet", "hay",
            "dungchung", "together", "please", "what", "which", "does", "have",
        }
        best: dict[str, RxNormSuggestion] = {}
        for token in tokens[:40]:
            if len(token) < 6 or token in stopwords:
                continue
            prefix = token[:3] if len(token) >= 7 else token[:2]
            rows = self._connection.execute(
                """SELECT rxcui, term, tty, normalized_term
                   FROM rxnorm_terms
                   WHERE normalized_term LIKE ?
                     AND length(normalized_term) BETWEEN ? AND ?
                     AND tty IN ('IN', 'PIN')
                   ORDER BY length(normalized_term), normalized_term
                   LIMIT 1200""",
                (prefix + "%", max(4, len(token) - 2), len(token) + 2),
            ).fetchall()
            for row in rows:
                candidate = row["normalized_term"]
                score = SequenceMatcher(None, token, candidate).ratio()
                if score < min_similarity or candidate == token:
                    continue
                suggestion = RxNormSuggestion(
                    query_term=token,
                    match=RxNormMatch(
                        rxcui=row["rxcui"], term=row["term"], tty=row["tty"],
                        normalized_term=candidate,
                    ),
                    similarity=score,
                )
                current = best.get(row["rxcui"])
                if current is None or suggestion.similarity > current.similarity:
                    best[row["rxcui"]] = suggestion
        return tuple(sorted(
            best.values(), key=lambda item: (-item.similarity, item.match.term.casefold())
        )[:max_suggestions])

    def fda_single_ingredient_labels(self, term: str, *, limit: int = 10) -> tuple[dict[str, Any], ...]:
        """Single-substance labels whose substance is the ingredient or one of its salts.

        Blind v5 (2026-12-08): every label linked to the levothyroxine ingredient
        RxCUI was a combination (desiccated thyroid); the single-ingredient
        products are linked to the salt ("LEVOTHYROXINE SODIUM").
        """
        term = term.strip().lower()
        if not term:
            return ()
        rows = self._connection.execute(
            """SELECT l.* FROM fda_labels l
               WHERE json_array_length(l.substance_names_json) = 1
                 AND (lower(json_extract(l.substance_names_json, '$[0]')) = ?
                      OR lower(json_extract(l.substance_names_json, '$[0]')) LIKE ? || ' %')
               ORDER BY l.effective_time DESC LIMIT ?""",
            (term, term, limit),
        ).fetchall()
        return tuple(self._label_row(row) for row in rows)

    def fda_labels_for_rxcui(
        self, rxcui: str, *, limit: int = 5, term: str | None = None
    ) -> tuple[dict[str, Any], ...]:
        """Find labels by exact RxCUI; fall back to exact source-name matching.

        openFDA often associates a label with a clinical drug product RxCUI,
        while a user-facing RxNorm match can be an ingredient RxCUI.  The
        source-name fallback avoids silently treating that relationship as
        absent. It remains exact (case-insensitive), not fuzzy.
        """
        rows = self._connection.execute(
            """SELECT l.* FROM fda_labels l
               JOIN fda_label_rxnorm m ON m.label_id = l.label_id
               WHERE m.rxcui = ? ORDER BY l.effective_time DESC LIMIT ?""",
            (rxcui, limit),
        ).fetchall()
        if not rows and term:
            rows = self._connection.execute(
                """SELECT DISTINCT l.* FROM fda_labels l
                   WHERE EXISTS (
                       SELECT 1 FROM json_each(l.generic_names_json) x
                       WHERE lower(trim(CAST(x.value AS TEXT))) = lower(trim(?))
                   ) OR EXISTS (
                       SELECT 1 FROM json_each(l.brand_names_json) x
                       WHERE lower(trim(CAST(x.value AS TEXT))) = lower(trim(?))
                   ) OR EXISTS (
                       SELECT 1 FROM json_each(l.substance_names_json) x
                       WHERE lower(trim(CAST(x.value AS TEXT))) = lower(trim(?))
                   )
                   ORDER BY l.effective_time DESC LIMIT ?""",
                (term, term, term, limit),
            ).fetchall()
        return tuple(self._label_row(row) for row in rows)

    @staticmethod
    def _label_row(row: Any) -> dict[str, Any]:
        item = dict(row)
        item["sections"] = json.loads(item.pop("sections_json"))
        for field in (
            "brand_names", "generic_names", "manufacturer_names", "product_ndcs",
            "rxcuis", "dosage_forms", "routes", "substance_names",
        ):
            item[field] = json.loads(item.pop(f"{field}_json"))
        return item

    def adverse_effects_for_rxcui(
        self, rxcui: str, *, limit: int = 30
    ) -> tuple[dict[str, Any], ...]:
        """Return distinct MedDRA PTs from AR sections of single-ingredient products.

        OnSIDES maps product labels to RxNorm products. The old query included
        combination products whenever the requested ingredient appeared in them,
        and returned one row per label/product link. This query restricts the
        match to single-ingredient products, the adverse-reactions section, and
        one aggregated result per MedDRA term.
        """
        rows = self._connection.execute(
            """SELECT
                   e.effect_meddra_id,
                   v.meddra_name,
                   v.meddra_term_type,
                   e.label_section,
                   GROUP_CONCAT(DISTINCT p.label_id) AS source_label_ids,
                   GROUP_CONCAT(DISTINCT p.source_product_name) AS source_product_names,
                   GROUP_CONCAT(DISTINCT p.source_label_url) AS source_label_urls,
                   GROUP_CONCAT(DISTINCT e.match_method) AS match_methods
               FROM onsides_product_rxnorm pr
               JOIN onsides_product_ingredients pi
                 ON pi.product_id = pr.rxnorm_product_id
               JOIN onsides_products p
                 ON p.label_id = pr.label_id
               JOIN onsides_adverse_effects e
                 ON e.product_label_id = p.label_id
               LEFT JOIN meddra_terms v
                 ON v.meddra_id = e.effect_meddra_id
               WHERE pi.ingredient_id = ?
                 AND UPPER(COALESCE(e.label_section, '')) IN ('AR', 'ADVERSE_REACTIONS')
                 AND (
                     SELECT COUNT(DISTINCT pi2.ingredient_id)
                     FROM onsides_product_ingredients pi2
                     WHERE pi2.product_id = pr.rxnorm_product_id
                 ) = 1
                 AND (v.meddra_term_type = 'PT' OR v.meddra_term_type IS NULL)
               GROUP BY e.effect_meddra_id, v.meddra_name,
                        v.meddra_term_type, e.label_section
               ORDER BY v.meddra_name COLLATE NOCASE
               LIMIT ?""",
            (rxcui, limit),
        ).fetchall()
        return tuple(dict(row) for row in rows)

    def ingredients_for_product(self, product_rxcui: str) -> tuple[dict[str, str], ...]:
        rows = self._connection.execute(
            """SELECT i.rxcui, i.rxnorm_name, i.rxnorm_term_type
               FROM onsides_product_ingredients pi
               JOIN onsides_rxnorm_ingredients i ON i.rxcui = pi.ingredient_id
               WHERE pi.product_id = ? ORDER BY i.rxnorm_name""",
            (product_rxcui,),
        ).fetchall()
        return tuple(dict(row) for row in rows)

    def ddinter_for_pair(self, drug_a: str, drug_b: str) -> tuple[dict[str, Any], ...]:
        # DDInter mixes INN and US names (acetylsalicylic acid, but
        # acetaminophen) and stores ingredients, not brands (rivaroxaban, not
        # Xarelto): try every synonym of each name and of its ingredients.
        names_a, names_b = self.interaction_names(drug_a), self.interaction_names(drug_b)
        if not names_a or not names_b:
            return ()
        rows = []
        for a in names_a:
            for b in names_b:
                rows.extend(self._connection.execute(
                    """SELECT drug_a_id, drug_a, drug_b_id, drug_b, level, source_file
                       FROM ddinter_interactions
                       WHERE (normalized_drug_a = ? AND normalized_drug_b = ?)
                          OR (normalized_drug_a = ? AND normalized_drug_b = ?)
                       ORDER BY level""",
                    (a, b, b, a),
                ).fetchall())
        return tuple(dict(row) for row in rows)

    def ingredients_for_brand(self, name: str) -> tuple[str, ...]:
        """Ingredient names of a brand: FDA labels for US brands, a fixed map
        for brands sold only outside the US. Exact, case-insensitive."""
        from ai_healthcare.services.medication_names import NON_US_BRANDS

        key = normalize_drug_name(name)
        if key in NON_US_BRANDS:
            return NON_US_BRANDS[key]
        rows = self._connection.execute(
            """SELECT DISTINCT l.generic_names_json FROM fda_labels l
               WHERE EXISTS (
                   SELECT 1 FROM json_each(l.brand_names_json) x
                   WHERE lower(trim(CAST(x.value AS TEXT))) = lower(trim(?))
               ) LIMIT 20""",
            (name,),
        ).fetchall()
        found: list[str] = []
        for row in rows:
            for generic in json.loads(row[0] or "[]"):
                for part in re.split(r"\s+and\s+|,|/|;", str(generic), flags=re.IGNORECASE):
                    part = normalize_drug_name(part)
                    if part:
                        found.append(part)
                        base = _strip_salt(part)
                        if base and base != part:
                            found.append(base)
        return tuple(dict.fromkeys(found))

    def interaction_names(self, name: str) -> tuple[str, ...]:
        from ai_healthcare.services.medication_names import name_variants

        names = list(name_variants(name))
        for ingredient in self.ingredients_for_brand(name):
            names.extend(name_variants(ingredient))
        return tuple(dict.fromkeys(n for n in names if n))

    def search_ingredient_interactions(self, ingredients: Sequence[str]) -> tuple[dict[str, Any], ...]:
        normalized = list(dict.fromkeys(normalize_drug_name(item) for item in ingredients if item))
        normalized = [item for item in normalized if item]
        if len(normalized) < 2:
            return ()
        results: list[dict[str, Any]] = []
        for index, left in enumerate(normalized):
            for right in normalized[index + 1:]:
                results.extend(self.ddinter_for_pair(left, right))
        return tuple(results)
