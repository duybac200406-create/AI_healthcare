"""Re-translate cached segments that violate the current translator glossary
(contract data/evaluation/translation_cache_repair_contract_v1.json).

Every "ok" segment whose Vietnamese lacks an accepted rendering of a glossary
term in its English is translated again by the production MedicalTranslator
(one retry with the terms, then rejection). Kept when the result passes;
otherwise the row becomes "failed" and is not shown. A copy of the database is
written first. The log holds counts only.

    $env:PYTHONPATH = "src"
    python scripts/repair_translation_cache.py --dry-run
    python scripts/repair_translation_cache.py
"""

from __future__ import annotations

import argparse
import collections
import shutil
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

DB_PATH = ROOT / "data" / "local" / "translation_cache" / "segments_hunyuan_v1.sqlite3"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--db", type=Path, default=DB_PATH)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    from ai_healthcare.services.medical_translator import GLOSSARY, MedicalTranslator, glossary_violations

    db = sqlite3.connect(args.db)
    rows = db.execute("SELECT key, en, vi FROM segment WHERE status = 'ok'").fetchall()
    todo = [(k, en) for k, en, vi in rows if glossary_violations(en, vi or "", GLOSSARY)]
    terms = collections.Counter(t for k, en, vi in rows for t in glossary_violations(en, vi or "", GLOSSARY))
    print(f"ok segments {len(rows)}, violating {len(todo)}: {dict(terms.most_common())}")
    if args.dry_run or not todo:
        return 0
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = args.db.with_name(f"{args.db.stem}.before_repair_{stamp}{args.db.suffix}")
    db.close()
    shutil.copy2(args.db, backup)
    print(f"backup: {backup}")
    db = sqlite3.connect(args.db)
    translator = MedicalTranslator()
    repaired = failed = 0
    started = time.perf_counter()
    try:
        for n, (key, en) in enumerate(todo, 1):
            t0 = time.perf_counter()
            result = translator.translate(en)
            seconds = round(time.perf_counter() - t0, 2)
            if result.text is not None:
                db.execute("UPDATE segment SET vi = ?, retried = ?, seconds = ?, created = ? WHERE key = ?",
                           (result.text, int(result.retried), seconds, datetime.now(timezone.utc).isoformat(), key))
                repaired += 1
            else:
                db.execute("UPDATE segment SET status = 'failed', retried = 1, seconds = ?, created = ? WHERE key = ?",
                           (seconds, datetime.now(timezone.utc).isoformat(), key))
                failed += 1
            db.commit()
            if n % 25 == 0:
                print(f"{n}/{len(todo)} repaired={repaired} failed={failed} "
                      f"{(time.perf_counter() - started) / n:.2f} s/segment", flush=True)
    finally:
        translator.close()
        db.close()
    print(f"done: {len(todo)} segments, repaired {repaired}, failed {failed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
