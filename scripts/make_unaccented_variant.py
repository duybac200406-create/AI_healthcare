"""Write an unaccented copy of a question set (diacritics removed, đ -> d).

Used for the unaccented-input dev measurement (contract
data/evaluation/medical_rag_unaccented_contract_v1.json). The output keeps
ids and labels; only the 'question' field changes. Write it outside the
repository when the input contains the user's text.

Usage:
    python scripts/make_unaccented_variant.py IN.jsonl [IN2.jsonl ...] --out OUT.jsonl
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path


def strip_diacritics(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", text)
    return unicodedata.normalize("NFC", "".join(c for c in decomposed if not unicodedata.combining(c)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for path in args.inputs:
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                row = json.loads(line)
                row["question"] = strip_diacritics(row["question"])
                rows.append(row)
    args.out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} items to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
