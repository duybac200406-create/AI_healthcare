"""List tier-A teen-code candidates from the ViSoLex dictionary (MIT).

Source: https://github.com/HaDung2002/visolex, dict/dictionary.json at commit
2ec88c6a5e5684897150a361aa8b4a72173f1594 (sha256 caa0bca0...ab690).

A candidate is kept only when:
- the key is one lowercase token of letters/digits, at most 6 characters;
- the key is NOT a well-formed Vietnamese syllable (so real words never change);
- ViSoLex gives exactly one normalized form, which differs from the key and
  whose syllables are all well-formed.

The output is a review list, not the lexicon: every entry that ends up in
services/teencode_lexicon.py was read by hand.

    python scripts/build_teencode_candidates.py <dictionary.json> <out.json>
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from ai_healthcare.services.vi_syllable import is_vietnamese_syllable

_KEY = re.compile(r"^[a-zđàáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ0-9]{1,6}$")


def candidates(dictionary: dict) -> dict[str, str]:
    kept: dict[str, str] = {}
    for key, entry in dictionary.items():
        if not isinstance(entry, dict):
            continue
        forms = [f.strip() for f in entry.get("normalized", []) if isinstance(f, str) and f.strip()]
        forms = list(dict.fromkeys(forms))
        if len(forms) != 1:
            continue
        key = key.strip()
        if not _KEY.match(key) or not re.search(r"[a-zđ]", key):
            continue
        if is_vietnamese_syllable(key):
            continue
        target = forms[0].casefold()
        if target == key or not all(is_vietnamese_syllable(s) for s in target.split()):
            continue
        kept[key] = target
    return dict(sorted(kept.items()))


def main(argv: list[str]) -> int:
    source, out = Path(argv[1]), Path(argv[2])
    data = json.loads(source.read_text(encoding="utf-8"))
    found = candidates(data)
    out.write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(found)} candidates -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
