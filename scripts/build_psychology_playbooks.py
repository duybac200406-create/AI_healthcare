"""Build data/psychology_playbooks/playbooks_v1.json from the reviewed playbook
file (agent-authored, independently reviewed; psychology v3, 2026-12-06).

Every section source quote must be a verbatim substring of its corpus
document (psychology_v1 or psychology_v2_additions); sources are numbered per
playbook and carried with title and URL so the runtime needs no corpus.

  python scripts/build_psychology_playbooks.py --reviewed data/local/psychology_playbooks/playbooks_reviewed_v1.json \n      data/local/psychology_playbooks/playbooks_reviewed_v1_add.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC_DIRS = (ROOT / "data" / "external" / "psychology_v1" / "docs",
            ROOT / "data" / "external" / "psychology_v2_additions" / "docs")
OUT = ROOT / "data" / "psychology_playbooks" / "playbooks_v1.json"


def norm(text: str) -> str:
    return " ".join(text.split())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--reviewed", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    docs = {}
    for folder in DOC_DIRS:
        for path in sorted(folder.glob("*.json")) if folder.exists() else ():
            d = json.loads(path.read_text(encoding="utf-8"))
            docs[d["document_id"]] = d
    parts = [json.loads(path.read_text(encoding="utf-8")) for path in args.reviewed]
    data = {"author": "; ".join(sorted({x.get("author") or "" for x in parts})),
            "reviewer": "; ".join(sorted({x.get("reviewer") or "" for x in parts})),
            "review_changes": [c for x in parts for c in x.get("review_changes", [])],
            "playbooks": [b for x in parts for b in x["playbooks"]]}
    ids = [b["id"] for b in data["playbooks"]]
    if len(ids) != len(set(ids)):
        print(f"duplicate playbook ids: {ids}")
        return 1
    problems, books = [], []
    for pb in data["playbooks"]:
        numbered: dict[str, int] = {}
        sources, sections = [], []
        for sec in pb["sections"]:
            refs = []
            for src in sec.get("sources", []):
                doc = docs.get(src["doc_id"])
                if doc is None:
                    problems.append(f"{pb['id']}: unknown doc {src['doc_id']}")
                    continue
                if norm(src["quote"]) not in norm(doc["content"]):
                    problems.append(f"{pb['id']}: quote not verbatim in {src['doc_id']}: {src['quote'][:60]}")
                    continue
                # one reference number per document (like a citation list);
                # its supporting quotes are kept together
                key = src["doc_id"]
                if key not in numbered:
                    numbered[key] = len(numbered) + 1
                    sources.append({"n": numbered[key], "doc_id": src["doc_id"],
                                    "title": f"{doc['title']} – {doc['source_name']}",
                                    "url": doc["source_url"], "licence": doc["license"], "quotes": []})
                entry = sources[numbered[key] - 1]
                if src["quote"] not in entry["quotes"]:
                    entry["quotes"].append(src["quote"])
                if numbered[key] not in refs:
                    refs.append(numbered[key])
            sections.append({"heading_vi": sec["heading_vi"], "text_vi": sec["text_vi"], "refs": refs})
        books.append({k: pb[k] for k in ("id", "title_vi", "situation_en", "applies_when_en", "not_when_en")}
                     | {"sections": sections, "sources": sources})
    for book in books:
        for src in book["sources"]:
            src["quote"] = " … ".join(src.pop("quotes"))
    if problems:
        print("\n".join(problems))
        return 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "version": "playbooks_v1",
        "built_from": [path.resolve().relative_to(ROOT).as_posix() for path in args.reviewed],
        "author": data.get("author"), "reviewer": data.get("reviewer"),
        "review_changes": data.get("review_changes", []), "playbooks": books,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(books)} playbooks, "
          f"{sum(len(b['sources']) for b in books)} sources")
    from ai_healthcare.agents.playbooks import PlaybookLibrary  # validates language and refs
    PlaybookLibrary.load(OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
