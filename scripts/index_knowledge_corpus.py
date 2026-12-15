"""Index the combined knowledge corpus into a NEW Qdrant collection.

Source sets (each validated against its own manifest and rules):
  medlineplus_4b_lite       MedlinePlus symptom-focused summaries (14)
  medquad_niddk_digestive   MedQuAD / NIDDK digestive-diseases pages (36)
  medquad_nhlbi             MedQuAD / NHLBI heart, lung, blood and sleep pages (88)
  medlineplus_full          MedlinePlus English health topics, full XML (982; not in the default sets)
  selfcare_v1               NIH institute self-care / treatment pages (12; symptom plan day 3)
  selfcare_v2               6 CDC self-care pages saved by the user (route A, 2026-12-11)
  psychology_v2             psychology_v1 + 18 MedlinePlus everyday-concern topics (74; separate collection)
  psychology_v1             Psychology Support corpus: MedlinePlus, NIMH, VA PTSD, WHO (EN+VI) (56; separate collection)

Uses the structure-aware chunker. Existing collections are never overwritten.

Usage (PowerShell, repository root):
    python scripts/index_knowledge_corpus.py --validate-only
    python scripts/index_knowledge_corpus.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx
from pydantic import ValidationError

from ai_healthcare.ingestion.structured_chunker import STRUCTURED_CHUNKER_VERSION
from ai_healthcare.ingestion.structured_indexer import StructuredDocumentIndexer
from ai_healthcare.providers.ollama_embedding_provider import (
    DEFAULT_EMBEDDING_MODEL,
    OllamaEmbeddingProvider,
)
from ai_healthcare.schemas.document import MedicalDocument
from ai_healthcare.schemas.vector import VectorSearchFilter, VectorStoreConfig
from ai_healthcare.vectorstores.qdrant_store import QdrantVectorStore

ROOT = Path(__file__).resolve().parents[1]
QDRANT_URL = "http://127.0.0.1:6333"
EMBEDDING_MODEL = DEFAULT_EMBEDDING_MODEL
VECTOR_SIZE = 1024
DEFAULT_COLLECTION = "medical_knowledge_bge_m3_4b_lite_niddk_nhlbi_structured_v1"
PROTECTED = frozenset(
    {
        "medical_knowledge_bge_m3_multidomain_pilot_v1",
        "medical_knowledge_bge_m3_multidomain_plaintext_v1",
        "medical_knowledge_bge_m3_symptom_4b_lite_plaintext_v1",
        "medical_knowledge_bge_m3_symptom_4b_lite_structured_v1",
        "medical_knowledge_bge_m3_4b_lite_niddk_structured_v1",
        "medical_knowledge_bge_m3_4b_lite_niddk_nhlbi_structured_v1",
        "medical_knowledge_bge_m3_niddk_nhlbi_medlineplus_v1",
        "psychology_knowledge_bge_m3_v1",
        "medical_knowledge_bge_m3_niddk_nhlbi_medlineplus_selfcare_v1",
        "psychology_knowledge_bge_m3_v2",
        "medical_knowledge_bge_m3_niddk_nhlbi_medlineplus_selfcare_v2",
    }
)


class ValidationFailure(RuntimeError):
    pass


def _validate_medlineplus(doc: MedicalDocument) -> list[str]:
    problems = []
    if doc.source_type != "health_topic_summary":
        problems.append("unexpected source_type")
    if doc.source_url is None or doc.source_url.host != "medlineplus.gov":
        problems.append("source URL must be on medlineplus.gov")
    if doc.source_name != "MedlinePlus, National Library of Medicine":
        problems.append("unexpected source organization")
    if doc.source_last_updated is None:
        problems.append("missing source_last_updated")
    if not doc.license or "public domain" not in doc.license.casefold():
        problems.append("missing public-domain attribution")
    if len(doc.content.strip()) < 500:
        problems.append("content shorter than 500 characters")
    return problems


def _validate_medquad(doc: MedicalDocument) -> list[str]:
    problems = []
    if doc.source_type != "other":
        problems.append("unexpected source_type")
    if doc.source_url is None or "niddk.nih.gov" not in str(doc.source_url.host):
        problems.append("source URL must be on niddk.nih.gov")
    if not doc.source_name.startswith("NIDDK"):
        problems.append("unexpected source organization")
    if not doc.license or "CC BY 4.0" not in doc.license:
        problems.append("missing CC BY 4.0 attribution")
    if len(doc.content.strip()) < 1000:
        problems.append("content shorter than 1000 characters")
    return problems


def _validate_medquad_nhlbi(doc: MedicalDocument) -> list[str]:
    problems = []
    if doc.source_type != "other":
        problems.append("unexpected source_type")
    if doc.source_url is None or "nhlbi.nih.gov" not in str(doc.source_url.host):
        problems.append("source URL must be on nhlbi.nih.gov")
    if not doc.source_name.startswith("NHLBI"):
        problems.append("unexpected source organization")
    if not doc.license or "CC BY 4.0" not in doc.license:
        problems.append("missing CC BY 4.0 attribution")
    if len(doc.content.strip()) < 1000:
        problems.append("content shorter than 1000 characters")
    return problems


_PSYCHOLOGY_HOSTS = {"www.nimh.nih.gov", "www.ptsd.va.gov", "iris.who.int", "medlineplus.gov"}


def _validate_psychology(doc: MedicalDocument) -> list[str]:
    """Psychology corpus v1 (user approval 2026-12-03): every document carries
    its licence and comes from an approved host; no US crisis numbers."""
    problems = []
    if doc.medical_domain != "mental_health":
        problems.append("domain must be mental_health")
    if doc.source_url is None or doc.source_url.host not in _PSYCHOLOGY_HOSTS:
        problems.append("source host not approved")
    if not doc.license or not any(k in doc.license for k in ("Public domain", "CC BY-NC-SA 3.0")):
        problems.append("missing licence statement")
    if doc.language not in {"en", "vi"}:
        problems.append("language must be en or vi")
    if len(doc.content.strip()) < 500:
        problems.append("content shorter than 500 characters")
    if re.search(r"\b988\b|\b911\b", doc.content):
        problems.append("contains a US crisis number")
    return problems


_SELFCARE_HOSTS = {"www.niddk.nih.gov", "www.niams.nih.gov", "www.nei.nih.gov", "www.nidcd.nih.gov",
                   "www.cdc.gov", "wwwnc.cdc.gov", "www.fda.gov"}  # FDA: approved list 2026-12-10, used from v3


def _validate_selfcare(doc: MedicalDocument) -> list[str]:
    """Self-care corpus v1 (symptom management plan, user approval 2026-12-10)."""
    problems = []
    if doc.source_type != "public_health_guidance":
        problems.append("unexpected source_type")
    if doc.source_url is None or doc.source_url.host not in _SELFCARE_HOSTS:
        problems.append("source host not approved")
    if not doc.license or not doc.license.startswith("Public domain"):
        problems.append("missing public-domain attribution")
    if doc.language != "en":
        problems.append("language must be en")
    if len(doc.content.strip()) < 1000:
        problems.append("content shorter than 1000 characters")
    if re.search(r"\b911\b|\b988\b|1-800", doc.content):
        problems.append("contains a US phone number")
    return problems


@dataclass(frozen=True)
class SourceSet:
    name: str
    directory: Path
    manifest: Path
    validate: Callable[[MedicalDocument], list[str]]


SETS = {
    s.name: s
    for s in (
        SourceSet(
            "medlineplus_4b_lite",
            ROOT / "data" / "samples" / "medlineplus_symptom_4b_lite_v1",
            ROOT / "data" / "manifests" / "medlineplus_symptom_4b_lite_v1.json",
            _validate_medlineplus,
        ),
        SourceSet(
            "medquad_niddk_digestive",
            ROOT / "data" / "samples" / "medquad_niddk_digestive_v1",
            ROOT / "data" / "manifests" / "medquad_niddk_digestive_v1.json",
            _validate_medquad,
        ),
        SourceSet(
            # Full MedlinePlus health topics (depth contract v1, change B); built by
            # scripts/build_medlineplus_full_corpus.py into git-ignored data/external/.
            "medlineplus_full",
            ROOT / "data" / "external" / "medlineplus_full_v1",
            ROOT / "data" / "manifests" / "medlineplus_full_v1.json",
            _validate_medlineplus,
        ),
        SourceSet(
            # Built by scripts/build_selfcare_corpus.py into git-ignored data/external/.
            "selfcare_v1",
            ROOT / "data" / "external" / "selfcare_v1",
            ROOT / "data" / "manifests" / "selfcare_corpus_v1.json",
            _validate_selfcare,
        ),
        SourceSet(
            "psychology_v1",
            ROOT / "data" / "external" / "psychology_v1" / "docs",
            ROOT / "data" / "manifests" / "psychology_corpus_v1.json",
            _validate_psychology,
        ),
        SourceSet(
            # 6 CDC pages saved by the user from a browser (2026-12-11, route A);
            # built by scripts/build_selfcare_corpus.py --version v2.
            "selfcare_v2",
            ROOT / "data" / "external" / "selfcare_v2",
            ROOT / "data" / "manifests" / "selfcare_corpus_v2.json",
            _validate_selfcare,
        ),
        SourceSet(
            # 2026-12-15: CDC/NEI/NIDCD/FDA pages on spread, prevention and home care;
            # built by scripts/build_selfcare_corpus.py --version v3.
            "selfcare_v3",
            ROOT / "data" / "external" / "selfcare_v3",
            ROOT / "data" / "manifests" / "selfcare_corpus_v3.json",
            _validate_selfcare,
        ),
        SourceSet(
            # v1 + 18 MedlinePlus everyday-concern topics (info block, 2026-12-11);
            # built by scripts/build_psychology_corpus_v2.py.
            "psychology_v2",
            ROOT / "data" / "external" / "psychology_v2" / "docs",
            ROOT / "data" / "manifests" / "psychology_corpus_v2.json",
            _validate_psychology,
        ),
        SourceSet(
            "medquad_nhlbi",
            ROOT / "data" / "samples" / "medquad_nhlbi_v1",
            ROOT / "data" / "manifests" / "medquad_nhlbi_v1.json",
            _validate_medquad_nhlbi,
        ),
    )
}


def load_set(source_set: SourceSet) -> list[MedicalDocument]:
    try:
        manifest = json.loads(source_set.manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValidationFailure(f"Cannot read manifest {source_set.manifest}") from exc
    expected = {s["document_id"]: s for s in manifest.get("sources", [])}
    if not expected:
        raise ValidationFailure(f"{source_set.name}: manifest lists no sources.")

    files = sorted(source_set.directory.glob("*.json"))
    if len(files) != len(expected):
        raise ValidationFailure(
            f"{source_set.name}: manifest lists {len(expected)}, found {len(files)} files."
        )

    documents = []
    for path in files:
        try:
            doc = MedicalDocument.model_validate(
                json.loads(path.read_text(encoding="utf-8"))
            )
        except (OSError, json.JSONDecodeError, ValidationError) as exc:
            raise ValidationFailure(f"Invalid file {path.name}: {type(exc).__name__}") from exc
        entry = expected.get(doc.document_id)
        if entry is None:
            raise ValidationFailure(f"{doc.document_id} is not in the manifest.")
        if entry.get("medical_domain") != doc.medical_domain:
            raise ValidationFailure(f"Domain mismatch for {doc.document_id}.")
        problems = source_set.validate(doc)
        if problems:
            raise ValidationFailure(f"{doc.document_id}: " + "; ".join(problems))
        documents.append(doc)
    return documents


def assert_collection_free(name: str) -> None:
    try:
        with httpx.Client(timeout=10.0) as client:
            response = client.get(f"{QDRANT_URL}/collections")
            response.raise_for_status()
            collections = response.json()["result"]["collections"]
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        raise ValidationFailure(f"Cannot reach Qdrant at {QDRANT_URL}. Is it running?") from exc
    if name in {c.get("name") for c in collections}:
        raise ValidationFailure(f"Collection already exists: {name}. Choose another name.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sets", nargs="+", choices=sorted(SETS),
                        default=sorted(s for s in SETS if s not in {"medlineplus_full", "psychology_v1", "psychology_v2", "selfcare_v1", "selfcare_v2", "selfcare_v3"}))
    parser.add_argument("--collection-name", default=DEFAULT_COLLECTION)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.collection_name in PROTECTED or not args.collection_name.strip():
        parser.error("Refusing a blank or protected collection name.")

    print("=== KNOWLEDGE CORPUS INDEXING ===")
    print("COLLECTION:", args.collection_name)
    print("CHUNKER:", STRUCTURED_CHUNKER_VERSION, "| EMBEDDING:", EMBEDDING_MODEL)

    documents: list[MedicalDocument] = []
    try:
        for name in args.sets:
            loaded = load_set(SETS[name])
            print(f"SET {name}: PASS ({len(loaded)} documents)")
            documents.extend(loaded)
        ids = [d.document_id for d in documents]
        if len(ids) != len(set(ids)):
            raise ValidationFailure("Duplicate document_id across sets.")
        if not args.validate_only:
            assert_collection_free(args.collection_name)
    except ValidationFailure as exc:
        print("VALIDATION FAILED:", exc, file=sys.stderr)
        return 1

    domains = Counter(d.medical_domain for d in documents)
    print("TOTAL DOCUMENTS:", len(documents), "| DOMAINS:", dict(sorted(domains.items())))
    if args.validate_only:
        print("VALIDATE-ONLY: nothing was written.")
        return 0

    config = VectorStoreConfig(
        collection_name=args.collection_name,
        vector_size=VECTOR_SIZE,
        distance="cosine",
        embedding_model=EMBEDDING_MODEL,
    )
    done = 0
    try:
        with OllamaEmbeddingProvider(model=EMBEDDING_MODEL, timeout=180.0) as embedder:
            with QdrantVectorStore(url=QDRANT_URL, config=config, timeout=30.0) as store:
                store.ensure_collection()
                indexer = StructuredDocumentIndexer(
                    embedding_provider=embedder,
                    vector_store=store,
                    max_chars=1200,
                    batch_size=16,
                )
                total_chunks = 0
                for doc in documents:
                    ingestion = indexer.index_document(doc)
                    count = store.count(VectorSearchFilter(document_ids=(doc.document_id,)))
                    if count != ingestion.chunk_count:
                        raise RuntimeError(f"Chunk count mismatch for {doc.document_id}.")
                    total_chunks += ingestion.chunk_count
                    done += 1
                    print(f"INDEXED {done}/{len(documents)} {doc.document_id} chunks={ingestion.chunk_count}")

                active = sum(
                    store.count(VectorSearchFilter(medical_domains=(d,))) for d in domains
                )
                if active != total_chunks:
                    raise RuntimeError(f"Active chunk mismatch: {active} != {total_chunks}.")
                print("TOTAL ACTIVE CHUNKS:", active)
                print("INDEXING STATUS: PASS")
                print("COLLECTION:", args.collection_name)
    except Exception as exc:
        print("INDEXING FAILED:", f"{type(exc).__name__}: {exc}", file=sys.stderr)
        if done:
            print(f"PARTIAL: {done}/{len(documents)} done. Rerun with a NEW --collection-name.",
                  file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
