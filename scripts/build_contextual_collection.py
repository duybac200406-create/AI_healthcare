"""Post-demo step 3: a copy of the medical collection whose chunk vectors carry
their page context (contextual retrieval, cheap variant).

Every point of the source collection is copied with the same id and payload.
Chunk records are re-embedded (bge-m3) from "<page title>\\n<section title>\\n<chunk>"
instead of the chunk alone; the stored ``content`` is unchanged, so quotes are
still checked against the original text. Other records keep their vectors.
The source collection is only read. The target must not exist yet.

    $env:PYTHONPATH = "src"
    python scripts/build_contextual_collection.py [--target <name>]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
QDRANT = "http://127.0.0.1:6333"
SOURCE = "medical_knowledge_bge_m3_niddk_nhlbi_medlineplus_selfcare_v2"
TARGET = "medical_kb_bge_m3_selfcare_v2_titlectx_v1"  # <= 63 characters (VectorStoreConfig)
BATCH = 16
KEYWORD_FIELDS = ("record_type", "language", "document_id", "chunk_id", "pipeline_fingerprint",
                  "embedding_model", "source_type", "medical_domain")


def context_text(payload: dict, doc_title: str) -> str:
    title = (payload.get("title") or doc_title or "").strip()
    section = (payload.get("section_title") or "").strip()
    lines = [title] if title else []
    if section and section.casefold() != title.casefold():
        lines.append(section)
    return "\n".join([*lines, payload["content"]])


def scroll_all(client: httpx.Client) -> list[dict]:
    points, offset = [], None
    while True:
        body = {"limit": 500, "with_payload": True, "with_vector": True}
        if offset is not None:
            body["offset"] = offset
        result = client.post(f"{QDRANT}/collections/{SOURCE}/points/scroll", json=body).raise_for_status().json()["result"]
        points.extend(result["points"])
        offset = result.get("next_page_offset")
        if offset is None:
            return points


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default=TARGET)
    args = parser.parse_args()
    from ai_healthcare.providers.ollama_embedding_provider import OllamaEmbeddingProvider

    client = httpx.Client(timeout=120)
    if client.get(f"{QDRANT}/collections/{args.target}").status_code == 200:
        raise SystemExit(f"{args.target} already exists; this script never modifies a collection")
    source_info = client.get(f"{QDRANT}/collections/{SOURCE}").raise_for_status().json()["result"]
    points = scroll_all(client)
    doc_titles: dict[str, str] = {}
    for p in points:
        title = (p["payload"].get("title") or "").strip()
        if title:
            doc_titles.setdefault(p["payload"]["document_id"], title)
    chunks = [p for p in points if p["payload"].get("record_type") == "chunk"]
    texts = [context_text(p["payload"], doc_titles.get(p["payload"]["document_id"], "")) for p in chunks]
    print(f"{len(points)} points, {len(chunks)} chunks to re-embed", flush=True)

    embedder = OllamaEmbeddingProvider(model="bge-m3")
    vectors: dict[str, list[float]] = {}
    started = time.time()
    for start in range(0, len(chunks), BATCH):
        batch = chunks[start:start + BATCH]
        for p, v in zip(batch, embedder.embed_many(texts[start:start + BATCH])):
            vectors[p["id"]] = list(v)
        if start % (BATCH * 40) == 0:
            print(f"  {start + len(batch)}/{len(chunks)} {time.time() - started:.0f}s", flush=True)

    client.put(f"{QDRANT}/collections/{args.target}", json={
        "vectors": source_info["config"]["params"]["vectors"], "on_disk_payload": True}).raise_for_status()
    for field in KEYWORD_FIELDS:
        client.put(f"{QDRANT}/collections/{args.target}/index",
                   json={"field_name": field, "field_schema": "keyword"}).raise_for_status()
    for start in range(0, len(points), 256):
        batch = [{"id": p["id"], "payload": p["payload"], "vector": vectors.get(p["id"], p["vector"])}
                 for p in points[start:start + 256]]
        client.put(f"{QDRANT}/collections/{args.target}/points?wait=true", json={"points": batch}).raise_for_status()
    count = client.post(f"{QDRANT}/collections/{args.target}/points/count", json={"exact": True}).json()["result"]["count"]
    print(f"{args.target}: {count} points", flush=True)

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    sidecar = {
        "schema_version": "1.0", "artifact_type": "qdrant_index_build_provenance",
        "reconstruction_status": "recorded_at_build", "artifact_name": args.target,
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "audit_code_commit": commit,
        "collection": {"name": args.target, "points_count": count, "vector": source_info["config"]["params"]["vectors"],
                       "chunks": len(chunks), "documents": len(doc_titles)},
        "build_recipe": {"script": "scripts/build_contextual_collection.py", "source_collection": SOURCE,
                         "embedded_text": "page title, section title (when different), chunk content; payload unchanged",
                         "embedding_model": "bge-m3", "batch_size": BATCH},
        "embedded_text_sha256": hashlib.sha256("\n\x00".join(texts).encode("utf-8")).hexdigest(),
    }
    out = ROOT / "data" / "manifests" / "index_builds" / f"{args.target}.provenance.json"
    out.write_text(json.dumps(sidecar, indent=1), encoding="utf-8")
    print("provenance:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
