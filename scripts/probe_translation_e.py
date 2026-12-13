"""Day-2 probe of lever E: offline Hunyuan-MT cost, per segment vs numbered batches.
Corpus text only (public sources). Usage: python scripts/probe_translation_e.py <out_outside_repo>
"""
import json, random, re, sys, time
from pathlib import Path
import httpx
from ai_healthcare.services.medical_translator import MedicalTranslator, clean_translation, glossary_violations, GLOSSARY

OUT = Path(sys.argv[1])
C = "medical_knowledge_bge_m3_niddk_nhlbi_medlineplus_selfcare_v2"
SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
pts = httpx.post(f"http://127.0.0.1:6333/collections/{C}/points/scroll",
                 json={"limit": 2000, "with_payload": ["content"], "with_vector": False}, timeout=60).json()["result"]["points"]
chunks = [p["payload"]["content"] for p in pts if (p.get("payload") or {}).get("content")]
random.seed(14)
segs = []
for c in random.sample(chunks, 6):
    segs += [s.strip() for s in SPLIT.split(c) if len(s.strip()) >= 3]
segs = segs[:40]
from ai_healthcare.services import call_trace
call_trace.enable(OUT.with_suffix(".trace.jsonl"))
tr = MedicalTranslator()
tr.translate("Warm up.")

t0 = time.perf_counter()
single = [tr.translate(s).text for s in segs]
t_single = time.perf_counter() - t0

BATCH_PROMPT = ("Translate each numbered line below into Vietnamese. Keep the same numbers, one output line per "
                "input line, without additional explanation.\n\n{text}")
t0 = time.perf_counter()
batched, misaligned = [], 0
for i in range(0, len(segs), 10):
    group = segs[i:i + 10]
    text = "\n".join(f"{k + 1}. {s}" for k, s in enumerate(group))
    tr.num_predict = 2048
    out = tr._call(BATCH_PROMPT.format(text=text))
    got = {}
    for line in out.splitlines():
        m = re.match(r"\s*(\d+)[.)]\s*(.*)", line)
        if m:
            got[int(m.group(1))] = m.group(2).strip()
    if len(got) != len(group):
        misaligned += 1
    batched += [got.get(k + 1) for k in range(len(group))]
t_batch = time.perf_counter() - t0
viol_s = sum(bool(t) and bool(glossary_violations(s, t, GLOSSARY)) for s, t in zip(segs, single))
viol_b = sum(bool(t) and bool(glossary_violations(s, t, GLOSSARY)) for s, t in zip(segs, batched))
print(json.dumps({"segments": len(segs), "chars": sum(map(len, segs)),
                  "single_s_per_seg": round(t_single / len(segs), 2), "batch_s_per_seg": round(t_batch / len(segs), 2),
                  "batch_groups_misaligned": misaligned, "single_missing": sum(t is None for t in single),
                  "batch_missing": sum(t is None for t in batched),
                  "glossary_violations_single": viol_s, "glossary_violations_batch": viol_b}))
OUT.write_text("\n\n".join(f"EN: {s}\nA : {a}\nB : {b}" for s, a, b in zip(segs, single, batched)), encoding="utf-8")
tr.close()
