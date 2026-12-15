from ai_healthcare.agents.consistency import SemanticConsistency, evidence_segments


class BagEmbedder:
    """Deterministic stand-in: a bag of 'concept' words -> vector."""
    CONCEPTS = ["prevent", "fever", "urinate", "antibiotic", "pain"]
    VI = {"phòng ngừa": "prevent", "sốt": "fever", "đi tiểu": "urinate", "kháng sinh": "antibiotic", "đau": "pain"}

    def __init__(self):
        self.calls = 0

    def embed_many(self, texts):
        self.calls += 1
        out = []
        for t in texts:
            low = t.lower()
            for vi, en in self.VI.items():
                low = low.replace(vi, en)
            out.append([float(c in low) + 0.01 for c in self.CONCEPTS])
        return out


EVIDENCE = ["You may have a UTI if you notice pain when you urinate. Treatment is with antibiotics."]


def test_segments_include_sentences_and_adjacent_pairs():
    segs = evidence_segments(["First sentence here. Second sentence here.\n- a list item here"])
    assert "First sentence here." in segs and "First sentence here. Second sentence here." in segs
    assert "a list item here" in segs


def test_claim_saying_what_the_evidence_says_passes_and_invented_advice_fails():
    checker = SemanticConsistency(BagEmbedder(), threshold=0.8)
    assert checker.consistent("Điều trị bằng kháng sinh.", EVIDENCE)
    assert not checker.consistent("Để phòng ngừa, hãy uống nhiều nước.", EVIDENCE)


def test_embeddings_are_cached():
    embedder = BagEmbedder()
    checker = SemanticConsistency(embedder, threshold=0.8)
    checker.score("Điều trị bằng kháng sinh.", EVIDENCE)
    checker.score("Điều trị bằng kháng sinh.", EVIDENCE)
    assert embedder.calls == 1
