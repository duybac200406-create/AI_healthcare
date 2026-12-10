"""Deterministic complaint anchor (orchestration/complaint_anchor.py)."""

from ai_healthcare.agents.base import BaseAgent
from ai_healthcare.orchestration.complaint_anchor import ComplaintAnchoredSymptomAgent, find_complaint
from ai_healthcare.schemas.symptom import SymptomExtractionOutput, SymptomMention


class Fixed(BaseAgent):
    def __init__(self, output):
        self.output = output

    @property
    def name(self):
        return "symptom"

    def execute(self, task, context):
        return self.output


def _run(output, text):
    return ComplaintAnchoredSymptomAgent(Fixed(output)).execute(None, {"user_message": text})


def test_missed_complaint_is_added_as_an_exact_excerpt():
    text = "Tôi hay bị Say xe, nên uống thuốc gì?"
    out = _run(SymptomExtractionOutput(status="no_symptoms"), text)
    assert out.status == "extracted"
    (mention,) = out.symptoms
    assert mention.reported_text == "Say xe" and mention.reported_text in text
    assert mention.name == "motion sickness" and mention.polarity == "present"
    assert mention.duration_text is None  # the gate still decides whether to ask


def test_model_symptoms_are_kept_unchanged():
    found = SymptomExtractionOutput(status="extracted", symptoms=(SymptomMention(
        name="nausea", name_vi="buồn nôn", reported_text="buồn nôn", polarity="present",
        onset_text=None, duration_text=None, severity_text=None, body_site_text=None),))
    assert _run(found, "say xe buồn nôn") is found


def test_negated_or_unknown_text_adds_nothing():
    empty = SymptomExtractionOutput(status="no_symptoms")
    assert _run(empty, "Tôi không bị say xe nữa") is empty
    assert _run(empty, "Giá thuốc bao nhiêu?") is empty
    assert find_complaint("Tôi đau bụng âm ỉ") is None


def test_runtime_default_is_one_clarifying_round(monkeypatch):
    from ai_healthcare.services.runtime import RuntimeConfig

    monkeypatch.delenv("AI_HEALTHCARE_MAX_CLARIFICATION_ROUNDS", raising=False)
    assert RuntimeConfig.from_env().max_clarification_rounds == 1
    monkeypatch.setenv("AI_HEALTHCARE_MAX_CLARIFICATION_ROUNDS", "2")
    assert RuntimeConfig.from_env().max_clarification_rounds == 2
