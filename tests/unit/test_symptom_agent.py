import json
import logging

import pytest

from ai_healthcare.agents.symptom import (
    SymptomAgent,
    SymptomGenerationError,
    SymptomInputError,
)
from ai_healthcare.orchestration.agent_registry import AgentRegistry
from ai_healthcare.orchestration.orchestrator import Orchestrator
from ai_healthcare.providers.base import GenerationConfig
from ai_healthcare.schemas.agent import AgentTask
from ai_healthcare.schemas.symptom import SymptomExtractionOutput, SymptomMention


class FakeProvider:
    model = "qwen3:8b"

    def __init__(self, output: str) -> None:
        self.output = output
        self.calls = []
        self.configs = []

    def generate_json(
        self,
        system_prompt,
        user_prompt,
        json_schema,
        *,
        config=None,
    ):
        self.calls.append(
            (system_prompt, user_prompt, json_schema)
        )
        self.configs.append(config)
        return self.output


def make_output(
    *,
    status="extracted",
    symptoms=None,
    follow_up_questions=None,
):
    payload = {
        "status": status,
        "symptoms": symptoms if symptoms is not None else [],
        "follow_up_questions": (
            follow_up_questions
            if follow_up_questions is not None
            else []
        ),
    }
    return json.dumps(payload, ensure_ascii=False)


def make_symptom(
    *,
    name="phát ban",
    reported_text="nổi mẩn đỏ",
    polarity="present",
    onset_text=None,
    duration_text=None,
    severity_text=None,
    body_site_text=None,
):
    return {
        "name": name,
        "reported_text": reported_text,
        "polarity": polarity,
        "onset_text": onset_text,
        "duration_text": duration_text,
        "severity_text": severity_text,
        "body_site_text": body_site_text,
    }


def make_task(agent="symptom"):
    return AgentTask(
        task_id="task_1",
        agent=agent,
        objective="Extract explicitly reported symptoms from the message.",
    )


def make_agent(output=None, **kwargs):
    provider = FakeProvider(
        output if output is not None else make_output(
            symptoms=[make_symptom()]
        )
    )
    agent = SymptomAgent(
        provider=provider,
        **kwargs,
    )
    return agent, provider


def test_agent_name():
    agent, _ = make_agent()
    assert agent.name == "symptom"


def test_extracts_symptoms_with_verbatim_source_spans():
    message = "Tôi bị nổi mẩn đỏ và ngứa ở cánh tay từ sáng nay."

    generated = make_output(
        symptoms=[
            make_symptom(
                name="phát ban",
                reported_text="nổi mẩn đỏ",
                onset_text="từ sáng nay",
                body_site_text="ở cánh tay",
            ),
            make_symptom(
                name="ngứa",
                reported_text="ngứa",
                onset_text="từ sáng nay",
                body_site_text="ở cánh tay",
            ),
        ]
    )

    agent, provider = make_agent(generated)

    output = agent.execute(
        make_task(),
        {"user_message": message},
    )

    assert isinstance(output, SymptomExtractionOutput)
    assert output.status == "extracted"
    assert len(output.symptoms) == 2
    assert output.symptoms[0].name == "phát ban"
    assert output.symptoms[0].reported_text == "nổi mẩn đỏ"
    assert output.symptoms[0].body_site_text == "ở cánh tay"
    assert output.symptoms[1].name == "ngứa"
    assert len(provider.calls) == 1


def test_extracts_negated_and_present_symptoms_separately():
    message = "Tôi không sốt nhưng hơi đau đầu."

    generated = make_output(
        symptoms=[
            make_symptom(
                name="sốt",
                reported_text="không sốt",
                polarity="absent",
            ),
            make_symptom(
                name="đau đầu",
                reported_text="đau đầu",
                polarity="present",
            ),
        ]
    )

    agent, _ = make_agent(generated)

    output = agent.execute(
        make_task(),
        {"user_message": message},
    )

    assert output.symptoms[0].polarity == "absent"
    assert output.symptoms[1].polarity == "present"


def test_no_symptoms_is_a_valid_result():
    agent, _ = make_agent(
        make_output(status="no_symptoms")
    )

    output = agent.execute(
        make_task(),
        {"user_message": "Dị ứng latex là gì?"},
    )

    assert output.status == "no_symptoms"
    assert output.symptoms == ()



def test_needs_clarification_accepts_follow_up_questions():
    agent, _ = make_agent(
        make_output(
            status="needs_clarification",
            follow_up_questions=[
                "Bạn có thể mô tả rõ hơn cảm giác đó không?"
            ],
        )
    )

    output = agent.execute(
        make_task(),
        {"user_message": "Tôi cảm thấy có gì đó không ổn."},
    )

    assert output.status == "needs_clarification"
    assert len(output.follow_up_questions) == 1


def test_needs_clarification_rejects_missing_follow_up_questions():
    agent, provider = make_agent(
        make_output(
            status="needs_clarification",
            follow_up_questions=[],
        )
    )

    with pytest.raises(SymptomGenerationError):
        agent.execute(
            make_task(),
            {"user_message": "Tôi cảm thấy có gì đó không ổn."},
        )

    assert len(provider.calls) == 1


def test_rejects_source_text_not_present_in_user_message():
    agent, provider = make_agent(
        make_output(
            symptoms=[
                make_symptom(
                    reported_text="sốt",
                )
            ]
        )
    )

    with pytest.raises(
        SymptomGenerationError,
        match="source span",
    ):
        agent.execute(
            make_task(),
            {"user_message": "Tôi bị đau đầu."},
        )

    assert len(provider.calls) == 1


def test_discards_optional_attribute_not_present_in_source():
    agent, _ = make_agent(
        make_output(
            symptoms=[
                make_symptom(
                    reported_text="nổi mẩn đỏ",
                    duration_text="3 ngày",
                )
            ]
        )
    )

    output = agent.execute(
        make_task(),
        {"user_message": "Tôi bị nổi mẩn đỏ."},
    )

    assert len(output.symptoms) == 1
    assert output.symptoms[0].duration_text is None


@pytest.mark.parametrize(
    "invalid_output",
    [
        "not-json",
        '{"status":"invalid","symptoms":[],"follow_up_questions":[]}',
        '{"status":"extracted","symptoms":[],"follow_up_questions":[]}',
        '{"status":"no_symptoms","symptoms":[{"name":"sốt"}]}',
    ],
)
def test_rejects_invalid_model_output(invalid_output):
    agent, _ = make_agent(invalid_output)

    with pytest.raises(SymptomGenerationError):
        agent.execute(
            make_task(),
            {"user_message": "Tôi bị đau đầu."},
        )


def test_rejects_patient_record_context():
    agent, provider = make_agent()

    with pytest.raises(
        SymptomInputError,
        match="does not accept patient-record",
    ):
        agent.execute(
            make_task(),
            {
                "user_message": "Tôi bị đau đầu.",
                "patient_record": {"diagnosis": "test"},
            },
        )

    assert provider.calls == []


def test_requires_user_message():
    agent, provider = make_agent()

    with pytest.raises(
        SymptomInputError,
        match="user_message",
    ):
        agent.execute(make_task(), {})

    assert provider.calls == []


def test_rejects_wrong_user_message_type():
    agent, provider = make_agent()

    with pytest.raises(
        SymptomInputError,
        match="string",
    ):
        agent.execute(
            make_task(),
            {"user_message": 123},
        )

    assert provider.calls == []


def test_rejects_blank_and_oversized_messages():
    agent, provider = make_agent(max_message_chars=5)

    with pytest.raises(SymptomInputError, match="blank"):
        agent.execute(
            make_task(),
            {"user_message": "   "},
        )

    with pytest.raises(SymptomInputError, match="length limit"):
        agent.execute(
            make_task(),
            {"user_message": "123456"},
        )

    assert provider.calls == []


def test_rejects_task_for_another_agent():
    agent, provider = make_agent()

    with pytest.raises(
        SymptomInputError,
        match="another agent",
    ):
        agent.execute(
            make_task(agent="medical_rag"),
            {"user_message": "Tôi bị đau đầu."},
        )

    assert provider.calls == []


def test_passes_generation_config_to_provider():
    config = GenerationConfig(
        temperature=0.2,
        num_ctx=8192,
        num_predict=512,
    )

    agent, provider = make_agent(
        generation_config=config,
    )

    agent.execute(
        make_task(),
        {"user_message": "Tôi bị nổi mẩn đỏ."},
    )

    assert provider.configs == [config]


def test_agent_runs_through_existing_orchestrator():
    agent, _ = make_agent()

    registry = AgentRegistry()
    registry.register(agent)

    orchestrator = Orchestrator(registry=registry)

    plan = {
        "intent": "symptom_question",
        "status": "ready",
        "tasks": [
            {
                "task_id": "task_1",
                "agent": "symptom",
                "objective": "Extract explicitly reported symptoms.",
            }
        ],
    }

    results = orchestrator.execute_plan(
        plan,
        context={
            "request_id": "symptom-test-001",
            "user_message": "Tôi bị nổi mẩn đỏ.",
        },
    )

    assert len(results) == 1
    assert results[0].status == "succeeded"
    assert isinstance(
        results[0].output,
        SymptomExtractionOutput,
    )


def test_no_symptoms_rejects_unnecessary_follow_up_questions():
    agent, provider = make_agent(
        make_output(
            status="no_symptoms",
            follow_up_questions=[
                "Bạn có đang bị đau đầu không?"
            ],
        )
    )

    with pytest.raises(SymptomGenerationError):
        agent.execute(
            make_task(),
            {"user_message": "Dị ứng latex là gì?"},
        )

    assert len(provider.calls) == 1


def test_extracts_multiple_symptoms_using_independent_exact_spans():
    message = "Mấy bữa nay tui bị nhức đầu với chóng mặt."

    generated = make_output(
        symptoms=[
            make_symptom(
                name="nhức đầu",
                reported_text="nhức đầu",
                polarity="present",
            ),
            make_symptom(
                name="chóng mặt",
                reported_text="chóng mặt",
                polarity="present",
            ),
        ]
    )

    agent, _ = make_agent(generated)

    output = agent.execute(
        make_task(),
        {"user_message": message},
    )

    assert len(output.symptoms) == 2

    assert output.symptoms[0].reported_text == "nhức đầu"
    assert output.symptoms[1].reported_text == "chóng mặt"

    for symptom in output.symptoms:
        assert symptom.reported_text in message


def test_temporal_schema_fields_have_distinct_descriptions():
    agent, _ = make_agent()

    properties = (
        agent.generation_schema[
            "$defs"
        ]["SymptomMention"]["properties"]
    )

    onset_description = properties["onset_text"]["description"]
    duration_description = properties["duration_text"]["description"]

    assert "when the symptom" in onset_description
    assert "how long the symptom" in duration_description
    assert onset_description != duration_description


def test_system_prompt_distinguishes_onset_and_duration():
    agent, _ = make_agent()

    prompt = agent._system_prompt

    assert "## 5.1 Onset" in prompt
    assert "## 5.2 Duration" in prompt
    assert "Do not use an onset phrase as a duration." in prompt
    assert "Never copy the same phrase into both fields." in prompt
    assert (
        "If the message only states an elapsed duration, populate"
        in prompt
    )


def test_rejects_normalized_name_as_non_verbatim_reported_text():
    message = (
        "Mấy hôm nay em cứ buồn nôn, "
        "ăn gì cũng thấy khó chịu."
    )

    generated = make_output(
        symptoms=[
            make_symptom(
                name="khó chịu khi ăn",
                reported_text="khó chịu khi ăn",
                duration_text="Mấy hôm nay",
            )
        ]
    )

    agent, _ = make_agent(generated)

    with pytest.raises(
        SymptomGenerationError,
        match="reported_text",
    ):
        agent.execute(
            make_task(),
            {"user_message": message},
        )


def test_accepts_normalized_name_with_verbatim_reported_text():
    message = (
        "Mấy hôm nay em cứ buồn nôn, "
        "ăn gì cũng thấy khó chịu."
    )

    generated = make_output(
        symptoms=[
            make_symptom(
                name="khó chịu khi ăn",
                reported_text="ăn gì cũng thấy khó chịu",
                duration_text="Mấy hôm nay",
            )
        ]
    )

    agent, _ = make_agent(generated)

    output = agent.execute(
        make_task(),
        {"user_message": message},
    )

    symptom = output.symptoms[0]

    assert symptom.name == "khó chịu khi ăn"
    assert symptom.reported_text == "ăn gì cũng thấy khó chịu"
    assert symptom.duration_text == "Mấy hôm nay"
    assert symptom.onset_text is None


def test_preserves_same_text_at_distinct_source_occurrences():
    message = (
        "Hôm qua tôi bị đau đầu. "
        "Hôm nay tôi lại bị đau đầu."
    )

    generated = make_output(
        symptoms=[
            make_symptom(
                name="đau đầu",
                reported_text="đau đầu",
            ),
            make_symptom(
                name="đau đầu",
                reported_text="đau đầu",
            ),
        ]
    )

    agent, _ = make_agent(generated)
    output = agent.execute(
        make_task(),
        {"user_message": message},
    )

    assert len(output.symptoms) == 2
    assert [
        item.reported_text for item in output.symptoms
    ] == ["đau đầu", "đau đầu"]


def test_removes_duplicate_beyond_source_occurrences(caplog):
    message = "Tôi bị đau đầu."

    generated = make_output(
        symptoms=[
            make_symptom(
                name="đau đầu",
                reported_text="đau đầu",
            ),
            make_symptom(
                name="đau đầu",
                reported_text="đau đầu",
            ),
        ]
    )

    agent, _ = make_agent(generated)

    with caplog.at_level(
        logging.WARNING,
        logger="ai_healthcare.agents.symptom",
    ):
        output = agent.execute(
            make_task(),
            {"user_message": message},
        )

    assert len(output.symptoms) == 1
    assert "removed_duplicate_mentions=1" in caplog.text
    assert output.symptoms[0].name == "đau đầu"
    assert output.symptoms[0].polarity == "present"


def test_preserves_shared_span_with_distinct_names(caplog):
    message = "Tôi bị đau đầu và chóng mặt."
    shared_span = "đau đầu và chóng mặt"

    generated = make_output(
        symptoms=[
            make_symptom(
                name="đau đầu",
                reported_text=shared_span,
            ),
            make_symptom(
                name="chóng mặt",
                reported_text=shared_span,
            ),
        ]
    )

    agent, _ = make_agent(generated)

    with caplog.at_level(
        logging.WARNING,
        logger="ai_healthcare.agents.symptom",
    ):
        output = agent.execute(
            make_task(),
            {"user_message": message},
        )

    assert len(output.symptoms) == 2
    assert "shared_span_multiple_names=1" in caplog.text
    assert {
        item.name
        for item in output.symptoms
    } == {"đau đầu", "chóng mặt"}

    assert {
        item.reported_text
        for item in output.symptoms
    } == {shared_span}

def test_preserves_conflicting_polarities_and_logs_conflict(caplog):
    message = "Tôi bị đau đầu."

    generated = make_output(
        symptoms=[
            make_symptom(
                name="đau đầu",
                reported_text="đau đầu",
                polarity="present",
            ),
            make_symptom(
                name="đau đầu",
                reported_text="đau đầu",
                polarity="present",
            ),
            make_symptom(
                name="đau đầu",
                reported_text="đau đầu",
                polarity="absent",
            ),
            make_symptom(
                name="đau đầu",
                reported_text="đau đầu",
                polarity="absent",
            ),
        ]
    )

    agent, _ = make_agent(generated)

    with caplog.at_level(
        logging.WARNING,
        logger="ai_healthcare.agents.symptom",
    ):
        output = agent.execute(
            make_task(),
            {"user_message": message},
        )

    assert len(output.symptoms) == 2

    assert {
        item.polarity for item in output.symptoms
    } == {"present", "absent"}

    assert "removed_duplicate_mentions=2" in caplog.text
    assert "shared_span_multiple_polarities=1" in caplog.text


def test_rejects_reported_text_that_is_only_part_of_a_word():
    message = "Tôi thấy nauseated."

    generated = make_output(
        symptoms=[
            make_symptom(
                name="nausea",
                reported_text="nausea",
            )
        ]
    )

    agent, _ = make_agent(generated)

    with pytest.raises(
        SymptomGenerationError,
        match="part of a source token",
    ):
        agent.execute(
            make_task(),
            {"user_message": message},
        )


def test_occurrence_count_respects_word_boundaries():
    message = "Tôi thấy nausea và nauseated."

    generated = make_output(
        symptoms=[
            make_symptom(
                name="nausea",
                reported_text="nausea",
            ),
            make_symptom(
                name="nausea",
                reported_text="nausea",
            ),
        ]
    )

    agent, _ = make_agent(generated)

    output = agent.execute(
        make_task(),
        {"user_message": message},
    )

    assert len(output.symptoms) == 1
    assert output.symptoms[0].reported_text == "nausea"
    assert output.symptoms[0].name == "nausea"


def test_aligns_case_only_reported_text_to_exact_source():
    message = "Emotions were very flat for the first month or so."

    generated = make_output(
        symptoms=[
            make_symptom(
                name="flat affect",
                reported_text="emotions were very flat",
            )
        ]
    )

    agent, _ = make_agent(generated)

    output = agent.execute(
        make_task(),
        {"user_message": message},
    )

    assert len(output.symptoms) == 1
    assert output.symptoms[0].reported_text == (
        "Emotions were very flat"
    )
    assert (
        output.symptoms[0].reported_text in message
    )


def test_rejects_ambiguous_case_insensitive_source_matches():
    message = "Pain was mild. Later, pain returned."

    generated = make_output(
        symptoms=[
            make_symptom(
                name="pain",
                reported_text="PAIN",
            )
        ]
    )

    agent, _ = make_agent(generated)

    with pytest.raises(
        SymptomGenerationError,
        match="multiple source surfaces",
    ):
        agent.execute(
            make_task(),
            {"user_message": message},
        )


def test_rejects_non_contiguous_span_with_omitted_quotes():
    message = (
        'The only reason I came off was "noise" '
        "in my head similar to an electric arc "
        "from a welding machine."
    )

    generated = make_output(
        symptoms=[
            make_symptom(
                name="brain zaps",
                reported_text=(
                    "noise in my head similar to an electric arc "
                    "from a welding machine"
                ),
            )
        ]
    )

    agent, _ = make_agent(generated)

    with pytest.raises(
        SymptomGenerationError,
        match="source span",
    ):
        agent.execute(
            make_task(),
            {"user_message": message},
        )


# --------------------------------------------------------------------------
# S2 contract (approved 2026-11-28): an invalid mention is dropped and
# counted; valid mentions are kept; no invalid span is ever accepted.


def test_invalid_mention_is_dropped_and_valid_mentions_are_kept():
    agent, _ = make_agent(
        make_output(
            symptoms=[
                make_symptom(name="headache", reported_text="đau đầu"),
                make_symptom(name="fever", reported_text="sốt cao"),
                make_symptom(name="nausea", reported_text="buồn nôn"),
            ]
        )
    )
    result = agent.execute(
        make_task(), {"user_message": "Tôi bị đau đầu và buồn nôn từ sáng."}
    )
    assert [m.reported_text for m in result.symptoms] == ["đau đầu", "buồn nôn"]
    assert result.rejected_mention_count == 1
    assert result.rejected_reasons == ("no_source_match",)
    message = "Tôi bị đau đầu và buồn nôn từ sáng."
    assert all(m.reported_text in message for m in result.symptoms)


def test_partial_token_and_ambiguous_casing_are_rejection_reasons():
    agent, _ = make_agent(
        make_output(
            symptoms=[
                make_symptom(name="pain", reported_text="pain"),
                make_symptom(name="nausea", reported_text="ausea"),
                make_symptom(name="gerd", reported_text="gerd"),
            ]
        )
    )
    result = agent.execute(
        make_task(), {"user_message": "I have pain and nausea. GERD or Gerd?"}
    )
    assert [m.reported_text for m in result.symptoms] == ["pain"]
    assert result.rejected_reasons == ("partial_token_match", "ambiguous_source_casing")


def test_all_mentions_rejected_is_still_an_explicit_failure():
    agent, _ = make_agent(
        make_output(symptoms=[make_symptom(reported_text="sốt")])
    )
    with pytest.raises(SymptomGenerationError, match="All extracted mentions were rejected"):
        agent.execute(make_task(), {"user_message": "Tôi bị đau đầu."})


def test_rejection_fields_are_not_in_the_generation_schema():
    agent, provider = make_agent(make_output(symptoms=[make_symptom(reported_text="đau đầu")]))
    properties = agent.generation_schema["properties"]
    assert "rejected_mention_count" not in properties
    assert "rejected_reasons" not in properties
    assert "RejectionReason" not in json.dumps(agent.generation_schema)
    agent.execute(make_task(), {"user_message": "Tôi bị đau đầu."})
    system_prompt = provider.calls[0][0]
    assert "rejected_mention_count" not in system_prompt


def test_model_cannot_set_agent_only_rejection_fields():
    payload = json.loads(make_output(symptoms=[make_symptom(reported_text="đau đầu")]))
    payload["rejected_mention_count"] = 5
    payload["rejected_reasons"] = ["no_source_match"] * 5
    agent, _ = make_agent(json.dumps(payload, ensure_ascii=False))
    result = agent.execute(make_task(), {"user_message": "Tôi bị đau đầu."})
    assert result.rejected_mention_count == 0
    assert result.rejected_reasons == ()


def test_default_output_budget_matches_measured_configuration():
    # name_vi made long extractions exceed 2048 tokens (S6 CADEC dev: 5 of 7
    # new invalid-JSON documents needed 2167-2751); evaluators use this default.
    agent, provider = make_agent()

    agent.execute(
        make_task(),
        {"user_message": "Tôi bị nổi mẩn đỏ."},
    )

    assert provider.configs == [GenerationConfig(num_predict=4096)]


def test_generation_schema_requires_a_vietnamese_label():
    agent, _ = make_agent()
    mention = agent.generation_schema["$defs"]["SymptomMention"]
    assert "name_vi" in mention["required"]
    assert mention["properties"]["name_vi"]["type"] == "string"
    assert mention["properties"]["name_vi"]["minLength"] == 1


def test_name_vi_stays_optional_for_stored_outputs():
    # Older predictions and fixtures have no name_vi; they must still load.
    mention = SymptomMention(
        name="fever", reported_text="sốt", polarity="present",
        onset_text=None, duration_text=None, severity_text=None, body_site_text=None,
    )
    assert mention.name_vi is None
    assert mention.display_name == "fever"


def test_display_name_prefers_the_vietnamese_label():
    mention = SymptomMention(
        name="fever", name_vi="sốt", reported_text="sốt", polarity="present",
        onset_text=None, duration_text=None, severity_text=None, body_site_text=None,
    )
    assert mention.display_name == "sốt"


def _mention(name, name_vi, reported_text, polarity="present"):
    return {"name": name, "name_vi": name_vi, "reported_text": reported_text, "polarity": polarity,
            "onset_text": None, "duration_text": None, "severity_text": None, "body_site_text": None}


def test_absent_vietnamese_label_drops_the_negation_word():
    message = "Tôi không ho nhưng không ngủ được."
    agent, _ = make_agent(make_output(symptoms=[
        _mention("cough", "không ho", "không ho", "absent"),
        _mention("insomnia", "không ngủ được", "không ngủ được", "present"),
    ]))
    out = agent.execute(make_task(), {"user_message": message})
    labels = {m.reported_text: m.name_vi for m in out.symptoms}
    assert labels == {"không ho": "ho", "không ngủ được": "không ngủ được"}


def test_medical_history_is_context_not_a_mention():
    message = "Em khó thở, em có tiền sử hen suyễn."
    agent, _ = make_agent(make_output(symptoms=[
        _mention("shortness of breath", "khó thở", "khó thở"),
        _mention("asthma", "hen suyễn", "tiền sử hen suyễn", "absent"),
    ]))
    out = agent.execute(make_task(), {"user_message": message})
    assert [m.reported_text for m in out.symptoms] == ["khó thở"]
    assert out.rejected_reasons == ("medical_history_context",)


def test_history_only_message_becomes_no_symptoms():
    message = "Tien su tang huyet ap 5 nam."
    agent, _ = make_agent(make_output(symptoms=[
        _mention("hypertension history", "tăng huyết áp", "Tien su tang huyet ap"),
    ]))
    out = agent.execute(make_task(), {"user_message": message})
    assert out.status == "no_symptoms" and out.symptoms == ()
    assert out.rejected_reasons == ("medical_history_context",)


def test_unaccented_user_text_keeps_the_users_own_span():
    # The model restored diacritics in its quote of an unaccented message.
    agent, _ = make_agent(make_output(symptoms=[
        make_symptom(name="tiêu chảy", reported_text="tiêu chảy"),
        make_symptom(name="môi khô", reported_text="môi khô"),
    ]))
    output = agent.execute(make_task(), {"user_message": "be nha em bi tieu chay, moi kho"})
    assert [m.reported_text for m in output.symptoms] == ["tieu chay", "moi kho"]


def test_accented_user_word_is_never_replaced_by_another_accented_word():
    agent, _ = make_agent(make_output(symptoms=[make_symptom(reported_text="tôi")]))
    with pytest.raises(SymptomGenerationError, match="source span"):
        agent.execute(make_task(), {"user_message": "Ăn tỏi xong bị đau bụng."})
