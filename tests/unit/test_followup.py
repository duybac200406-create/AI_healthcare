"""Follow-up carry-over (post-demo step 2, contract followup_retrieval_contract_v1)."""

import json

from ai_healthcare.services.followup import FollowUpResolver, carry_over


class Provider:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def generate_json(self, system, user, schema, *, config=None):
        self.calls.append(json.loads(user))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def no_medicine(_):
    return False


def test_without_resolver_only_referents_carry_the_previous_message():
    prior = ("Sỏi mật là gì?",)
    assert carry_over(prior, "Có nguy hiểm không?", names_medicine=no_medicine) == "Có nguy hiểm không?"
    assert carry_over(prior, "Nó có nguy hiểm không?", names_medicine=no_medicine) == "Sỏi mật là gì?\nNó có nguy hiểm không?"
    assert carry_over((), "Nó có nguy hiểm không?", names_medicine=no_medicine) == "Nó có nguy hiểm không?"


def test_resolver_carries_from_the_topic_message_with_user_text_only():
    prior = ("Sỏi mật là gì?", "Điều trị thế nào?")
    provider = Provider('{"subjects": ["Sỏi mật", "", ""]}')
    out = carry_over(prior, "Có tái phát không?", names_medicine=no_medicine, resolver=FollowUpResolver(provider=provider))
    assert out == "Sỏi mật là gì?\nĐiều trị thế nào?\nCó tái phát không?"
    assert provider.calls[0] == {"messages": ["Sỏi mật là gì?", "Điều trị thế nào?", "Có tái phát không?"]}


def test_zero_out_of_range_invalid_or_failing_resolver_means_no_carry_over():
    prior = ("Sỏi mật là gì?",)
    for reply in ('{"subjects": ["", ""]}', '{"subjects": ["sỏi mật", "viêm xoang"]}',
                  '{"subjects": ["gan nhiễm mỡ", ""]}', '{"subjects": ["sỏi mật", "x", ""]}',
                  "not json", RuntimeError("down")):
        resolver = FollowUpResolver(provider=Provider(reply))
        assert carry_over(prior, "Viêm xoang có nguy hiểm không?", names_medicine=no_medicine,
                          resolver=resolver) == "Viêm xoang có nguy hiểm không?"
    assert resolver.failures == 1


def test_referent_rule_kept_unless_resolver_handles_referents():
    prior = ("Tôi bị đau lưng",)
    provider = Provider('{"subjects": ["đau lưng", "đau vai gáy"]}')
    resolver = FollowUpResolver(provider=provider)
    text = "Thế còn đau vai gáy thì sao?"
    assert carry_over(prior, text, names_medicine=no_medicine, resolver=resolver) == f"{prior[0]}\n{text}"
    assert provider.calls == []
    assert carry_over(prior, text, names_medicine=no_medicine, resolver=resolver, resolver_for_referents=True) == text


def test_topic_message_is_always_kept_with_at_most_two_later_ones():
    prior = ("a bệnh gì?", "b?", "c?", "d?")
    out = carry_over(prior, "e?", names_medicine=no_medicine, resolver=FollowUpResolver(provider=Provider('{"subjects": ["a", "", "", "", ""]}')))
    assert out == "a bệnh gì?\nc?\nd?\ne?"


def test_switch_back_carries_the_latest_subject_only():
    from ai_healthcare.services.followup import MessageSubjects as M, topic_index

    prior = ("Tôi bị gout", "Vợ tôi thì bị đau nửa đầu")
    assert topic_index(prior, "Uống thuốc gì cho đỡ?", M(subjects=["gout", "Đau nửa đầu", ""])) == 2
    assert topic_index(prior, "Uống thuốc gì cho đỡ?", M(subjects=["gout", "", ""])) == 1
    # A subject copied from another message does not count for this one.
    assert topic_index(prior, "Uống thuốc gì?", M(subjects=["gout", "gout", ""])) == 1
    # The current message names its own subject: no carry-over.
    assert topic_index(prior, "Còn gout có lâu khỏi hơn không?", M(subjects=["gout", "đau nửa đầu", "gout"])) == 0
    # A "current" subject not written in the current message is ignored.
    assert topic_index(prior, "Uống thuốc gì?", M(subjects=["gout", "đau nửa đầu", "đau nửa đầu"])) == 2
    assert topic_index(("Bị goutte",), "x?", M(subjects=["gout", ""])) == 0  # whole words only


def test_an_aspect_of_the_question_is_not_a_subject():
    from ai_healthcare.services.followup import MessageSubjects as M, topic_index

    prior = ("Loãng xương là bệnh gì?", "Làm sao để phòng ngừa?")
    assert topic_index(prior, "Chẩn đoán bằng cách nào?", M(subjects=["loãng xương", "phòng ngừa", "chẩn đoán"])) == 1
    assert topic_index(prior, "Có nguy hiểm không?", M(subjects=["loãng xương", "nguyên nhân do đâu?", ""])) == 1
