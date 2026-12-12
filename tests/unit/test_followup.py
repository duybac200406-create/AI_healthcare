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
    provider = Provider('{"topic_message": 1}')
    out = carry_over(prior, "Có tái phát không?", names_medicine=no_medicine, resolver=FollowUpResolver(provider=provider))
    assert out == "Sỏi mật là gì?\nĐiều trị thế nào?\nCó tái phát không?"
    assert provider.calls[0] == {"earlier": {"1": "Sỏi mật là gì?", "2": "Điều trị thế nào?"}, "current": "Có tái phát không?"}


def test_zero_out_of_range_invalid_or_failing_resolver_means_no_carry_over():
    prior = ("Sỏi mật là gì?",)
    for reply in ('{"topic_message": 0}', '{"topic_message": 5}', "not json", RuntimeError("down")):
        resolver = FollowUpResolver(provider=Provider(reply))
        assert carry_over(prior, "Viêm xoang có nguy hiểm không?", names_medicine=no_medicine,
                          resolver=resolver) == "Viêm xoang có nguy hiểm không?"
    assert resolver.failures == 1


def test_referent_rule_kept_unless_resolver_handles_referents():
    prior = ("Tôi bị đau lưng",)
    provider = Provider('{"topic_message": 0}')
    resolver = FollowUpResolver(provider=provider)
    text = "Thế còn đau vai gáy thì sao?"
    assert carry_over(prior, text, names_medicine=no_medicine, resolver=resolver) == f"{prior[0]}\n{text}"
    assert provider.calls == []
    assert carry_over(prior, text, names_medicine=no_medicine, resolver=resolver, resolver_for_referents=True) == text


def test_topic_message_is_always_kept_with_at_most_two_later_ones():
    prior = ("a bệnh gì?", "b?", "c?", "d?")
    out = carry_over(prior, "e?", names_medicine=no_medicine, resolver=FollowUpResolver(provider=Provider('{"topic_message": 1}')))
    assert out == "a bệnh gì?\nc?\nd?\ne?"
