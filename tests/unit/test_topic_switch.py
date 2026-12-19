import pytest

from ai_healthcare.orchestration.topic_switch import asks_other_topic
from ai_healthcare.schemas.conversation import ConversationState
from ai_healthcare.services.conversation_service import _close_episode


@pytest.mark.parametrize("text", [
    "bệnh gút là gì", "Bệnh gút là gì?", "thế nào là tiểu đường", "sởi có lây không",
    "viêm gan B lây qua đường nào", "cách phòng sốt xuất huyết", "hen suyễn có di truyền không",
])
def test_a_question_naming_its_own_topic_leaves(text):
    assert asks_other_topic(text)


@pytest.mark.parametrize("text", [
    "nguyên nhân là gì?", "nó có lây không", "bệnh này là gì", "đau khoảng 2 ngày",
    "có, hơi buồn nôn", "tôi bị đau bụng là gì", "mẹ tôi bị gút là gì", "không",
    "vẫn còn đau", "khoảng 39 độ",
])
def test_a_reply_or_a_question_about_the_symptom_stays(text):
    assert not asks_other_topic(text)


def test_a_safety_episode_is_never_closed():
    state = ConversationState(conversation_id="c", phase="awaiting_safety_response",
                              episode_user_texts=("x",), safety_level="possible")
    assert _close_episode(state, keep_last_episode=True) is state
