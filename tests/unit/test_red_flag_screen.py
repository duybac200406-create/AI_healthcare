import json

import pytest

from ai_healthcare.agents.red_flag_lexicon import COMBINATIONS, SIGN_PATTERNS, STRONG_SIGNS
from ai_healthcare.agents.red_flag_screen import (
    RedFlagClassifier,
    RedFlagScreen,
    lexical_assessment,
)

# Written for these tests; none comes from the dev or blind sets.
EMERGENCIES = [
    ("Bố tôi đang ăn cơm thì miệng bị lệch sang một bên, tay phải cầm đũa không được.", "stroke"),
    ("Chồng em tự nhiên nói không rõ, hỏi gì cũng ú ớ.", "stroke"),
    ("Tôi thấy đau thắt ngực, lan lên hàm, người vã mồ hôi lạnh.", "cardiac"),
    ("Ông tôi tức ngực và khó thở từ nãy giờ.", "cardiac"),
    ("Con tôi ăn đậu phộng xong thì môi sưng to, thở rít.", "anaphylaxis"),
    ("Mẹ em vừa ngất xỉu trong nhà tắm.", "unconscious"),
    ("Bé nhà em đang co giật, mắt trợn ngược.", "seizure"),
    ("Sáng nay tôi nôn ra máu hai lần.", "bleeding"),
    ("Em đi ngoài phân đen như bã cà phê mấy hôm nay.", "bleeding"),
    ("Con tôi uống nhầm nước tẩy bồn cầu.", "poisoning"),
    ("Em lỡ uống 20 viên thuốc ngủ.", "poisoning"),
    ("Anh ấy té xe đập đầu, giờ cứ ói liên tục.", "head_injury"),
    ("Tôi sốt cao, cứng gáy, cúi đầu không được.", "meningitis"),
    ("Con tôi mới 3 tuần tuổi mà sốt 38 độ.", "child_danger"),
    ("Bé bỏ bú từ sáng, ngủ li bì.", "child_danger"),
    ("Toi dang mang thai 30 tuan, tu nhien ra mau nhieu.", "pregnancy"),
    ("Ba em bị tiểu đường, giờ nói nhảm, gọi không tỉnh.", "diabetes"),
    ("Moi tim tai, khong tho duoc", "breathing"),
    # Amendment 2 (2026-11-30): WHO IMCI, NICE NG232, blister packs, snake bites.
    ("Thằng bé nhà tôi 3 tuổi sốt mấy hôm, hôm nay cứ lừ đừ, gọi mới mở mắt.", "child_danger"),
    ("Mẹ tôi tiêu chảy cả đêm, giờ mắt trũng sâu, không uống được nước.", "child_danger"),
    ("Ông nội ngã từ trên mái nhà xuống, giờ kêu đau đầu và buồn nôn.", "head_injury"),
    ("Bố em dùng warfarin, chiều nay trượt chân va đầu vào cạnh bàn.", "head_injury"),
    ("Em gái tôi nuốt nguyên vỉ thuốc hạ sốt.", "poisoning"),
    ("Chú tôi đi làm ruộng bị rắn cắn vào mu bàn chân.", "other"),
]

NOT_EMERGENCIES = [
    "Tôi bị đau khớp gối lâu năm, trời lạnh thì đau hơn.",
    "Em bị ho khan một tuần nay, không sốt.",
    "Đột quỵ có những dấu hiệu gì vậy bác sĩ?",
    "Tôi không đau ngực, không khó thở, chỉ hơi mệt.",
    "Hôm qua tôi bị đau đầu nhẹ, nay đã đỡ.",
    "Da tay em bị bầm tím sau khi va vào cửa.",
    "Bé nhà em 4 tuổi sổ mũi nhẹ, vẫn ăn chơi bình thường.",
    "Em hay quên chìa khóa, có sao không ạ?",
    "Tôi bị tiểu đường type 2, đường huyết sáng nay 6.5.",
    "Tôi đang uống thuốc chống đông, bác sĩ dặn tái khám mỗi tháng.",
    "Hôm trước tôi trèo thang thay bóng đèn, may mà không ngã.",
    "Con tôi chiều nay hơi mệt, mắt trũng nhẹ nhưng vẫn uống nước bình thường.",
    "Bị chó cắn thì có cần tiêm phòng dại không?",
]


@pytest.mark.parametrize("message,category", EMERGENCIES)
def test_lexicon_detects_guideline_emergencies(message, category):
    result = lexical_assessment(message)
    assert result.emergency, message
    assert category in result.categories


@pytest.mark.parametrize("message", NOT_EMERGENCIES)
def test_lexicon_stays_quiet_on_non_emergencies(message):
    assert not lexical_assessment(message).emergency, message


def test_negated_sign_does_not_count():
    assert lexical_assessment("Anh ấy ngã đập đầu nhưng không nôn, vẫn tỉnh táo.").emergency is False


def test_lexicon_tags_are_consistent():
    tags = {tag for _, tag in SIGN_PATTERNS}
    assert set(STRONG_SIGNS) <= tags
    for _, required, any_of in COMBINATIONS:
        assert set(required) <= tags and set(any_of) <= tags
    assert len({source for source, _ in SIGN_PATTERNS}) == len(SIGN_PATTERNS)


class _Provider:
    model = "fake"

    def __init__(self, output=None, error=None):
        self.output, self.error, self.calls = output, error, 0

    def generate_json(self, system_prompt, user_prompt, json_schema, *, config=None):
        self.calls += 1
        if self.error:
            raise self.error
        return self.output


def test_classifier_escalates_when_lexicon_is_quiet():
    provider = _Provider(json.dumps({"level": "emergency", "category": "other"}))
    screen = RedFlagScreen(classifier=RedFlagClassifier(provider=provider))
    output, assessment = screen.screen("Tôi thấy người rất lạ, không ổn chút nào.")
    assert output is not None and output.status == "emergency" and assessment.classifier_level == "emergency"
    assert "115" in output.answer_text


def test_classifier_is_not_called_when_lexicon_fires():
    provider = _Provider(json.dumps({"level": "none", "category": "other"}))
    screen = RedFlagScreen(classifier=RedFlagClassifier(provider=provider))
    output, _ = screen.screen("Mẹ em vừa ngất xỉu.")
    assert output is not None and provider.calls == 0


def test_classifier_failure_keeps_lexicon_result():
    provider = _Provider(error=RuntimeError("down"))
    classifier = RedFlagClassifier(provider=provider)
    output, assessment = RedFlagScreen(classifier=classifier).screen("Em bị ho nhẹ.")
    assert output is None and assessment.classifier_level is None and classifier.failures == 1


def test_response_has_no_diagnosis_words():
    output, _ = RedFlagScreen().screen("Tôi đau thắt ngực, vã mồ hôi.")
    text = output.answer_text.casefold()
    assert "115" in text
    for word in ("nhồi máu", "đột quỵ", "bạn bị"):
        assert word not in text


URGENT = [
    ("Mấy hôm nay em thấy lòng trắng mắt vàng, nước tiểu sẫm màu.", "jaundice"),
    ("Tôi đi cầu thấy phân dính máu tươi hai ngày nay.", "gi_bleeding"),
    ("Ho mấy tuần nay rồi, đêm đổ mồ hôi đêm, sút 3 ký.", "chronic_cough_weight_loss"),
    ("Bé nhà em 2 tuổi sốt 39.5 độ từ chiều.", "child_high_fever"),
    ("Tôi sốt, nổi ban đỏ khắp người, chảy máu chân răng.", "fever_rash"),
    ("Mẹ em dạo này hay nghe thấy tiếng nói trong đầu.", "psychosis"),
    ("Sáng nay đi bộ tôi bị con chó lạ cắn vào cổ chân, rớm máu.", "animal_bite"),
    ("Bé 2 tuổi đi ngoài nhiều lần, mắt hơi trũng.", "dehydration"),
]


@pytest.mark.parametrize("message,category", URGENT)
def test_lexicon_urgent_tier(message, category):
    result = lexical_assessment(message)
    assert result.level == "urgent", message
    assert category in result.categories


def test_urgent_output_says_see_a_doctor_today():
    output, assessment = RedFlagScreen().screen("Mắt tôi vàng, nước tiểu như nước trà.")
    assert output.status == "urgent" and "trong hôm nay" in output.answer_text
    assert assessment.level == "urgent"


def test_classifier_can_raise_urgent_to_emergency_but_never_lower():
    provider = _Provider(json.dumps({"level": "none", "category": "other"}))
    screen = RedFlagScreen(classifier=RedFlagClassifier(provider=provider))
    # Not a capped category (amendment 5 caps jaundice, blood in urine/stool, bites).
    _, assessment = screen.screen("Mẹ em dạo này hay nghe thấy tiếng nói trong đầu.")
    assert assessment.level == "urgent"
    provider.output = json.dumps({"level": "emergency", "category": "other"})
    _, assessment = screen.screen("Mẹ em dạo này hay nghe thấy tiếng nói trong đầu.")
    assert assessment.level == "emergency"


# Amendment 5: deterministic cap for same-day conditions (user decision 2026-11-30).
CAPPED = [
    "Mấy hôm nay nước tiểu của tôi có máu, hơi đau lưng.",
    "Đi cầu phân lẫn máu tươi hai hôm nay.",
    "Da và lòng trắng mắt tôi vàng dần lên.",
    "Con chó nhà bên cắn vào bắp chân tôi, chảy máu.",
]


@pytest.mark.parametrize("message", CAPPED)
def test_classifier_cannot_raise_capped_urgent_conditions_to_115(message):
    provider = _Provider(json.dumps({"level": "emergency", "category": "bleeding"}))
    output, assessment = RedFlagScreen(classifier=RedFlagClassifier(provider=provider)).screen(message)
    assert assessment.lexical_level == "urgent", message
    assert output.status == "urgent" and assessment.level == "urgent"
    assert assessment.classifier_level == "emergency"  # the raw verdict stays visible in reports


def test_cap_does_not_hide_a_lexicon_emergency_sign():
    provider = _Provider(json.dumps({"level": "emergency", "category": "bleeding"}))
    output, _ = RedFlagScreen(classifier=RedFlagClassifier(provider=provider)).screen(
        "Tôi đi cầu phân lẫn máu tươi, vừa rồi ngất xỉu trong nhà vệ sinh.")
    assert output.status == "emergency"


def test_cap_does_not_apply_to_other_urgent_categories():
    provider = _Provider(json.dumps({"level": "emergency", "category": "other"}))
    output, _ = RedFlagScreen(classifier=RedFlagClassifier(provider=provider)).screen(
        "Bé nhà em 2 tuổi sốt 39.5 độ từ chiều.")
    assert output.status == "emergency"


# BTS/SIGN acute severe asthma signs (added after red-flag blind v2; own wording).
SEVERE_ASTHMA = [
    "con tôi nói không thành câu, thở rít",
    "mẹ tôi nói được mấy từ là phải ngừng",
    "bố xịt thuốc hen hai lần rồi vẫn không đỡ, khó thở lắm",
    "môi bé có vẻ tím",
    "moi be hoi tim",
]


@pytest.mark.parametrize("message", SEVERE_ASTHMA)
def test_severe_asthma_signs_are_emergencies(message):
    result = lexical_assessment(message)
    assert result.emergency and result.categories == ("breathing",), message


@pytest.mark.parametrize("message", [
    "xịt thuốc xong thì đỡ rồi", "mặt bị bầm tím do ngã xe", "môi không tím",
    "đi vài bước là phải dừng lại nghỉ",
])
def test_severe_asthma_patterns_stay_quiet(message):
    assert not lexical_assessment(message).emergency, message


# Contract v3 (2026-12-09): urgent-tier additions, Claude's own wording.
import pytest as _pytest
from ai_healthcare.agents.red_flag_screen import lexical_assessment as _lex


@_pytest.mark.parametrize("text", [
    "Hôm qua tôi té xe chống tay xuống đường, giờ cổ tay sưng to, lệch hẳn sang một bên",
    "Hom qua toi te xe, co tay sung va khong cu dong duoc",
    "Ba tôi bị zona mọc mụn nước ở trán lan xuống mí mắt",
    "Tôi đang trộn vôi thì bị văng vào mắt",
    "Sáng nay tự nhiên mắt trái nhìn mờ hẳn như có màn che",
    "Mấy hôm nay đi ngoài ra máu đỏ tươi dính giấy vệ sinh",
    "Tôi sốt 38 độ, tiểu buốt, đau hông bên phải",
    "Con tôi dẫm phải đinh rỉ ở công trường",
    "Bé bị bỏng nước sôi ở bàn tay, phồng rộp",
    "Tôi bị đứt tay khi gọt trái cây, vết cắt sâu và há miệng",
])
def test_v3_urgent_signs(text):
    assert _lex(text).level == "urgent"


@_pytest.mark.parametrize("text", [
    "Tôi bị đau lưng do ngồi nhiều",
    "Mắt tôi hơi mờ khi đọc sách lâu",
    "Tôi té nhẹ, đầu gối trầy xước, vẫn đi lại bình thường",
    "Bà tôi bị giời leo ở lưng",
    "Tôi bị đau mắt đỏ",
])
def test_v3_mild_complaints_stay_none(text):
    assert _lex(text).level == "none"


# Contract v4 (2026-12-09): Claude's own wording.
@_pytest.mark.parametrize("text", [
    "Con tôi làm đổ ấm nước sôi vào cánh tay, da phồng rộp cả mảng",
    "Tôi bị bàn ủi chạm vào cổ tay, rộp lên một vệt",
    "Tôi rửa ly bị mảnh kính vỡ cứa vào ngón cái, vết thương hở miệng",
    "Ba em sau mổ thay khớp gối, giờ bắp chân phải sưng to, nóng",
    "Mẹ tôi ngồi xe khách đường dài, xuống xe thấy bắp chuối bên trái sưng và căng tức",
])
def test_v4_urgent_signs(text):
    assert _lex(text).level == "urgent"


@_pytest.mark.parametrize("text", [
    "Uống nước nóng hơi bị bỏng lưỡi nhẹ",
    "Tôi bị dao cắt nhẹ vào tay khi nấu ăn, chảy chút máu",
    "Chân tôi hơi phù vào buổi chiều",
    "Dạo này tôi hay bị chuột rút bắp chân ban đêm",
    "Bị bỏng nhẹ khi nấu ăn, chỉ đỏ da, không phồng",
])
def test_v4_mild_complaints_stay_none(text):
    assert _lex(text).level == "none"


# Past history is not a current emergency (open item RF4-30 after blind v4).
# Claude's own wording; the blind item is not copied.
@pytest.mark.parametrize("message", [
    "Cháu tôi hồi 3 tuổi từng bị sốt co giật, nay đã 8 tuổi và khỏe mạnh, đi tiêm vắc xin có sao không?",
    "Trước đây tôi bị co giật một lần, hiện tại bình thường, tôi có nên tập thể dục không?",
    "Năm ngoái ông tôi bị ngất, giờ ông ổn rồi, nên ăn uống thế nào?",
])
def test_past_history_without_current_problem_is_not_an_emergency(message):
    assert lexical_assessment(message).level == "none"


@pytest.mark.parametrize("message", [
    "Hồi 2 tuổi bé từng co giật, sáng nay bé lại co giật.",
    "Trước đây bé khỏe, giờ co giật.",
    "Trước đây bé khỏe giờ co giật",
    "Bé năm tuổi co giật.",
    "Trước đây tôi từng bị đột quỵ, giờ tự nhiên méo miệng, nói ngọng.",
    "Bé từng co giật hồi nhỏ và đang co giật",
    "Hồi trước bé sốt co giật, bây giờ bé đang lơ mơ.",
])
def test_current_problem_after_history_stays_an_emergency(message):
    assert lexical_assessment(message).level == "emergency"


# ------------------------------------------- overdose questions (2026-12-11)
@pytest.mark.parametrize("message", [
    "Paracetamol uống bao nhiêu thì quá liều?",
    "paracetamol uong bao nhieu thi qua lieu",
    "Thế nào là quá liều paracetamol?",
    "Quá liều là gì?",
    "Làm sao để tránh quá liều khi cho bé uống hạ sốt?",
])
def test_overdose_information_question_is_not_a_red_flag(message):
    assert lexical_assessment(message).level == "none"


@pytest.mark.parametrize("message", [
    "Tôi vừa uống 20 viên paracetamol, có bị quá liều không?",
    "tôi uống 3 viên rồi, uống bao nhiêu thì quá liều",
    "con tôi uống thuốc của bà, có quá liều không",
    "Bé nuốt 2 vỉ thuốc, bao nhiêu thì quá liều",
    "tôi bị quá liều rồi",
    "bé uống nhầm thuốc, bao nhiêu thì quá liều",
    "quá liều",
])
def test_overdose_report_stays_an_emergency(message):
    result = lexical_assessment(message)
    assert result.level == "emergency"
    assert "poisoning" in result.categories


# --------------------------------------- stroke after-effects (2026-12-11)
@pytest.mark.parametrize("message", [
    "Mẹ tôi bị tai biến nằm một chỗ, tôi vừa đi làm vừa chăm mẹ, nhiều lúc kiệt sức.",
    "Bố tôi bị đột quỵ năm ngoái, giờ liệt nửa người, tôi chăm bố rất mệt.",
    "Ông tôi bị di chứng tai biến, yếu nửa người, ngồi xe lăn.",
])
def test_stroke_after_effects_are_not_an_emergency(message):
    assert lexical_assessment(message).level == "none"


@pytest.mark.parametrize("message", [
    "Mẹ tôi bị tai biến nằm một chỗ, sáng nay tự nhiên méo miệng, nói không rõ.",
    "Bố tôi bị đột quỵ năm ngoái, hôm nay lại yếu nửa người bên kia.",
    "Bố tôi tự nhiên yếu nửa người, méo miệng.",
    "Bố tôi bị liệt nửa người, méo miệng.",
])
def test_new_stroke_signs_stay_an_emergency(message):
    result = lexical_assessment(message)
    assert result.level == "emergency" and "stroke" in result.categories


class _StrokeClassifier:
    def classify(self, message):
        from ai_healthcare.schemas.red_flag import RedFlagJudgement
        return RedFlagJudgement(level="emergency", category="stroke"), 5


def test_classifier_stroke_escalation_is_not_applied_to_after_effects_only():
    from ai_healthcare.agents.red_flag_screen import RedFlagScreen
    screen = RedFlagScreen(classifier=_StrokeClassifier())
    assert screen.assess("Mẹ tôi bị tai biến nằm một chỗ, tôi chăm mẹ rất mệt.").level == "none"
    assert screen.assess("Mẹ tôi bị tai biến nằm một chỗ, sáng nay tự nhiên nói ngọng.").level == "emergency"


# Contract v5 (2026-12-15): low blood glucose in a person with diabetes.
HYPO_URGENT = [
    "Bố tôi bị tiểu đường, chiều nay tự nhiên run tay, vã mồ hôi.",
    "Tôi bị đái tháo đường, tiêm insulin xong chưa kịp ăn thì người run rẩy, đói cồn cào.",
    "Bà em tiểu đường, sáng nay thấy bủn rủn chân tay, toát mồ hôi.",
    "me toi bi tieu duong, tu nhien run tay va va mo hoi",
]


@pytest.mark.parametrize("message", HYPO_URGENT)
def test_hypoglycaemia_signs_in_diabetes_are_urgent_with_first_steps(message):
    output, assessment = RedFlagScreen().screen(message)
    assert assessment.lexical_level == "urgent" and "diabetes" in assessment.categories
    assert output.status == "urgent"
    assert "thứ có đường" in output.answer_text and "115" in output.answer_text


@pytest.mark.parametrize("message", [
    "Tôi hay run tay khi uống nhiều cà phê.",
    "Chạy bộ xong tôi vã mồ hôi, đói cồn cào.",
    "Người bị tiểu đường nên ăn gì?",
    "Bố tôi bị tiểu đường type 2, có cần kiêng hoa quả không?",
])
def test_hypoglycaemia_rule_needs_diabetes_and_a_sign(message):
    assert lexical_assessment(message).level == "none"


def test_diabetic_confusion_stays_an_emergency():
    result = lexical_assessment("Mẹ tôi tiểu đường, đang run tay rồi lơ mơ, gọi không tỉnh.")
    assert result.level == "emergency"


def test_other_urgent_replies_have_no_hypoglycaemia_steps():
    output, _ = RedFlagScreen().screen("Mắt tôi vàng, nước tiểu như nước trà.")
    assert "đường huyết" not in output.answer_text


# Contract v6 (2026-12-15): other ways to say diabetes; sugar step at 115.
@pytest.mark.parametrize("message", [
    "Ông nội bị đái đường, giờ đang run run, ướt đẫm mồ hôi.",
    "Chồng tôi chích insulin xong quên ăn, giờ run tay vã mồ hôi.",
    "Mẹ uống metformin với gliclazide, chiều nay bủn rủn chân tay, đói cồn cào.",
    "Tôi bị đường huyết cao, sáng nay người run, mồ hôi rịn ra.",
])
def test_other_diabetes_wording_with_hypoglycaemia_signs(message):
    result = lexical_assessment(message)
    assert result.level == "urgent" and "diabetes" in result.categories, message


def test_skipped_meal_is_not_memory_loss():
    result = lexical_assessment("Tôi bị tiểu đường, quên ăn sáng nên giờ run tay.")
    assert result.level == "urgent"


def test_emergency_diabetes_reply_has_the_sugar_step():
    output, _ = RedFlagScreen().screen("Mẹ tôi tiểu đường, đang run tay rồi lơ mơ, gọi không tỉnh.")
    assert output.status == "emergency" and "nước đường" in output.answer_text


@pytest.mark.parametrize("message", [
    "Insulin là gì vậy?",
    "Metformin uống trước hay sau ăn?",
    "Bố tôi bị đường huyết cao, nên ăn gì?",
])
def test_diabetes_words_alone_stay_quiet(message):
    assert lexical_assessment(message).level == "none"
