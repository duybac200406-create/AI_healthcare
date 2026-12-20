"""Guard against fixed texts that address the wrong patient (plan step B3).

Every fixed string in src/ai_healthcare containing the word "bạn" must be
classified here. A new one fails this test until someone decides:
  patient        speaks about the patient: orchestration/patient.py PATIENT_TEXTS
                 must turn it to a relative ("mẹ bạn");
  patient_param  speaks about the patient and takes the subject as a parameter;
  profile        built from the user's own profile: shown only when the
                 patient is the user (web/server.py, web/presenter.py);
  user           speaks to the user (greetings, "cho mình biết tên thuốc");
  pattern        a regex, lexicon entry or model instruction, never shown.
"""

from __future__ import annotations

import ast
import pathlib
import re

import pytest

from ai_healthcare.orchestration.patient import (
    PATIENT_TEXTS,
    child_medicine_note,
    for_patient,
    may_be_child,
    patient_subject,
    profile_not_applied_note,
    resolve_patient,
)

ROOT = pathlib.Path(__file__).resolve().parents[2] / "src" / "ai_healthcare"
_WORD = re.compile(r"(?<!\w)bạn(?!\w)", re.IGNORECASE)

CLASSIFIED = {
    ('web/presenter.py', 'Mình chưa rõ bạn hỏi cho bản thân hay ch'): 'user',
    ('orchestration/patient_facts.py', 'Bạn cho biết '): 'patient_param',
    ('orchestration/patient_facts.py', '. Nếu chưa đúng, bạn cứ nói lại nhé.'): 'user',
    ('orchestration/patient_facts.py', 'bạn'): 'patient_param',
    ('orchestration/translated_subject.py', '^(?:bố|ba|cha|ông|chồng|anh|em trai|con '): 'pattern',
    ('orchestration/translated_subject.py', '^(?:mẹ|má|bà|vợ|chị|em gái|con gái|bạn g'): 'pattern',
    ('orchestration/translated_subject.py', '\\b[Bb]ạn\\b(?!\\s+(?:bè|đời|tình|trai|gái|'): 'pattern',
    ('agents/card_selector.py', 'Nếu bạn muốn thử, có một cách nhỏ có thể'): 'user',
    ('agents/card_selector.py', 'Có một điều có thể hữu ích để bạn biết:\n'): 'user',
    ('agents/medical_rag.py', 'Thông tin trên là kiến thức y khoa phổ t'): 'patient',
    ('agents/medical_rag.py', '^(?:(?:con|cháu|bà|ông|mẹ|bố|chồng|vợ)(?'): 'pattern',
    ('agents/medical_rag.py', 'bạn'): 'pattern',
    ('agents/medical_rag.py', 'Bạn'): 'pattern',
    ('agents/medication.py', 'Các tên thuốc {names} rất dễ nhầm với nh'): 'user',
    ('agents/medication.py', 'Câu hỏi có nhắc đến {terms}. Dữ liệu thu'): 'user',
    ('agents/medication.py', 'Nhãn thuốc FDA của {names} mà hệ thống c'): 'user',
    ('agents/medication.py', 'Mình nhận ra hoạt chất {names}. Hoạt chấ'): 'user',
    ('agents/medication.py', 'Thông tin trên lấy từ nhãn thuốc FDA của'): 'patient',
    ('agents/medication.py', 'thuốc bạn hỏi'): 'user',
    ('agents/medication.py', ', đây là những gì nhãn thuốc ghi, phần l'): 'user',
    ('agents/medication.py', 'Bạn cho mình biết tên cả hai thuốc cần k'): 'user',
    ('agents/medication.py', 'Mình chưa nhận diện được tên thuốc trong'): 'user',
    ('agents/medication.py', '’ chưa khớp với RxNorm. Bạn có muốn nói '): 'user',
    ('agents/medication.py', '’. Có phải bạn muốn nói đến **'): 'user',
    ('agents/medication.py', '**. Bạn cho mình biết tên thuốc còn lại '): 'user',
    ('agents/playbooks.py', 'Những triệu chứng trong người như bạn kể'): 'user',
    ('agents/playbooks.py', 'qua đời|đã mất|mất rồi|vừa mất|mới mất|r'): 'pattern',
    ('agents/playbooks.py', 'cô đơn|một mình|lẻ loi|không có ai|không'): 'pattern',
    ('agents/playbooks.py', 'chia tay|người yêu cũ|\\bny\\b|bồ cũ|ly hô'): 'pattern',
    ('agents/playbooks.py', '\\bsếp\\b|đồng nghiệp|công ty|cơ quan|\\bth'): 'pattern',
    ('agents/playbooks.py', 'Do not say "bạn không đơn độc" or that s'): 'pattern',
    ('agents/playbooks.py', 'No orders or minimising ("chỉ cần", "bạn'): 'pattern',
    ('agents/playbooks.py', '"mình" means only you, the assistant; ca'): 'pattern',
    ('agents/playbooks.py', 'Nếu bạn muốn, mình có soạn sẵn vài gợi ý'): 'user',
    ('agents/playbooks.py', '». Bạn có thể mở phần gợi ý bên dưới bất'): 'user',
    ('agents/playbooks.py', 'Always call the user "bạn" (write "mẹ bạ'): 'pattern',
    ('agents/psychology_support.py', 'Mình nghe bạn đang trải qua điều rất nặn'): 'user',
    ('agents/psychology_support.py', 'Mình rất lo khi nghe bạn có thể đang ở t'): 'user',
    ('agents/psychology_support.py', 'Mình vẫn đang lo cho sự an toàn của bạn '): 'user',
    ('agents/psychology_support.py', 'Mình vẫn rất lo cho bạn. Nếu bạn đang gặ'): 'user',
    ('agents/psychology_support.py', 'Mình hiểu. Nhưng vì trước đó bạn có nhắc'): 'user',
    ('agents/psychology_support.py', 'Cảm ơn bạn đã trả lời thật lòng. Mình vẫ'): 'user',
    ('agents/psychology_support.py', 'Cảm ơn bạn đã quan tâm và tìm cách giúp '): 'user',
    ('agents/psychology_support.py', 'Nếu người ấy đã làm hại bản thân, đã dùn'): 'user',
    ('agents/psychology_support.py', 'Mình muốn hỏi nhẹ nhàng một chút, vì điề'): 'user',
    ('agents/psychology_support.py', 'Lúc này bạn có đang nghĩ đến việc tự làm'): 'user',
    ('agents/psychology_support.py', 'Bạn có thể thử'): 'user',
    ('agents/psychology_support.py', '\\b(bạn|em|anh|chị|con|cháu)\\s+(có\\s+thể\\'): 'pattern',
    ('agents/red_flag_screen.py', '⚠️ Những dấu hiệu bạn mô tả có thể là tì'): 'user',
    ('agents/red_flag_screen.py', 'Mình không thể chẩn đoán qua tin nhắn; n'): 'user',
    ('agents/red_flag_screen.py', '🩺 Những dấu hiệu bạn mô tả cần được bác '): 'patient',
    ('agents/safety_lexicon.py', 'bạn tôi'): 'pattern',
    ('agents/safety_lexicon.py', 'bạn mình'): 'pattern',
    ('agents/safety_lexicon.py', 'bạn của tôi'): 'pattern',
    ('agents/safety_lexicon.py', 'bạn của mình'): 'pattern',
    ('agents/safety_lexicon.py', 'bạn thân tôi'): 'pattern',
    ('agents/safety_lexicon.py', 'bạn thân mình'): 'pattern',
    ('agents/safety_lexicon.py', 'một người bạn'): 'pattern',
    ('agents/safety_lexicon.py', 'bạn trai tôi'): 'pattern',
    ('agents/safety_lexicon.py', 'bạn gái tôi'): 'pattern',
    ('agents/safety_lexicon.py', 'bạn ấy'): 'pattern',
    ('orchestration/sufficiency_gate.py', 'Bạn đang gặp triệu chứng cụ thể nào? Hãy'): 'patient_param',
    ('orchestration/sufficiency_gate.py', '{Name} của bạn bắt đầu từ khi nào và đã '): 'patient_param',
    ('orchestration/sufficiency_gate.py', 'Mức độ {name} của bạn như thế nào (nhẹ, '): 'patient_param',
    ('orchestration/sufficiency_gate.py', ' đang gặp triệu chứng cụ thể nào? Hãy mô'): 'pattern',
    ('schemas/medical_response.py', 'Câu hỏi của bạn đang viết không dấu, nên'): 'user',
    ('schemas/medication.py', 'Mình chưa nhận diện được tên thuốc trong'): 'user',
    ('schemas/medication.py', 'Mình chưa thể sử dụng câu trả lời vừa tạ'): 'user',
    ('schemas/medication.py', 'Bạn cho mình biết rõ tên thuốc nhé.'): 'user',
    ('services/conversation_service.py', 'Mình chưa xác định được triệu chứng cụ t'): 'user',
    ('services/conversation_service.py', 'Hệ thống không kê đơn hay chỉ định liều '): 'user',
    ('services/conversation_service.py', 'Bạn đang hỏi về thuốc hay bệnh nào? Bạn '): 'user',
    ('services/conversation_service.py', 'Tin nhắn của bạn đang viết không dấu, nê'): 'user',
    ('services/conversation_service.py', '). Đây là tóm tắt theo chủ đề, không cho'): 'patient',
    ('services/conversation_service.py', ' Thông tin về triệu chứng của bạn còn hạ'): 'patient',
    ('services/conversation_service.py', 'Bạn cho mình biết rõ tên thuốc nhé.'): 'user',
    ('services/conversation_service.py', 'có phải bạn muốn nói'): 'user',
    ('services/conversation_service.py', 'Không sao. Bạn nhập lại đúng tên thuốc n'): 'user',
    ('services/conversation_service.py', ' Bạn trả lời ‘đúng’ để xác nhận, hoặc nh'): 'user',
    ('services/input_guard.py', '^(?:(?:cho\\s+(?:em|mình|tôi|tớ|cháu|con)'): 'pattern',
    ('services/otc_suggestions.py', 'Các gợi ý dưới đây chỉ dành cho người lớ'): 'patient',
    ('services/otc_suggestions.py', 'Hồ sơ ghi bạn đang mang thai hoặc cho co'): 'profile',
    ('services/otc_suggestions.py', ': hồ sơ ghi bạn dị ứng'): 'profile',
    ('services/social.py', 'Xin chào! Bạn có thể mô tả triệu chứng đ'): 'user',
    ('services/social.py', 'Chào bạn, chúc bạn nhiều sức khỏe.'): 'user',
    ('services/social.py', 'Mình là VẠN PHÚC, trợ lý y tế AI (bản ng'): 'user',
    ('services/social.py', 'Bạn có thể mô tả triệu chứng đang gặp ho'): 'user',
    ('web/presenter.py', 'Mình không có hoạt chất không kê đơn nào'): 'patient',
    ('web/presenter.py', 'Để hiểu rõ hơn, bạn cho mình biết thêm:'): 'user',
    ('web/profile_checks.py', 'Hồ sơ ghi bạn đang mang thai: hãy liên h'): 'profile',
    ('web/profile_checks.py', 'Hồ sơ ghi bạn đang mang thai: nhãn FDA c'): 'profile',
    ('web/profile_checks.py', 'Hồ sơ ghi bạn đang cho con bú: nhãn FDA '): 'profile',
    ('web/profile_checks.py', 'Theo hồ sơ bạn dưới 12 tuổi: nhãn FDA củ'): 'profile',
    ('web/profile_checks.py', 'Theo hồ sơ bạn từ 65 tuổi trở lên: nhãn '): 'profile',
    ('web/profile_checks.py', 'Hồ sơ ghi bạn dị ứng '): 'profile',
    ('web/profile_checks.py', 'Bạn đang dùng '): 'profile',
    ('web/store.py', 'Bạn đã nhập sai nhiều lần. Vui lòng thử '): 'user',
}


def _fixed_strings():
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        if rel == "orchestration/patient.py":  # the registry itself
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docstrings = {
            id(node.body[0].value)
            for node in ast.walk(tree)
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and node.body and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
        }
        for node in ast.walk(tree):
            if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                    and id(node) not in docstrings and _WORD.search(node.value)):
                yield rel, node.value


def test_every_fixed_text_with_ban_is_classified():
    unclassified = sorted({(rel, text[:40]) for rel, text in _fixed_strings()} - set(CLASSIFIED))
    assert not unclassified, (
        "New fixed text with 'bạn': classify it in tests/unit/test_patient.py "
        f"(and add a PATIENT_TEXTS entry if it speaks about the patient): {unclassified}")


def test_every_patient_text_names_a_relative():
    patient_texts = [text for rel, text in _fixed_strings() if CLASSIFIED.get((rel, text[:40])) == "patient"]
    assert len(patient_texts) >= 6
    for text in patient_texts:
        assert for_patient(text, "mẹ bạn") != text, text[:60]
        assert "của bạn." not in for_patient(text, "mẹ bạn")


def test_patient_texts_are_still_in_the_code():
    """A registered wording that no longer occurs in the code means the code
    changed and the relative wording silently stopped applying."""
    code = "\n".join(text for _, text in _fixed_strings())
    for self_wording in PATIENT_TEXTS:
        assert self_wording in code, self_wording


@pytest.mark.parametrize("current, previous, expected", [
    ("mẹ tôi bị đau bụng", (), "mẹ bạn"),
    ("có nguy hiểm không?", ("mẹ tôi bị đau bụng",), "mẹ bạn"),  # inherited
    ("tôi bị đau đầu", ("mẹ tôi bị đau bụng",), None),           # the user speaks of themself
    ("có nguy hiểm không?", ("mẹ tôi bị ho", "tôi bị sốt"), None),  # most recent wins
    ("còn con tôi bị sốt", ("mẹ tôi bị ho",), "con bạn"),
    ("có nguy hiểm không?", (), None),
    ("con bị đau bụng", (), None),                                 # a child speaking
])
def test_resolve_patient(current, previous, expected):
    assert resolve_patient(current, previous) == expected


def test_inheritance_is_limited_to_the_window():
    # 14 previous messages + the current one = the 15-message window.
    inside = ("mẹ tôi bị ho",) + ("cảm ơn",) * 13
    outside = ("mẹ tôi bị ho",) + ("cảm ơn",) * 14
    assert resolve_patient("có sao không?", inside) == "mẹ bạn"
    assert resolve_patient("có sao không?", outside) is None


def test_child_relations_and_notes():
    assert may_be_child("con bạn") and may_be_child("bé nhà bạn")
    assert not may_be_child("mẹ bạn") and not may_be_child(None)
    assert "con bạn" in child_medicine_note("con bạn")
    assert profile_not_applied_note("mẹ bạn").startswith("Hồ sơ y tế của bạn không được dùng cho mẹ bạn")


def test_relation_needs_an_owner_word():
    assert patient_subject("mẹ tôi") == "mẹ bạn"
    assert patient_subject("mẹ ơi") is None


def test_a_follow_up_borrows_only_from_the_same_patient():
    from ai_healthcare.orchestration.patient import same_patient
    previous = ("con tôi bị sốt", "mẹ tôi bị chóng mặt")
    assert same_patient(previous, "con tôi có cần đi khám không?") == ("con tôi bị sốt",)
    # option (i): a message that states nobody borrows nothing once someone else was named
    assert same_patient(previous, "có cần đi khám không?") == ()
    assert same_patient((*previous, "bệnh gút là gì"), "bệnh đó có lây không") == ()
    assert same_patient(("bệnh gút là gì",), "bệnh đó có lây không") == ("bệnh gút là gì",)


def test_the_user_is_recognised_behind_a_particle():
    from ai_healthcare.orchestration.patient import SELF, explicit_patient
    for text in ("Còn tôi thì bị đau lưng dưới", "À còn tôi thì bị ho khan", "Tôi thì bị nhiệt miệng",
                 "Mắt tôi bị từ hôm qua", "Còn tôi thì bị đau lưng giống mẹ tôi"):
        assert explicit_patient(text) is SELF, text
    for text in ("Tôi thấy mẹ tôi hay ho", "Tôi muốn hỏi về mẹ tôi bị ho", "Mẹ tôi bị ho, tôi cũng bị"):
        assert explicit_patient(text) == "mẹ bạn", text


def test_switching_back_to_the_user_ends_the_relatives_turns():
    from ai_healthcare.orchestration.patient import resolve_patient
    previous = ("Mẹ tôi năm nay 62 tuổi, bị đau khớp gối", "Đau nhiều nhất lúc sáng")
    assert resolve_patient("Còn tôi thì bị đau lưng dưới từ tuần trước", previous) is None
    assert resolve_patient("Ngồi lâu là đau", (*previous, "Còn tôi thì bị đau lưng")) is None


def test_negated_self_clause_return_and_may_i_are_the_user():
    """Blind v2 2026-12-19 classes, fixed on dev wording (never the blind text)."""
    from ai_healthcare.orchestration.patient import SELF, explicit_patient, resolve_patient
    for text in ("Tôi không ho, nhưng bị nghẹt mũi", "Mình chưa sốt mà lại hay đau đầu",
                 "Tôi thì không đau bụng như bố tôi, nhưng bị ợ nóng",
                 "Trở lại vấn đề của tôi, có nên uống thêm nước không?", "Về phần mình thì sao"):
        assert explicit_patient(text) is SELF, text
    for text in ("Tôi hỏi thêm được không?", "có uống được không?"):
        assert explicit_patient(text) is None, text
    for text in ("Tôi không biết mẹ tôi bị gì", "Tôi không rõ, nhưng mẹ tôi bị sốt",
                 "Quay lại chuyện mẹ tôi, có cần chụp phổi không?"):
        assert explicit_patient(text) == "mẹ bạn", text
    previous = ("Bố tôi bị mất ngủ hai tuần nay", "bố 65 tuổi")
    assert resolve_patient("Tôi thì không mất ngủ, nhưng bị đau lưng", previous) is None
    assert resolve_patient("Tôi hỏi thêm được không?", previous) == "bố bạn"


def test_first_person_clauses_without_a_complaint_are_weak():
    """2026-12-20 redesign: a carer says these too; after a relative they are asked about."""
    from ai_healthcare.orchestration.patient import WEAK, classify, explicit_patient
    for text in ("Tôi có nên mua lót giày không?", "Tôi bôi kem chống nắng được không?",
                 "à tôi tập chạy bộ có được không?", "tôi nên làm gì bây giờ?"):
        assert classify(text) is WEAK, text
        assert explicit_patient(text) is None, text


def test_structural_self_em_speaker_and_bare_relations():
    from ai_healthcare.orchestration.patient import SELF, classify
    for text in ("Mình thì nứt nẻ kẽ ngón tay", "Tôi thì mỏi mắt", "Vai gáy tôi cứng đơ",
                 "Còn em dạo này hay bị chuột rút", "Mình 27 tuổi", "cho tôi", "Không, tôi hỏi cho tôi",
                 "Bố tôi thì khuyên tôi uống nhiều nước, tôi uống được không?"):
        assert classify(text) is SELF, text
    assert classify("Con trai em 7 tuổi bị sốt") == "con trai bạn"
    assert classify("Anh em bị đau dạ dày") == "anh của bạn"
    assert classify("còn em trai tôi bị ho") == "em trai bạn"
    assert classify("con bị đau bụng") is None  # a child speaking of themself
    assert classify("bà ăn xong thì đau hơn", ("ông của bạn", "bà của bạn")) == "bà của bạn"
    assert classify("ông còn hay bị táo bón", ("ông ngoại của bạn",)) == "ông ngoại của bạn"
    assert classify("chị ấy 38 tuổi", ("chị gái bạn",)) == "chị gái bạn"


def test_resolution_is_unsure_only_for_a_weak_self_after_a_relative():
    from ai_healthcare.orchestration.patient import SELF, resolve, same_patient
    previous = ("vợ tôi bị đau họng", "vợ tôi 30 tuổi")
    r = resolve("tôi nên làm gì bây giờ?", previous)
    assert (r.patient, r.sure, r.ask_about) == ("vợ bạn", False, "vợ bạn")
    # option (i): named for the answer, not stated in the message itself
    assert not resolve("tôi nên cho vợ uống gì?", previous).sure        # two people in one message
    assert resolve("tôi nên cho vợ uống gì?", previous).patient == "vợ bạn"
    assert not resolve("đau nhiều về đêm", previous).sure                # a follow-up
    assert resolve("vợ tôi đau nhiều về đêm", previous).sure
    assert resolve("tôi có nên súc miệng không?", ("tôi bị đau họng",)).sure  # nobody else named
    assert resolve("tôi nên làm gì?", previous, forced=SELF).patient is None
    # a follow-up lends from the messages stating the same patient only
    assert same_patient((*previous, "tôi nên làm gì bây giờ?"), "vợ tôi có sao không?") == previous
