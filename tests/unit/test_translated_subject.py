from ai_healthcare.orchestration.translated_subject import address_patient, apply_glossary


def test_glossary_names_the_doctor_for_everyone():
    vi = "Hãy liên hệ với nhà cung cấp dịch vụ chăm sóc sức khỏe của bạn nếu ngứa nặng."
    assert address_patient(vi, None) == "Hãy liên hệ với bác sĩ của bạn nếu ngứa nặng."
    assert apply_glossary("Nhà cung cấp dịch vụ y tế có thể hỏi.") == "Bác sĩ có thể hỏi."


def test_a_relative_replaces_the_reader():
    vi = "Bạn có thể cảm thấy lo lắng, và bác sĩ của bạn có thể hỏi bạn."
    assert address_patient(vi, "mẹ bạn") == "Mẹ bạn có thể cảm thấy lo lắng, và bác sĩ của mẹ bạn có thể hỏi mẹ bạn."
    assert address_patient(vi, None) == vi


def test_friends_are_not_the_reader():
    assert address_patient("rắc rối với gia đình hoặc bạn bè của mình", "bố bạn") == \
        "rắc rối với gia đình hoặc bạn bè của mình"


def test_a_claim_about_a_third_person_is_left_alone():
    vi = "Nếu con bạn bị sốt, bạn nên cho bé uống nhiều nước."
    assert address_patient(vi, "con bạn") == vi
