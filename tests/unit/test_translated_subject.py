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


def test_a_claim_for_one_sex_names_only_a_relative_of_that_sex():
    vi = "Nếu bạn đang mang thai, bác sĩ sẽ chọn thuốc phù hợp."
    assert address_patient(vi, "ông của bạn") == vi
    assert address_patient(vi, "bố mẹ bạn") == vi
    assert address_patient(vi, "con bạn") == vi
    assert address_patient(vi, "vợ bạn") == "Nếu vợ bạn đang mang thai, bác sĩ sẽ chọn thuốc phù hợp."
    prostate = "Bạn nên khám tuyến tiền liệt định kỳ."
    assert address_patient(prostate, "mẹ bạn") == prostate
    assert address_patient(prostate, "bố bạn") == "Bố bạn nên khám tuyến tiền liệt định kỳ."


def test_family_history_names_the_relative():
    vi = "Nếu có cha mẹ hoặc anh chị em mắc bệnh tiểu đường, nguy cơ bạn mắc bệnh này cũng tăng."
    assert address_patient(vi, "bà nội của bạn").endswith("nguy cơ bà nội của bạn mắc bệnh này cũng tăng.")
    assert address_patient("Cha mẹ nên cho con uống đủ nước, bạn nhé.", "con bạn") == \
        "Cha mẹ nên cho con uống đủ nước, bạn nhé."


def test_a_model_question_about_a_relative_names_them():
    from ai_healthcare.orchestration.translated_subject import address_question
    assert address_question("Bạn có bị nổi mề đay hoặc ngứa dữ dội không?", "con bạn") == \
        "Con bạn có bị nổi mề đay hoặc ngứa dữ dội không?"
    assert address_question("Bạn có thể mô tả vết ban không?", "con bạn") == "Bạn có thể mô tả vết ban không?"
    assert address_question("Bạn có bị sốt không?", None) == "Bạn có bị sốt không?"


def test_they_the_doctors_do_not_block_the_rewrite():
    vi = "Họ sẽ hỏi về triệu chứng để xác định bạn mắc bệnh loại nào."
    assert address_patient(vi, "má bạn") == "Họ sẽ hỏi về triệu chứng để xác định má bạn mắc bệnh loại nào."
    assert apply_glossary("Cơ sở y tế chăm sóc sức khỏe của bạn sẽ hỏi.") == "Bác sĩ của bạn sẽ hỏi."
