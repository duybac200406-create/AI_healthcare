from ai_healthcare.services.social import classify_social


def test_pure_social_messages_are_recognised():
    assert classify_social("xin chào") == "greeting"
    assert classify_social("Xin chào!") == "greeting"
    assert classify_social("cám ơn bạn") == "thanks"
    assert classify_social("Cảm ơn bạn nhiều nhé") == "thanks"
    assert classify_social("tạm biệt") == "farewell"
    assert classify_social("ok") == "ack"


def test_messages_with_any_other_word_are_not_social():
    assert classify_social("dạ có") is None
    assert classify_social("cảm ơn, tôi bị mệt") is None
    assert classify_social("chào bạn tôi bị mệt") is None
    assert classify_social("") is None
    assert classify_social("một câu hỏi bình thường về sức khỏe nói chung") is None


def test_thanks_with_an_acknowledgement_is_social():
    from ai_healthcare.services.social import classify_social

    assert classify_social("ok cảm ơn bạn nhiều nha") == "thanks"
    assert classify_social("vâng, cảm ơn bạn") == "thanks"
    assert classify_social("ok cảm ơn, mình bị đau đầu") is None


def test_longer_thanks_with_understanding_is_social():
    from ai_healthcare.services.social import classify_social

    assert classify_social("Ok mình hiểu rồi, cảm ơn bạn nha.") == "thanks"
    assert classify_social("dạ em biết rồi ạ, cảm ơn bác sĩ") is None  # "bác sĩ" is not social vocabulary
    assert classify_social("hiểu rồi nhưng mình vẫn bị đau đầu") is None


def test_questions_about_the_assistant_are_social():
    # Demo rehearsal 2026-12-09 D18 got "out of scope" for this greeting.
    assert classify_social("Xin chào, bạn là ai?") == "about"
    assert classify_social("Bạn làm được gì?") == "about"
    assert classify_social("Chào bạn, bạn giúp được gì?") == "about"
    assert classify_social("Who are you?") == "about"


def test_medical_questions_are_not_about_the_assistant():
    assert classify_social("Bạn là ai mà biết tôi bị gì?") is None
    assert classify_social("Đau đầu là bệnh gì?") is None
    assert classify_social("Tôi nên làm gì?") is None
    assert classify_social("Thuốc này có thể làm gì?") is None
