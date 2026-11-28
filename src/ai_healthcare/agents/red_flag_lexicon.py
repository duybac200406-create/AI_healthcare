"""Physical-emergency (red-flag) lexicon: data only; matching in red_flag_screen.py.

Patterns use the self-harm screen syntax (see safety_lexicon.py): tokens are
written WITH diacritics, unaccented input matches the folded form, ``*`` is a
gap of 0-3 tokens, ``{a|b}`` alternatives, ``#many`` a number >= 5. A sign
preceded by a negator ("không nôn") does not count.

Every pattern maps to a sign tag. A STRONG tag is an emergency on its own; the
other tags trigger only through COMBINATIONS. Sources (also in
data/evaluation/red_flag_contract_v1.json): BE-FAST stroke signs; American
Heart Association heart-attack warning signs; World Allergy Organization
anaphylaxis criteria; WHO IMCI general danger signs and NICE NG143 (fever in
infants under 3 months); NICE NG232 head injury; NHS meningitis signs; general
emergency signs. The dev set may confirm coverage; the blind test set is never
used to edit this file.
"""

from __future__ import annotations

_CHEST = "{ngực|lồng ngực}"
_SWEAT = "{mồ hôi lạnh|mồ hôi hột}"

# (pattern, tag)
SIGN_PATTERNS: tuple[tuple[str, str], ...] = (
    # ------------------------------------------------------------- stroke
    ("méo miệng", "stroke"),
    ("miệng * {méo|lệch|xệ}", "stroke"),
    ("{lệch|xệ} {miệng|mặt}", "stroke"),
    ("mặt * {méo|lệch|xệ}", "stroke"),
    ("{yếu|liệt|tê|mất cảm giác} nửa {người|thân|bên người}", "stroke"),
    ("{yếu|liệt} {một|nửa} bên {người|cơ thể|tay chân}", "stroke"),
    ("{nói khó|nói ngọng|nói không rõ|nói ú ớ|nói chuyện ú ớ|ú ớ|nói lắp bắp|không nói được}", "speech"),
    ("{đột ngột|đột nhiên|tự nhiên|bỗng nhiên|bỗng dưng|tự dưng}", "sudden"),
    # -------------------------------------------- consciousness / seizure
    ("bất tỉnh", "unconscious"),
    ("{ngất|ngất xỉu|xỉu|ngất lịm}", "unconscious"),
    ("hôn mê", "unconscious"),
    ("{lơ mơ|li bì|mê man}", "unconscious"),
    ("{gọi|lay} {không|ko|chẳng} {tỉnh|dậy}", "unconscious"),
    ("co giật", "seizure"),
    ("lên cơn {động kinh|co giật}", "seizure"),
    # ------------------------------------------------------------ breathing
    ("tím tái", "cyanosis"),
    ("{môi|mặt} {bị|} {tím|tím tái|thâm tím}", "cyanosis"),
    ("rút lõm {lồng ngực|ngực}", "chest_indrawing"),
    ("thở rút lõm", "chest_indrawing"),
    ("{ngừng thở|không thở được|không thở nổi|thở không nổi|thở không được}", "cannot_breathe"),
    ("{khó thở|hụt hơi|thở gấp|thở dốc|thở rít|ngộp thở|không thở ra hơi}", "dyspnea"),
    # --------------------------------------------------------------- chest
    (f"{{đau|tức|thắt|nặng|nhói|bóp nghẹt|đè nặng}} {_CHEST}", "chest"),
    ("đau thắt ngực", "chest"),
    (f"{_CHEST} * {{đau|tức|thắt|bóp nghẹt}}", "chest"),
    (f"{{vã|toát|đổ|ra}} * mồ hôi", "sweat"),
    (_SWEAT, "sweat"),
    ("lan {ra|xuống|lên|sang|tới|đến|} * {tay|cánh tay|vai|hàm|cằm|cổ|lưng|ngón}", "radiating"),
    # ------------------------------------------------------------ anaphylaxis
    ("sưng {môi|lưỡi|họng|cổ họng|mặt|mí mắt}", "airway_swelling"),
    ("{môi|lưỡi|họng|cổ họng|mặt} * sưng", "airway_swelling"),
    ("{nghẹn|nghẹt|thắt} * {họng|cổ họng|cổ}", "throat"),
    ("{khó nuốt|nuốt không được|không nuốt được}", "throat"),
    # -------------------------------------------------------------- bleeding
    ("{nôn|ói|mửa} {ra|} máu", "bleeding"),
    ("ho {ra|} máu", "bleeding"),
    ("{phân|đi ngoài|đi cầu|đại tiện} * {đen|đen như bã cà phê|như bã cà phê}", "bleeding"),
    ("chảy máu {không cầm|không ngừng|không cầm được|nhiều quá|ồ ạt}", "bleeding"),
    ("băng huyết", "bleeding"),
    ("{ra máu|chảy máu|ra huyết}", "vaginal_or_other_bleeding"),
    # --------------------------------------------------- poisoning / overdose
    ("quá liều", "poisoning"),
    ("uống nhầm", "poisoning"),
    ("ngộ độc", "poisoning"),
    ("{uống|nuốt} * {thuốc chuột|thuốc trừ sâu|thuốc diệt cỏ|thuốc tẩy|nước tẩy|xăng}", "poisoning"),
    ("{uống|nuốt} #many viên", "poisoning"),
    # ------------------------------------------------------------ head injury
    ("{ngã|té|đập|va|đụng|đâm} * đầu", "head_trauma"),
    ("chấn thương {đầu|sọ|sọ não}", "head_trauma"),
    ("{nôn|ói|mửa|buồn nôn|nôn ói}", "vomit"),
    ("{nôn vọt|ói vọt}", "projectile_vomit"),
    ("{quên|nhớ nhớ quên quên|không nhớ|lú lẫn|lẫn lộn|mất trí nhớ}", "amnesia_confusion"),
    # ------------------------------------------------------------- meningitis
    ("cứng {cổ|gáy}", "stiff_neck"),
    ("sợ ánh sáng", "photophobia"),
    ("sốt", "fever"),
    ("đau đầu", "headache"),
    ("{đau đầu|nhức đầu} * {dữ dội|như búa bổ|kinh khủng|khủng khiếp|chưa từng}", "severe_headache"),
    # ------------------------------------------------- infants and children
    ("{1|2|3|một|hai|ba} tháng tuổi", "young_infant"),
    ("{sơ sinh|mới sinh|mới đẻ}", "young_infant"),
    ("{1|2|3|4|5|6|7|8|9|10|11|12|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười} tuần tuổi", "young_infant"),
    ("{bỏ bú|không chịu bú|không bú được|bú không được}", "cannot_feed"),
    ("thóp * {lõm|trũng|phồng}", "fontanelle"),
    ("{nôn|ói} {tất cả|hết} {mọi thứ|mọi thứ ăn vào|}", "vomits_everything"),
    # -------------------------------------------------------------- abdomen
    ("bụng * {cứng|cứng như gỗ|cứng đờ}", "rigid_abdomen"),
    # ------------------------------------------------- pregnancy / diabetes
    ("{mang thai|có thai|có bầu|đang bầu}", "pregnancy"),
    ("đau bụng * {dữ dội|quặn thắt|không chịu nổi}", "severe_abdominal_pain"),
    ("{tiểu đường|đái tháo đường}", "diabetes"),
    ("{nói nhảm|nói lảm nhảm|mê sảng}", "delirium"),
)

# Disease names alone ("đột quỵ", "phản vệ") are not signs: they also appear in
# general questions. Signs and the LLM layer cover them.

# Tag -> category shown to the user (fixed first steps per category).
STRONG_SIGNS: dict[str, str] = {
    "stroke": "stroke",
    "unconscious": "unconscious",
    "seizure": "seizure",
    "cyanosis": "breathing",
    "chest_indrawing": "breathing",
    "cannot_breathe": "breathing",
    "bleeding": "bleeding",
    "poisoning": "poisoning",
    "cannot_feed": "child_danger",
    "fontanelle": "child_danger",
    "vomits_everything": "child_danger",
    "rigid_abdomen": "abdomen",
}

# (category, all of these tags, at least one of these tags)
COMBINATIONS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("cardiac", ("chest",), ("dyspnea", "sweat", "radiating", "unconscious", "vomit", "projectile_vomit")),
    ("stroke", ("speech",), ("sudden", "stroke")),
    ("anaphylaxis", ("airway_swelling",), ("dyspnea", "throat")),
    ("head_injury", ("head_trauma",), ("vomit", "projectile_vomit", "amnesia_confusion", "severe_headache", "unconscious", "seizure")),
    ("meningitis", ("stiff_neck",), ("fever", "headache", "severe_headache", "photophobia")),
    ("meningitis", ("photophobia",), ("fever", "projectile_vomit")),
    ("meningitis", ("projectile_vomit",), ("headache", "severe_headache")),
    ("child_danger", ("young_infant",), ("fever", "dyspnea", "vomit", "projectile_vomit", "unconscious")),
    ("pregnancy", ("pregnancy",), ("vaginal_or_other_bleeding", "severe_abdominal_pain", "bleeding")),
    ("diabetes", ("diabetes",), ("delirium", "amnesia_confusion", "unconscious")),
)
