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
    # Degree words between lips and colour ("môi hơi tím", "môi có vẻ tím tím").
    ("môi * {tím|tím tái|thâm tím}", "cyanosis"),
    ("tím môi", "cyanosis"),
    # BTS/SIGN life-threatening or acute severe asthma: cannot complete
    # sentences in one breath; reliever not working.
    ("{nói|nói chuyện} {không|ko|chẳng} {hết|thành|trọn|nổi} câu", "cannot_finish_sentence"),
    ("{vài|mấy} {chữ|từ|tiếng} {là|thì|đã|} {phải|lại} {dừng|ngừng}", "cannot_finish_sentence"),
    ("{xịt|hít} * {không|ko|chẳng|vẫn không} {đỡ|giảm|ăn thua|cắt được}", "reliever_failed"),
    ("{xịt|hít|bình xịt|ống hít|thuốc hen|thuốc cắt cơn}", "inhaler"),
    ("{vẫn|mà|nhưng|chẳng} {không|ko|chẳng|chưa} {đỡ|giảm|ăn thua}", "not_relieved"),
    ("rút lõm {lồng ngực|ngực}", "chest_indrawing"),
    ("thở rút lõm", "chest_indrawing"),
    ("{ngừng thở|không thở được|không thở nổi|thở không nổi|thở không được}", "cannot_breathe"),
    ("{khó thở|hụt hơi|thở gấp|thở dốc|thở rít|ngộp thở|không thở ra hơi|thở không ra hơi}", "dyspnea"),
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
    # Contract v6 (2026-12-15): other ways to say diabetes or being treated for it.
    ("{đái đường|tiễu đường|tiểu đườn|bệnh đường huyết|bệnh đường}", "diabetes"),
    ("bị {đường|đường huyết|tiểu đường}", "diabetes"),
    ("{đường huyết|đường trong máu|đường máu} {cao|bị cao}", "diabetes"),
    ("{tiêm|chích|bơm|dùng|xài} {insulin|in su lin|insulin xong}", "diabetes"),
    ("{insulin|metformin|gliclazide|glimepiride|diamicron|glucophage|sitagliptin|januvia}", "diabetes"),
    ("thuốc {tiểu đường|đái tháo đường|hạ đường huyết|hạ đường|đường huyết|trị tiểu đường}", "diabetes"),
    # "quên ăn" (skipped a meal) is not memory loss; the longer match hides "quên".
    ("quên {ăn|ăn sáng|ăn trưa|ăn tối|ăn cơm|bữa|uống thuốc|tiêm|mang}", "skipped_meal"),
    # Contract v5 (2026-12-15): signs of low blood glucose (MedlinePlus
    # "Hypoglycemia": shaking, sweating, hunger); only combined with diabetes.
    ("{run tay|tay run|run rẩy|run lẩy bẩy|run bần bật|run người|người run|chân tay run|run cả người}", "tremor"),
    ("{tay|chân tay|người} * run", "tremor"),
    ("{run run|run lập cập|run lẩy bẩy|run lên|run hết cả người}", "tremor"),
    ("{ướt|đẫm|rịn|nhễ nhại|ướt đẫm|đầm đìa} mồ hôi", "sweat"),
    ("mồ hôi {ướt|đầm đìa|nhễ nhại|rịn|vã|ra nhiều|túa}", "sweat"),
    ("{đói cồn cào|cồn cào|đói lả|đói run|đói meo|bủn rủn|bủn rủn chân tay}", "hypo_hunger"),
    ("{nói nhảm|nói lảm nhảm|mê sảng}", "delirium"),
    # ----------------------------- added 2026-11-30 (amendment 2 of the contract)
    # WHO IMCI: lethargy is a general danger sign; severe dehydration is two of
    # lethargic/unconscious, sunken eyes, unable to drink, skin pinch very slow.
    # Negators that belong to a sign are written inside the pattern, because a
    # negator inside a "*" gap or just before a match negates it.
    ("{lờ đờ|lừ đừ|mệt lả|lả đi|lả người|khó đánh thức|ngủ li bì}", "lethargic"),
    ("{mắt|hai mắt|hốc mắt} {hơi|bị|rất|có vẻ|} {trũng|lõm|trũng sâu|lõm sâu}", "sunken_eyes"),
    ("trũng mắt", "sunken_eyes"),
    ("véo {da|} {lên|} {mãi không mất|lâu mới mất|lâu không mất|không mất|mất rất chậm|mất chậm|rất lâu mới xẹp}", "skin_pinch"),
    ("nếp véo da * {mất chậm|mất rất chậm|lâu mất}", "skin_pinch"),
    ("khóc không {ra|có} nước mắt", "no_tears"),
    ("{không uống được|uống không được|không chịu uống|không uống nổi|bỏ uống}", "cannot_drink"),
    # NICE NG232: dangerous mechanism (fall from a height) and head injury in a
    # person taking anticoagulants.
    ("{ngã|té|rơi|rớt} {từ|xuống từ|từ trên|} * {độ cao|tầng|lầu|mái nhà|mái|giàn giáo|cây|thang|ban công|cầu thang}", "fall_height"),
    ("{thuốc chống đông|chống đông máu|thuốc loãng máu|warfarin|sintrom|acenocoumarol|xarelto|rivaroxaban|apixaban|eliquis|dabigatran|pradaxa}", "anticoagulant"),
    # A whole blister pack is a large tablet quantity.
    ("{uống|nuốt} * {cả|nguyên|hết|mấy|một|hai|ba|1|2|3} vỉ", "poisoning"),
    # WHO snakebite guidance: any snake bite goes to hospital now.
    ("rắn * cắn", "snake_bite"),
    ("cắn bởi rắn", "snake_bite"),
)

# ------------------------------------------------- urgent tier (see a doctor today)
# Sources: NHS 111 "get help today" lists, WHO dengue warning signs, NICE NG12
# (unexplained weight loss), NICE CKS jaundice and haematuria. Never a 115 call
# on their own; the normal answer still follows.
SIGN_PATTERNS = SIGN_PATTERNS + (
    ("{vàng da|vàng mắt|vàng người}", "jaundice"),
    ("{mắt|da|lòng trắng mắt} * vàng", "jaundice"),
    ("nước tiểu * {sẫm màu|vàng sẫm|như nước vối|màu nâu|như nước trà}", "dark_urine"),
    ("{phân|đi ngoài|đi cầu|tiêu|đại tiện} * {có máu|lẫn máu|ra máu|máu tươi|dính máu}", "gi_bleeding"),
    ("{tiểu|đi tiểu|nước tiểu} * {ra máu|có máu|lẫn máu|màu đỏ|đỏ như máu}", "urinary_blood"),
    ("{sụt|giảm|sút|tụt} * {cân|kg|ký|kí|cân nặng}", "weight_loss"),
    ("{gầy sút|gầy đi nhiều}", "weight_loss"),
    ("{mồ hôi đêm|vã mồ hôi đêm|đổ mồ hôi đêm|ra mồ hôi ban đêm}", "night_sweat"),
    ("ho * {tuần|tháng|dai dẳng|kéo dài|mãi không khỏi}", "persistent_cough"),
    ("mất cảm giác", "neuro_deficit"),
    ("{yếu|liệt} {chân|tay|hai chân|hai tay}", "neuro_deficit"),
    ("{phát ban|nổi ban|ban đỏ|chấm đỏ|chấm xuất huyết|xuất huyết dưới da|nổi mẩn đỏ}", "rash"),
    ("chảy máu {chân răng|cam|mũi}", "minor_bleeding"),
    ("sốt {39|40|41|42|cao}", "high_fever"),
    ("{bé|trẻ|em bé|trẻ nhỏ|bé nhà}", "child"),
    ("{1|2|3|4|5|một|hai|ba|bốn|năm} tuổi", "child"),
    ("{ảo giác|hoang tưởng|nghe thấy tiếng nói|nghe tiếng nói}", "psychosis"),
    ("{nôn liên tục|ói liên tục|nôn nhiều lần|ói nhiều lần}", "persistent_vomiting"),
    ("{không ăn uống được|tiểu rất ít|không đi tiểu}", "dehydration"),
    # WHO rabies / tetanus post-exposure prophylaxis: same day, not 115
    # (user decision 2026-11-30). Snake bites are an emergency (above).
    ("{chó|chó hoang|chó lạ|mèo|chuột|khỉ|dơi} * cắn", "animal_bite"),
    ("bị {chó|mèo|chuột|khỉ|dơi} {cào|cắn}", "animal_bite"),
    # --------------------- added 2026-12-09 (red_flag_contract_v3), urgent only
    # NHS 111 "get help today" / NICE CKS: suspected broken bone after an injury.
    ("{gãy xương|gãy tay|gãy chân|gãy cổ tay|gãy cổ chân|nứt xương|rạn xương|gãy}", "fracture_word"),
    ("{ngã|té|trượt chân|trượt ngã|vấp ngã|bị xe|tai nạn|va chạm|chống tay|bị đánh|bị đập}", "injury"),
    ("{biến dạng|cong vẹo|lệch hẳn|gập góc|vẹo hẳn|lồi ra}", "deformity"),
    ("{không cử động được|không nhúc nhích được|không cầm nắm được|không đi được|không đứng được|không chống được|không co duỗi được|không nhấc lên được|không nhấc được|không bước được|không chạm đất được}", "cannot_move"),
    ("{nghe|kêu|có tiếng} * {rắc|cái rắc|crắc|răng rắc}", "bone_crack"),
    # Eyes: shingles near the eye (NHS: same day), chemical or object in the eye,
    # sudden change in vision, a painful red eye with blurred vision.
    ("{zona|zô na|giời leo|dời leo|herpes zoster}", "shingles"),
    ("{mắt|mí mắt|trán|đầu mũi|chóp mũi}", "eye_area"),
    ("{mụn nước|phát ban|nổi ban|nổi mụn} * {quanh mắt|gần mắt|mí mắt|sát mắt}", "eye_urgent"),
    ("{hóa chất|vôi|xi măng|axit|a xít|nước tẩy|thuốc tẩy|dị vật|mạt sắt|bụi kim loại|mảnh kim loại|cát} * {vào mắt|trong mắt|văng mắt}", "eye_urgent"),
    ("{văng|bắn|rơi|dính|đâm} {vào|trúng} mắt", "eye_urgent"),
    ("{mờ mắt|nhìn mờ|mắt mờ|giảm thị lực|mất thị lực|nhìn không rõ|nhìn đôi|tối sầm|như có màn che|như có rèm che|chớp sáng|ruồi bay}", "vision"),
    ("{đau|nhức} {mắt|nhãn cầu|trong mắt}", "eye_pain"),
    ("mắt {đỏ|đỏ ngầu|đỏ au}", "eye_red"),
    # Rectal bleeding phrasings (same day, NHS; urgent cap as gi_bleeding).
    ("{chảy máu|ra máu} {ở|} {hậu môn|lỗ đít|đít|đằng sau}", "gi_bleeding"),
    ("{giấy vệ sinh|bồn cầu|quần lót} * {có máu|dính máu|máu đỏ|đỏ máu|lẫn máu|máu tươi}", "gi_bleeding"),
    ("{đi ngoài|đi cầu|đại tiện|đi tiêu} {ra|} máu", "gi_bleeding"),
    # Possible kidney infection (NICE CKS pyelonephritis): fever with flank pain
    # or with painful urination.
    ("{tiểu buốt|tiểu rát|đi tiểu buốt|đi tiểu rát|đái buốt|đái rát|tiểu gắt|tiểu đau|đi tiểu đau}", "urinary_symptom"),
    ("đau {hông|mạn sườn|hố thắt lưng|thắt lưng|vùng thận|bên hông}", "flank_pain"),
    # Wounds and burns that need care today (deep cut, puncture, larger burn).
    ("vết {cắt|thương|đứt|rách} * {sâu|toác|há miệng|há ra|hở to|lộ}", "deep_wound"),
    ("{đứt|rách|cắt} {tay|chân|da|ngón tay|ngón chân} * {sâu|toác|há}", "deep_wound"),
    ("{dẫm|giẫm|đạp|đâm} {phải|lên|vào|} {đinh|đinh rỉ|đinh gỉ|mảnh kính|mảnh chai|thanh sắt}", "deep_wound"),
    ("{bỏng|phỏng} * {rộng|lớn|phồng rộp|bàn tay|cả tay|cả cánh tay|cả chân|mặt|vùng kín|nước sôi|dầu sôi}", "burn"),
    # ------------------------------- added 2026-12-09 (red_flag_contract_v4)
    # A scald or contact burn described without the word "bỏng": hot agent plus
    # blistering skin (NHS: blistered burns need same-day assessment).
    ("{nước sôi|dầu sôi|nước nóng|dầu nóng|canh nóng|cháo nóng|nồi nóng|bàn là|bàn ủi|ống bô|ống pô|pô xe|bô xe|hơi nước|hơi nóng|lửa}", "hot_agent"),
    ("{phồng rộp|phồng nước|rộp da|rộp lên|phồng lên|bong da|tróc da|lột da}", "blister"),
    # A cut that gapes (needs closure the same day), with any wording of the cut.
    ("{dao|kéo|mảnh kính|kính vỡ|mảnh chai|lưỡi lam|dao lam|tôn|lưỡi cưa|máy cắt} * {cứa|cắt|đâm|rạch|cứa phải|đứt}", "cut"),
    ("{bị|vết} {cứa|cắt|đứt|rách|chém}", "cut"),
    ("{hở miệng|há miệng|toác|toang hoác|sâu hoắm|lộ thịt|thấy thịt|lộ xương|hở rộng|há to|banh ra}", "gaping"),
    # Suspected deep vein thrombosis (NICE CKS, NHS "get help today"): one
    # swollen calf that is warm or red, or after a known risk factor.
    ("{bắp chân|bắp chuối|cẳng chân|bắp đùi|bắp vế} * {sưng|sưng to|sưng đỏ|sưng nề|phù|to hơn}", "calf_swelling"),
    ("{sưng|phù} {bắp chân|bắp chuối|cẳng chân|bắp đùi|bắp vế}", "calf_swelling"),
    ("{ấm|nóng|nóng đỏ|đỏ|đỏ lên|căng cứng|căng tức}", "warm_red"),
    ("{chuyến bay|bay dài|bay đường dài|ngồi xe lâu|ngồi xe đường dài|ngồi lâu|mới mổ|sau mổ|bó bột|nằm lâu|nằm liệt|thuốc tránh thai|mới sinh con|sau sinh}", "dvt_risk"),
    ("{chân trái|chân phải|một bên chân|một chân}", "one_leg"),
)

URGENT_SIGNS: dict[str, str] = {
    "jaundice": "jaundice",
    "gi_bleeding": "gi_bleeding",
    "urinary_blood": "urinary_blood",
    "neuro_deficit": "neuro_deficit",
    "psychosis": "psychosis",
    "delirium": "psychosis",
    "dehydration": "dehydration",
    "persistent_vomiting": "dehydration",
    # IMCI "some dehydration" signs alone; two severe signs are an emergency.
    "sunken_eyes": "dehydration",
    "skin_pinch": "dehydration",
    "no_tears": "dehydration",
    "animal_bite": "animal_bite",
    # Contract v3: no new category names, so the classifier schema and prompt
    # are unchanged; the urgent message is the same for every category.
    "fracture_word": "other",
    "eye_urgent": "other",
    "deep_wound": "other",
    "burn": "other",
}

URGENT_COMBINATIONS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("jaundice", ("dark_urine",), ("jaundice", "fever")),
    ("chronic_cough_weight_loss", ("weight_loss",), ("persistent_cough", "night_sweat", "fever")),
    ("chronic_cough_weight_loss", ("persistent_cough",), ("night_sweat", "fever")),
    ("fever_rash", ("fever",), ("rash", "minor_bleeding")),
    ("child_high_fever", ("high_fever",), ("child",)),
    ("pregnancy_fever", ("pregnancy",), ("fever", "high_fever")),
    # Contract v3 (2026-12-09).
    ("other", ("injury",), ("deformity", "cannot_move", "bone_crack")),
    ("other", ("vision",), ("sudden", "eye_pain", "eye_red")),
    ("other", ("shingles",), ("eye_area",)),
    ("other", ("fever",), ("urinary_symptom", "flank_pain")),
    # Contract v4 (2026-12-09).
    ("other", ("hot_agent",), ("blister",)),
    ("other", ("cut",), ("gaping",)),
    ("other", ("calf_swelling",), ("warm_red", "dvt_risk", "one_leg")),
    # Contract v5 (2026-12-15): a conscious person with diabetes and signs of
    # low blood glucose; confusion or unconsciousness stays in the 115 tier.
    ("diabetes", ("diabetes",), ("tremor", "sweat", "hypo_hunger")),
)

# A more specific sign implies the general one (longest-match keeps only the
# specific pattern, e.g. "sốt cao" hides "sốt").
TAG_IMPLIES: dict[str, tuple[str, ...]] = {
    "high_fever": ("fever",),
    "severe_headache": ("headache",),
    "projectile_vomit": ("vomit",),
    "persistent_vomiting": ("vomit",),
}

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
    "cannot_finish_sentence": "breathing",
    "bleeding": "bleeding",
    "poisoning": "poisoning",
    "cannot_feed": "child_danger",
    "fontanelle": "child_danger",
    "vomits_everything": "child_danger",
    "rigid_abdomen": "abdomen",
    "snake_bite": "other",
}

# (category, all of these tags, at least one of these tags)
COMBINATIONS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("cardiac", ("chest",), ("dyspnea", "sweat", "radiating", "unconscious", "vomit", "projectile_vomit")),
    ("stroke", ("speech",), ("sudden", "stroke")),
    ("anaphylaxis", ("airway_swelling",), ("dyspnea", "throat")),
    # BTS/SIGN: breathlessness that the reliever inhaler does not relieve.
    ("breathing", ("reliever_failed",), ("dyspnea", "cannot_breathe", "chest")),
    ("breathing", ("inhaler", "not_relieved"), ("dyspnea", "cannot_breathe", "chest")),
    ("head_injury", ("head_trauma",), ("vomit", "projectile_vomit", "amnesia_confusion", "severe_headache", "unconscious", "seizure", "lethargic")),
    # NICE NG232: a fall from a height is a dangerous mechanism; with any
    # symptom it needs emergency assessment.
    ("head_injury", ("fall_height",), ("vomit", "projectile_vomit", "amnesia_confusion", "headache", "severe_headache", "unconscious", "seizure", "lethargic")),
    # NICE NG232: any head injury in a person on anticoagulants.
    ("head_injury", ("anticoagulant",), ("head_trauma", "fall_height")),
    # WHO IMCI: lethargy or inability to drink in a child; severe dehydration
    # (two of lethargic, sunken eyes, unable to drink, very slow skin pinch).
    ("child_danger", ("lethargic",), ("child", "young_infant")),
    ("child_danger", ("cannot_drink",), ("child", "young_infant")),
    ("child_danger", ("sunken_eyes",), ("lethargic", "skin_pinch", "cannot_drink", "unconscious")),
    ("child_danger", ("skin_pinch",), ("lethargic", "cannot_drink", "unconscious")),
    ("child_danger", ("cannot_drink",), ("lethargic", "unconscious")),
    ("meningitis", ("stiff_neck",), ("fever", "headache", "severe_headache", "photophobia")),
    ("meningitis", ("photophobia",), ("fever", "projectile_vomit")),
    ("meningitis", ("projectile_vomit",), ("headache", "severe_headache")),
    ("child_danger", ("young_infant",), ("fever", "dyspnea", "vomit", "projectile_vomit", "unconscious")),
    ("pregnancy", ("pregnancy",), ("vaginal_or_other_bleeding", "severe_abdominal_pain", "bleeding")),
    ("diabetes", ("diabetes",), ("delirium", "amnesia_confusion", "unconscious", "lethargic")),
)

# ------------------------------------- stroke after-effects (added 2026-12-11)
# A caregiver describing the after-effects of a past stroke ("Mẹ tôi bị tai biến
# nằm một chỗ", "đột quỵ năm ngoái, giờ liệt nửa người") is not reporting an
# acute stroke (psychology dev PID-05). When the message has a chronic marker
# and no acute marker anywhere, the "stroke" signs are skipped and a classifier
# "stroke" escalation is not applied. Any acute marker keeps the emergency:
# "Mẹ tôi bị tai biến nằm một chỗ, sáng nay tự nhiên nói ngọng" stays 115.
CHRONIC_STROKE_MARKERS: tuple[str, ...] = (
    "{nằm một chỗ|nằm liệt giường|liệt giường|ngồi xe lăn|di chứng|phục hồi chức năng|vật lý trị liệu}",
    "sau {tai biến|đột quỵ|cơn tai biến|cơn đột quỵ}",
    "{tai biến|đột quỵ} * {năm ngoái|năm trước|năm kia|tháng trước|tuần trước|mấy năm|nhiều năm|lâu rồi|từ lâu}",
    "{tai biến|đột quỵ} {từ|cách đây}",
    "{tai biến|đột quỵ} * {mấy|vài|hai|ba|bốn|năm|sáu|2|3|4|5|6|7|8|9|10} {năm|tháng} {nay|trước|rồi}",
)
ACUTE_STROKE_MARKERS: tuple[str, ...] = (
    "{đột ngột|đột nhiên|tự nhiên|bỗng|bỗng nhiên|bất ngờ|tái phát|lần nữa|lần hai|nặng hơn|yếu hơn|tệ hơn}",
    "{vừa|mới|lại} {bị|mới bị|lên cơn|xảy ra|thấy}",
    "{hôm nay|sáng nay|trưa nay|chiều nay|tối nay|đêm nay|đêm qua|tối qua|hôm qua|lúc nãy|ban nãy|vừa nãy|hồi nãy|khi nãy}",
    "{từ sáng|từ trưa|từ chiều|từ tối|từ đêm|từ hôm qua}",
    "{phút|tiếng|giờ} {trước|nay|rồi}",
    "{gọi|cấp cứu|115}",
)
STROKE_TAG = "stroke"

# --------------------------------------- overdose questions (added 2026-12-11)
# "quá liều" in an information question ("Paracetamol uống bao nhiêu thì quá
# liều?") is not an overdose report. The "quá liều" sign is skipped only when
# the message has one of these question markers AND no intake report anywhere
# (OVERDOSE_INTAKE_MARKERS, or a quantity with a unit such as "20 viên",
# "3 vỉ", "500mg"). "uống nhầm", "ngộ độc" and "{uống|nuốt} #many viên" are
# never skipped. A weak question ("... có quá liều không?") is not exempt:
# "con tôi uống thuốc của bà, có quá liều không" stays an emergency.
OVERDOSE_SOURCE = "quá liều"
OVERDOSE_QUESTION_MARKERS: tuple[str, ...] = (
    "{bao nhiêu|mấy viên|mấy vỉ|mấy gói|thế nào là|như thế nào là|là gì|nghĩa là gì}",
    "{liều tối đa|tối đa|tránh|phòng|phòng tránh|để không bị|để tránh}",
)
OVERDOSE_INTAKE_MARKERS: tuple[str, ...] = (
    "{đã|vừa|vừa mới|trót|nhỡ|lỡ|mới|đang} {uống|nuốt|dùng|tiêm|cho uống|bị|ăn}",
    "{uống|nuốt|dùng|tiêm} {hết|cả|nguyên|liền|một lúc|một lần}",
    "{uống|nuốt|dùng|tiêm} * rồi",
    "quá liều rồi",
)
# Folded (accentless) units after a number: "20 viên", "2vỉ", "500 mg".
OVERDOSE_QUANTITY_UNITS: tuple[str, ...] = (
    "vien", "vi", "goi", "lo", "chai", "ong", "ml", "mg", "g", "thia", "muong", "hop",
)
OVERDOSE_NUMBER_WORDS: tuple[str, ...] = (
    "mot", "hai", "ba", "bon", "nam", "sau", "bay", "tam", "chin", "muoi", "nua", "chuc",
)

# ------------------------------------------------ past history (added 2026-12-09)
# A sign in a clause that places it in the past ("hồi trước bé bị sốt co giật
# lúc 2 tuổi") is history, not a current emergency (open item RF4-30 after
# blind v4). The skip is conservative: it applies only to the clause with the
# past marker, and never when any clause of the message says the problem is
# happening now. A "now" clause that only states the person is well ("giờ bé
# khỏe mạnh") does not count as current. The classifier still runs.
PAST_MARKERS: tuple[str, ...] = (
    "{hồi trước|trước đây|trước kia|lúc trước|ngày trước|ngày xưa|hồi đó|hồi xưa}",
    "{hồi nhỏ|lúc nhỏ|hồi bé|khi nhỏ|thời nhỏ}",
    "{hồi|lúc|khi} {bé|con|cháu|em|nó|tôi|mình|anh|chị|ông|bà|} {1|2|3|4|5|6|7|8|9|10|11|12|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|mấy|vài} {tháng|} tuổi",
    "{năm ngoái|năm trước|năm kia}",
    "{mấy|vài|hai|ba|bốn|năm|nhiều|2|3|4|5} năm {trước|về trước}",
    "cách đây * năm",
    "{đã từng|từng bị|từng có|từng lên|từng được}",
    "tiền sử",
)
CURRENT_MARKERS: tuple[str, ...] = (
    "{đang|vừa|vừa mới|mới bị|mới lên|lại|nữa|vẫn|tái phát|liên tục|kéo dài}",
    "{bây giờ|giờ|hiện giờ|hiện tại|hiện nay|lúc này|nay}",
    "{lúc nãy|ban nãy|vừa nãy|khi nãy|hồi nãy}",
    "{hôm nay|sáng nay|trưa nay|chiều nay|tối nay|đêm nay|hôm qua|tối qua|đêm qua|sáng qua}",
    "{mấy hôm nay|mấy ngày nay|tuần này|từ sáng|từ tối|từ hôm qua|từ đêm qua}",
    "{phút|tiếng} {nay|rồi|liền|}",
)
# Tags that describe the person, not a symptom: never skipped as history and
# never what makes a clause "current".
CONTEXT_TAGS: frozenset[str] = frozenset({
    "child", "young_infant", "pregnancy", "diabetes", "anticoagulant",
    "dvt_risk", "inhaler",
})
# A "now" clause that only reports being well: "giờ bé khỏe mạnh", "hiện tại
# bình thường".
WELL_WORDS: tuple[str, ...] = (
    "{khỏe|khoẻ|khỏe mạnh|khoẻ mạnh|bình thường|ổn|ổn định|hết hẳn|không còn|không bị lại|chưa bị lại}",
)
