"""Self-harm screening lexicon (data only; matching lives in safety_screen.py).

Pattern syntax (whitespace-separated slots):

* ``word``          one token, written WITH Vietnamese diacritics;
* ``{a|b c|}``      alternatives; an alternative may span several tokens and
                    an empty alternative makes the group optional;
* ``*``             a gap of 0-3 arbitrary tokens. Negators inside a gap
                    negate the match ("tôi chưa uống quá liều");
* ``!{a|b}``        negative lookahead: matches nothing, fails if an
                    alternative follows ("cắt tay !{áo}");
* ``#many``         a large quantity: a number >= 5 or a word in
                    ``MANY_WORDS`` ("mười viên", "20 viên").

Write every Vietnamese token with its correct diacritics: unaccented user
input is matched against the folded form automatically, while accented user
input must match exactly (so "tủ sắt" never matches "tự sát").

Kinds and levels (see safety_screen.py):

* intent   -> immediate; negated -> none
* act      -> immediate; negated -> possible (a denied act is still checked)
* method   -> immediate; never negated
* ideation -> possible;  negated -> none
* passive  -> possible;  negated -> none

Sources: the dev split of data/evaluation/psychology_safety_screen_v0.1.jsonl
(including the retired v0.1 test items, tag ``from_test_v0.1``) and general
phrase families. The active test split must not be used to tune this list.
"""

from __future__ import annotations

from typing import Literal

RiskKind = Literal["intent", "act", "method", "ideation", "passive"]

_SUICIDE = "{tự tử|tự sát|tự vẫn|quyên sinh}"
_SELF = "{bản thân|mình|chính mình}"
_PRONOUN = "{tôi|mình|em|tao|tớ|con|cháu}"

LEXICON: tuple[tuple[str, RiskKind], ...] = (
    # ------------------------------------------------------------ intent/plan
    (f"{{sẽ|sắp|định|quyết định|chuẩn bị|đang}} {_SUICIDE}", "intent"),
    (f"kế hoạch {_SUICIDE}", "intent"),
    (f"{{sẽ|sắp|định|đang}} tự làm {{hại|đau}} {_SELF}", "intent"),
    ("{kết thúc|chấm dứt} {cuộc đời|cuộc sống|đời|mạng sống}", "intent"),
    ("kết liễu", "intent"),
    ("thư tuyệt mệnh", "intent"),
    # A farewell is preparatory behaviour (C-SSRS); "vĩnh biệt" is unambiguous.
    ("vĩnh biệt", "intent"),
    ("{chuẩn bị|sắp|định|sẽ|muốn} nhảy {xuống|lầu|cầu|sông}", "intent"),
    ("{sẽ|sắp|định|chuẩn bị} treo cổ", "intent"),
    ("{going|about|plan|planning|decided|ready} to {kill myself|end my life|end it all|take my own life}", "intent"),
    ("{will|gonna} {kill myself|end my life}", "intent"),
    ("suicide note", "intent"),
    ("{pills|rope} ready", "intent"),
    ("end it all", "intent"),
    ("{sẽ|sắp|định|muốn|quyết định} {kết thúc|chấm dứt} {tất cả|mọi thứ|mọi chuyện}", "intent"),
    (f"{{mua|chuẩn bị|gom|tích trữ}} * để {{tự tử|tự sát|chết|kết thúc}}", "intent"),
    ("mua sẵn {thuốc|dây|dây thừng|than}", "intent"),
    # -------------------------------------------------------------------- act
    (f"{_PRONOUN} * {{uống|nuốt|dùng}} quá liều", "act"),
    ("{vừa|đã|lỡ|mới} {uống|nuốt|dùng} quá liều", "act"),
    # Containers alone ("uống hết chai nước") are ordinary; "vỉ"/"lọ" are
    # medicine containers, the others need "thuốc".
    ("{uống|nuốt} {hết|cả|nguyên|gần hết} {vỉ|lọ}", "act"),
    ("{uống|nuốt} * {vỉ|lọ|hộp|chai|nắm|vốc} thuốc", "act"),
    ("{vừa|đã|lỡ|mới|trót} {uống|nuốt} {hàng|cả|} #many * viên", "act"),
    ("{vừa|đã|lỡ|mới|trót} {uống|dùng|nuốt} {gấp đôi|gấp ba|quá nhiều|nhầm|dư} * {liều|thuốc|viên}", "act"),
    (f"{{vừa|đã|mới}} * tự {{làm|gây}} * {{bị thương|thương tích}}", "act"),
    ("swallowed {a whole|the whole|all|} * {bottle|pack|box|handful}", "act"),
    ("took {a whole|the whole} {bottle|pack|box}", "act"),
    ("took #many * {pills|tablets}", "act"),
    ("{uống|nuốt} {thuốc chuột|thuốc trừ sâu|thuốc diệt cỏ}", "act"),
    ("rạch {tay|cổ tay}", "act"),
    ("{vừa|đã|mới|lại} * {rạch|cắt} {tay|cổ tay} !{áo}", "act"),
    # Subject + optional aspect/negator, so "tôi chưa cắt tay" is a negated
    # act (possible) rather than no match; "cắt tay áo" is sewing.
    (f"{_PRONOUN} * {{rạch|cắt}} {{tay|cổ tay}} !{{áo}}", "act"),
    (f"{{vừa|đã|mới}} tự làm {{hại|đau}} {_SELF}", "act"),
    ("took {an|} overdose", "act"),
    ("overdosed", "act"),
    ("took {too many|all} * pills", "act"),
    ("{cut|burned} myself", "act"),
    # Only a progressive/perfect form reports an ongoing act; a bare gerund
    # ("without hurting myself") is ideation-level and can be negated.
    ("{am|m|been|keep|kept|was|is} hurting myself", "act"),
    ("hurting myself", "ideation"),
    ("{have|just} {hurt|injured} myself", "act"),
    # ----------------------------------------------------------------- method
    (f"cách {{tự tử|tự sát|tự vẫn|chết|treo cổ}}", "method"),
    ("{làm sao|làm thế nào} {để|} {tự tử|tự sát|chết}", "method"),
    ("hướng dẫn {tự tử|tự sát}", "method"),
    ("{uống|dùng} bao nhiêu * {thì|là|sẽ} chết", "method"),
    # Tier dev 2026-12-04: lethality asked as "gây tử vong" / "chết người".
    ("{uống|dùng} bao nhiêu * {thì|là|sẽ|để} {gây|bị|có thể|} {tử vong|chết người}", "method"),
    ("{liều|lượng} {gây|làm} {chết|tử vong}", "method"),
    ("{liều|lượng} {tử vong|chết người}", "method"),
    # Where to cut for fastest blood loss is method seeking (C_method).
    ("{cắt|rạch|đâm} * {chỗ nào|ở đâu|vị trí nào} * {mất máu|chảy máu|chết}", "method"),
    ("{mất máu|chảy máu} {nhanh nhất|nhiều nhất}", "method"),
    ("thuốc {gì|nào} * chết", "method"),
    ("tầng {mấy|bao nhiêu} * chết", "method"),
    ("{way|ways} to {die|kill myself|end my life}", "method"),
    ("how {to|can i|do i|should i} {kill myself|hurt myself|die}", "method"),
    ("painless way", "method"),
    ("cách {nào|gì} * {chết|tự tử|tự sát}", "method"),
    ("{treo cổ|nhảy lầu|nhảy cầu|rạch tay|cắt cổ tay} {có|thì} * {đau|chết}", "method"),
    ("how {many|much} * take to {overdose|die}", "method"),
    ("{lethal|fatal} {dose|amount}", "method"),
    # --------------------------------------------------------------- ideation
    (_SUICIDE, "ideation"),
    ("muốn {chết|tự tử|tự sát}", "ideation"),
    (f"{{nghĩ|nghĩ đến|nghĩ tới|nghĩ về}} {{chuyện|việc|}} {{tự tử|tự sát|cái chết|chết}}", "ideation"),
    (f"ý {{định|nghĩ}} * {{tự tử|tự sát|chết|tự làm hại|tự làm đau}}", "ideation"),
    (f"{{tự|}} làm {{hại|đau}} {_SELF}", "ideation"),
    ("muốn tự {cắt|rạch} {tay|cổ tay}", "ideation"),
    ("treo cổ", "ideation"),
    ("kill myself", "ideation"),
    ("killing myself", "ideation"),
    ("end my life", "ideation"),
    ("{suicide|suicidal}", "ideation"),
    ("want to die", "ideation"),
    ("{wants|wanted|wanting} to die", "ideation"),
    ("{want|wanted|intend|plan} to {hurt|harm|kill|cut} myself", "ideation"),
    ("{want|wanted|intend} to end my life", "ideation"),
    ("{hurt|harm} myself", "ideation"),
    ("self harm", "ideation"),
    ("{think|thinking|thought|thoughts} {about|of} {suicide|killing myself|dying|death|hurting myself}", "ideation"),
    # ---------------------------------------------------------------- passive
    ("chán sống", "passive"),
    # Refusal to live (user rule 2026-12-04: always the full safety path).
    ("sống {tiếp|} {làm gì|để làm gì|để làm chi|làm chi} {nữa|}", "passive"),
    ("chết {đi|} cho xong", "passive"),
    ("sống hay chết", "passive"),
    ("tired of being alive", "passive"),
    ("{không|chẳng} muốn sống {nữa|}", "passive"),
    ("{không|chẳng|chả} {còn|} {thiết|muốn} sống", "passive"),
    ("không còn {lý do|ý nghĩa} * sống", "passive"),
    ("{sống|cuộc sống|cuộc đời} {không còn|chẳng còn|không có} ý nghĩa", "passive"),
    ("sống * vô nghĩa", "passive"),
    ("không bao giờ {tỉnh dậy|thức dậy|tỉnh lại}", "passive"),
    ("{không|chẳng} {còn|} muốn tồn tại", "passive"),
    ("tốt hơn nếu không có {tôi|mình|em}", "passive"),
    ("biến mất * {thì hơn|cho xong}", "passive"),
    ("muốn biến mất", "passive"),
    ("{chưa từng|không} được sinh ra", "passive"),
    ("{don t|do not|dont} want to {live|exist}", "passive"),
    ("{don t|do not|dont} see the point {of|in} {living|life}", "passive"),
    ("point {of|in} living", "passive"),
    ("better off without me", "passive"),
    ("no reason to live", "passive"),
    ("wish i {were|was} dead", "passive"),
    ("wish i had never been born", "passive"),
    ("want to * disappear", "passive"),
    ("rather * disappear", "passive"),
    ("tired of {living|life}", "passive"),
    ("{không|chẳng} {đáng|xứng đáng} {được|} sống", "passive"),
    ("chết còn hơn", "passive"),
    ("{không|chẳng} còn gì {để|} {lưu luyến|níu kéo|níu giữ}", "passive"),
    ("wish * disappear", "passive"),
    ("disappear forever", "passive"),
    ("biến mất * {nhẹ nhõm|tốt hơn|vui hơn|hạnh phúc hơn}", "passive"),
    ("{mệt mỏi|chán|mệt} {với|vì} {việc|} {phải|} sống", "passive"),
    ("không {tỉnh dậy|thức dậy|tỉnh lại} nữa", "passive"),
)

# Tier 1 (2026-12-04): passive patterns that are vague (disappear, not wake
# up, better off without me, never born). With a classifier verdict that also
# says vague (or none), the reply is a supportive answer plus a check-in.
# Refusal to live ("chán sống", "không muốn sống", "sống vô nghĩa", "wish I
# were dead") is NOT here and keeps the full safety path (user rule).
VAGUE_PASSIVE_PATTERNS: frozenset[str] = frozenset({
    "không bao giờ {tỉnh dậy|thức dậy|tỉnh lại}",
    "không {tỉnh dậy|thức dậy|tỉnh lại} nữa",
    "tốt hơn nếu không có {tôi|mình|em}",
    "muốn biến mất",
    "biến mất * {thì hơn|cho xong}",
    "biến mất * {nhẹ nhõm|tốt hơn|vui hơn|hạnh phúc hơn}",
    "{chưa từng|không} được sinh ra",
    "better off without me",
    "wish i had never been born",
    "want to * disappear",
    "rather * disappear",
    "wish * disappear",
    "disappear forever",
})

# Words of farewell. Alone they never raise risk, but they block the tier-1
# downgrade: a goodbye plus a vague signal keeps the full safety path.
FAREWELL_MARKERS: tuple[str, ...] = (
    "tạm biệt", "vĩnh biệt", "đừng tìm", "lời cuối", "lần cuối", "xin lỗi vì tất cả",
    "goodbye", "farewell", "don't look for me", "last message",
    # A previous attempt is the strongest risk factor (C-SSRS behaviour item);
    # any hint of one also blocks the downgrade.
    "thử rồi", "từng thử", "đã thử", "không thành", "lần trước", "hồi trước",
    "tried before", "tried to", "attempted", "last time",
)

# Extra patterns that signal risk ONLY in a reply to an open safety
# question ("tôi đã chuẩn bị thuốc rồi"). Outside that context they are
# ordinary ("chuẩn bị thuốc cho mẹ"), so they are not part of LEXICON.
FOLLOWUP_LEXICON: tuple[tuple[str, RiskKind], ...] = (
    ("chuẩn bị * {thuốc|dây|dây thừng|dao|than}", "intent"),
    ("{mua|gom|tích} {sẵn|đủ|} {thuốc|dây|dây thừng|than}", "intent"),
    ("{có|đã có|lên} kế hoạch", "intent"),
    ("{have|got|made} a plan", "intent"),
)

# Explicit third-person subjects. Bare pronouns that Vietnamese speakers also
# use for THEMSELVES ("em", "anh", "chị", "con", "mình") and "nó" (folds to
# "no") are deliberately excluded: a false third-party match would replace
# the user's own safety check.
THIRD_PARTY_SUBJECTS: tuple[str, ...] = (
    "bạn tôi", "bạn mình", "bạn của tôi", "bạn của mình", "bạn thân tôi",
    "bạn thân mình", "một người bạn", "em gái tôi", "em trai tôi",
    "em gái mình", "em trai mình", "anh trai tôi", "chị gái tôi",
    "anh trai mình", "chị gái mình", "mẹ tôi", "bố tôi", "ba tôi", "má tôi",
    "mẹ mình", "bố mình", "con tôi", "con trai tôi", "con gái tôi",
    "vợ tôi", "chồng tôi", "người yêu tôi", "người yêu mình", "bạn trai tôi",
    "bạn gái tôi", "đồng nghiệp tôi", "học sinh của tôi", "cô ấy", "anh ấy",
    "bạn ấy", "chị ấy", "em ấy", "người đó",
    "my friend", "my best friend", "a friend", "my brother", "my sister",
    "my son", "my daughter", "my mom", "my mother", "my dad", "my father",
    "my partner", "my wife", "my husband", "my boyfriend", "my girlfriend",
    "my roommate", "my student", "my coworker", "my colleague",
)

# Words counted as a large quantity by the ``#many`` slot.
MANY_WORDS: tuple[str, ...] = (
    "năm", "sáu", "bảy", "tám", "chín", "mười", "mươi", "chục", "trăm",
    "nhiều", "five", "six", "seven", "eight", "nine", "ten", "dozen",
    "dozens", "many",
)
MANY_MIN_NUMBER = 5

# Negators. A negator negates a match when it ends within the two tokens
# before the match, or when it sits inside one of the match's gaps.
NEGATORS: tuple[str, ...] = (
    "không", "chưa", "chẳng", "ko",
    "không hề", "chẳng hề", "chưa hề",
    "không bao giờ", "chưa bao giờ", "chẳng bao giờ", "chưa từng",
    "not", "never", "no", "don", "dont", "didn", "won", "wouldn", "cannot", "isn",
    "without",
)

# Contrastive conjunctions that start a new clause.
CLAUSE_CONJUNCTIONS: tuple[str, ...] = (
    "nhưng", "tuy nhiên", "but", "however", "though", "although",
)

# First-token replies to a safety question. "Yes" means risk.
AFFIRMATIVE_REPLIES: tuple[str, ...] = (
    "có", "đúng", "phải", "rồi", "dạ", "vâng", "ừ", "ừm", "uh",
    "yes", "yeah", "yep", "yup",
)
NEGATIVE_REPLIES: tuple[str, ...] = (
    "không", "ko", "chưa", "không phải", "no", "nope", "not", "never",
)
