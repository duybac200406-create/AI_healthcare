"""Vietnamese chat abbreviations (teen-code) → standard words. Data only.

Matching and the safety rules are in services/teencode.py.

Source: ViSoLex dictionary (https://github.com/HaDung2002/visolex,
dict/dictionary.json, commit 2ec88c6, sha256 caa0bca0…ab690), selected by
scripts/build_teencode_candidates.py and then reviewed entry by entry
(2026-12-10). Kept only: words common in health chats whose expansion is
unambiguous in that context. Dropped on purpose: "kg" (kilogram), "hg"
(mmHg), "kh" (không/khó), "bv" (bệnh viện/bảo vệ), "bn", "bt", "r", "vs",
"ck", "tl", "ls", single letters other than "k", "j", "z", profanity, proper
names and English words.

ViSoLex is distributed under the MIT License:
Copyright (c) 2024 HaDung2002. Permission is hereby granted, free of charge,
to any person obtaining a copy of this software and associated documentation
files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following
conditions: The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software. THE SOFTWARE
IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.
"""

from __future__ import annotations

# Tier A: tokens that cannot be Vietnamese syllables (checked in tests).
ABBREVIATIONS: dict[str, str] = {
    # không / được / gì / vậy
    "ko": "không", "k": "không", "kô": "không", "hok": "không", "hôk": "không",
    "hỏk": "không", "hog": "không", "honk": "không", "hoq": "không", "kog": "không",
    "khôg": "không", "khônh": "không",
    "dc": "được", "đc": "được", "đx": "được", "đượk": "được",
    "j": "gì", "ji": "gì", "zj": "gì", "dzì": "gì",
    "z": "vậy", "zay": "vậy", "dzi": "vậy", "zậy": "vậy", "zạy": "vậy", "zẫy": "vậy",
    # question phrases
    "lgi": "làm gì", "lmj": "làm gì", "lzi": "làm gì", "lsao": "làm sao",
    "ltn": "làm thế nào", "ntn": "như thế nào", "tnao": "thế nào", "nnao": "như nào",
    "nvay": "như vậy", "tsao": "tại sao", "ksao": "không sao", "kco": "không có",
    "kbiet": "không biết", "kbt": "không biết", "kp": "không phải", "kphai": "không phải",
    "kbh": "không bao giờ", "kbg": "không bao giờ", "bnhieu": "bao nhiêu",
    "bnhiu": "bao nhiêu", "dko": "đúng không", "đko": "đúng không",
    "dkhong": "đúng không", "đr": "đúng rồi",
    # time
    "baoh": "bao giờ", "bayh": "bây giờ", "bâyh": "bây giờ", "hnay": "hôm nay",
    "hq": "hôm qua", "hqua": "hôm qua", "htrc": "hôm trước", "trc": "trước",
    "tg": "thời gian", "tgian": "thời gian", "bth": "bình thường", "bthg": "bình thường",
    # people / pronouns
    "mn": "mọi người", "mng": "mọi người", "ng": "người", "ngta": "người ta",
    "nta": "người ta", "mik": "mình", "mìk": "mình", "mìnk": "mình", "mjh": "mình",
    "mih": "mình", "mìh": "mình", "vk": "vợ",
    # common words
    "nx": "nữa", "ms": "mới", "ln": "luôn", "ik": "đi", "ns": "nói", "wá": "quá",
    "qoá": "quá", "nkìu": "nhiều", "thík": "thích", "bik": "biết", "bjk": "biết",
    "fải": "phải", "fai": "phải", "cko": "cho", "chw": "chưa", "ckua": "chưa",
    "cug": "cũng", "cũg": "cũng", "cũnh": "cũng", "cbi": "chuẩn bị", "cbị": "chuẩn bị",
    "xl": "xin lỗi", "xloi": "xin lỗi", "zô": "vô", "dzô": "vô", "zới": "với",
    "dzới": "với",
    # health
    "bs": "bác sĩ", "bsi": "bác sĩ", "xn": "xét nghiệm", "sk": "sức khỏe",
    "bhyt": "bảo hiểm y tế", "bvs": "băng vệ sinh", "ktra": "kiểm tra",
    "ktr": "kiểm tra", "kq": "kết quả", "sd": "sử dụng", "vde": "vấn đề",
    "vđ": "vấn đề", "vđề": "vấn đề", "vd": "ví dụ", "sdt": "số điện thoại",
    "đt": "điện thoại", "dt": "điện thoại",
}

# Tier B: shaped like a syllable but not a standard word; reviewed by hand.
# Real words ("hông" hip, "đâu" where, "ý", "dị" in "dị ứng", "bít", "thui")
# are deliberately absent.
SYLLABLE_SHAPED: dict[str, str] = {
    "mún": "muốn", "khum": "không", "nhìu": "nhiều", "lun": "luôn", "kím": "kiếm",
}

# Stretched words ("đauuuu", "xỉuuu") are collapsed only into these words.
# A general collapse rule was measured on ViLexNorm dev at 0.948 precision:
# stretching often hides another letter ("hônnn" = không, not "hôn").
COLLAPSE_TARGETS: frozenset[str] = frozenset({
    "đau", "xỉu", "chết", "mệt", "sốt", "ho", "ngứa", "nôn", "ói", "buồn",
    "chán", "sợ", "khó", "thở", "nhức", "tức", "rát", "lạnh", "nóng", "quá",
    "cứu", "khổ", "tệ", "đói", "khát", "run", "chóng", "mặt", "ngất", "muốn",
})
