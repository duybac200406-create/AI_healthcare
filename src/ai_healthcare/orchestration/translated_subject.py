"""Translated document text addressed to the patient (plan step B5, 2026-12-19).

The offline translations render the documents' "you" as "bạn". When the user
asks about a relative ("mẹ tôi bị đau bụng"), the claims then speak to the
user as if they were ill. This module rewrites, for display only and after
every quote, number and consistency check, the Vietnamese claim text:

* glossary: "nhà cung cấp dịch vụ chăm sóc sức khỏe" (health care provider)
  becomes "bác sĩ", for every patient;
* subject: for a relative, "bạn" becomes the relative ("mẹ bạn"). A claim that
  already speaks of a third person (a child, a relative, a caregiver, "họ")
  is left as it is: there "bạn" is the one caring for them.

Deterministic. On by default after a blind judge pass (PROGRESS §26 B5);
AI_HEALTHCARE_RAG_SUBJECT_REWRITE=off disables it.
"""

from __future__ import annotations

import re

from ai_healthcare.orchestration.patient import cap

_PROVIDER = re.compile(
    r"\b(?:nhà|người) cung cấp (?:dịch vụ )?(?:chăm sóc sức khỏe|chăm sóc y tế|y tế)\b", re.IGNORECASE)

# A claim about someone other than the reader: "bạn" is then the caregiver.
# "cha mẹ"/"bố mẹ" are not here: in family history ("Nếu có cha mẹ … mắc …,
# nguy cơ bạn mắc …") they are the patient's family (dev PC-DEV-29, 2026-12-19);
# advice to parents also names the child ("con", "trẻ"), which stays here.
_THIRD_PERSON = re.compile(
    r"\b(?:con|trẻ|bé|em bé|trẻ em|trẻ sơ sinh|thai nhi|người thân|người bệnh|bệnh nhân|người đó|"
    r"người ấy|người này|họ|ai đó|người khác|người chăm sóc|người nhà|người lớn tuổi|"
    r"vợ|chồng|ông|bà)\b", re.IGNORECASE)
# "bạn bè", "bạn đời", "bạn tình"… are other people, not the reader.
_YOU = re.compile(r"\b[Bb]ạn\b(?!\s+(?:bè|đời|tình|trai|gái|cùng|học|thân|đồng|bạn|nhỏ)\b)")


# Claims that hold for one sex only (blind judge 2026-12-19: "Nếu ông bạn đang
# mang thai…"). Such a claim is rewritten only for a relative known to be of
# that sex; otherwise it keeps addressing the reader.
_FEMALE_ONLY = re.compile(
    r"\b(?:mang thai|có thai|mang bầu|có bầu|thai kỳ|thai phụ|phụ nữ mang thai|cho con bú|"
    r"sinh con|sau sinh|sau khi sinh|kinh nguyệt|hành kinh|mãn kinh|tử cung|buồng trứng|âm đạo|"
    r"cổ tử cung|tránh thai)\b", re.IGNORECASE)
_MALE_ONLY = re.compile(r"\b(?:tuyến tiền liệt|tinh hoàn|dương vật|tinh trùng|bìu)\b", re.IGNORECASE)
_FEMALE = re.compile(r"^(?:mẹ|má|bà|vợ|chị|em gái|con gái|bạn gái)\b(?! (?:mẹ|bà)\b)", re.IGNORECASE)
_MALE = re.compile(r"^(?:bố|ba|cha|ông|chồng|anh|em trai|con trai|bạn trai)\b(?! (?:mẹ|bà)\b)", re.IGNORECASE)


def _fits_sex(text: str, patient: str) -> bool:
    if _FEMALE_ONLY.search(text) and not _FEMALE.match(patient):
        return False
    if _MALE_ONLY.search(text) and not _MALE.match(patient):
        return False
    return True


def apply_glossary(text: str) -> str:
    def repl(m: re.Match[str]) -> str:
        return "Bác sĩ" if m.group(0)[0].isupper() else "bác sĩ"
    return _PROVIDER.sub(repl, text)


def address_patient(text: str, patient: str | None) -> str:
    """``text`` with the glossary applied and, for a relative, "bạn" → the relative."""
    text = apply_glossary(text)
    if (patient is None or not _YOU.search(text) or _THIRD_PERSON.search(text)
            or not _fits_sex(text, patient)):
        return text

    def repl(m: re.Match[str]) -> str:
        start = m.start() == 0 or re.search(r"[.!?:\n]\s*$", text[:m.start()]) is not None
        return cap(patient) if (start or m.group(0)[0] == "B") else patient
    return _YOU.sub(repl, text)
