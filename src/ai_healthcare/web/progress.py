"""Progress labels for the web UI (lever A, latency contract
latency_frame_v2_contract_v1, 2026-12-15).

While a turn runs, the page shows which step is working, named from the
pipeline module of the model call that just started. Only fixed labels are
sent: no user text, no model text, and never part of an answer before every
check has run.
"""

from __future__ import annotations

DEFAULT_LABEL = "Đang xử lý"
# Matched on the module path (e.g. "agents/medical_rag.py"), first match wins.
_LABELS = (
    ("safety_classifier", "Đang kiểm tra an toàn"),
    ("red_flag", "Đang kiểm tra dấu hiệu nguy hiểm"),
    ("psychology", "Đang chuẩn bị lời khuyên"),
    ("commander", "Đang hiểu câu hỏi"),
    ("followup", "Đang hiểu câu hỏi"),
    ("clarifier", "Đang phân tích triệu chứng"),
    ("symptom", "Đang phân tích triệu chứng"),
    ("query_translation", "Đang tìm tài liệu y khoa"),
    ("dense_retriever", "Đang tìm tài liệu y khoa"),
    ("retriev", "Đang tìm tài liệu y khoa"),
    ("medication_verifier", "Đang đối chiếu với tài liệu"),
    ("consistency", "Đang đối chiếu với tài liệu"),
    ("medical_rag", "Đang chọn thông tin từ tài liệu"),
    ("medical_translator", "Đang dịch sang tiếng Việt"),
    ("segment_selection", "Đang dịch sang tiếng Việt"),
    ("medication", "Đang tra cứu thông tin thuốc"),
    ("playbook", "Đang chuẩn bị lời khuyên"),
    ("card_selector", "Đang chuẩn bị lời khuyên"),
)


def progress_label(module: str) -> str:
    name = (module or "").lower()
    for key, label in _LABELS:
        if key in name:
            return label
    return DEFAULT_LABEL
