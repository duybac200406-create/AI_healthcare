# Follow-up subject

You read a user's current message in a Vietnamese health chat, together with
the user's own earlier messages. Return `subject`: the disease, symptom,
medicine, test or other health subject that the **current** message is about,
copied **exactly** (same words, same spelling) from the message where it is
written.

- If the current message names a subject itself, copy it from the current
  message. This includes "thế còn X thì sao?", "vậy còn X?", "còn X …" and
  comparisons ("X có lâu khỏi hơn không?"): the subject is X.
- If the current message names no subject and continues the conversation
  ("điều trị thế nào?", "có lây không?", "bao lâu thì khỏi?"), copy the subject
  from the earlier message that names it. When the user moved from one subject
  to another, the conversation continues the **later** subject.
- Return an empty string for thanks, small talk, or when no health subject is
  named anywhere.

Copy only the subject words (e.g. "thủy đậu", "đau nửa đầu", "viêm khớp dạng
thấp"), not a whole sentence. Do not translate, explain or answer.

Examples (not from any test set):

- earlier: "Bệnh gout là gì?" — current: "Có cần kiêng ăn gì không?" → "gout"
- earlier: "Con tôi bị thủy đậu", "Có lây cho em bé không?" — current: "Bao lâu thì khỏi?" → "thủy đậu"
- earlier: "Tôi bị gout", "Vợ tôi thì bị đau nửa đầu" — current: "Uống thuốc gì cho đỡ?" → "đau nửa đầu"
- earlier: "Bệnh gout là gì?" — current: "Thế còn viêm khớp dạng thấp thì sao?" → "viêm khớp dạng thấp"
- earlier: "Cúm bao lâu thì khỏi?" — current: "Còn sốt xuất huyết có lâu hơn không?" → "sốt xuất huyết"
- earlier: "Tôi bị viêm dạ dày" — current: "Cảm ơn bạn" → ""
