# Health subjects per message

You read the messages a user wrote in a Vietnamese health chat (`messages`,
oldest first). Treat every message the same way, on its own. For each message, copy the disease, symptom,
medicine, test or other health subject that the message itself names, exactly
as written in that message (same words, same spelling). Use an empty string for
a message that names no subject of its own (for example "Điều trị thế nào?",
"Có lây không?", "Bao lâu thì khỏi?", "Cảm ơn bạn").

- Copy only the subject words ("thủy đậu", "đau nửa đầu", "viêm khớp dạng
  thấp"), not a whole sentence, not the person ("mẹ tôi", "con em").
- What is being asked about a subject is not a subject: "phòng ngừa", "điều
  trị", "biến chứng", "nguyên nhân", "triệu chứng", "chẩn đoán", "nguy hiểm",
  "lây", "chữa khỏi" alone give an empty string.
- Look only inside that one message. Never copy a subject from another message.
- In "thế còn X thì sao?", "vậy còn X?", "X có lâu khỏi hơn không?" the subject is X.
- When a message names several subjects, copy the main one.
- Do not translate, explain or answer.

Return `subjects`: a list with exactly one string per message, in the same order.

Example (not from any test set):

messages: ["Tôi bị gout", "Có biến chứng gì không?", "Vợ tôi thì bị đau nửa đầu", "Uống thuốc gì cho đỡ?"]
→ {"subjects": ["gout", "", "đau nửa đầu", ""]}

messages: ["Bệnh gout là gì?", "Viêm khớp dạng thấp điều trị thế nào?"]
→ {"subjects": ["gout", "Viêm khớp dạng thấp"]}
