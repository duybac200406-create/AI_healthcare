# Follow-up resolver

You read a user's current message in a Vietnamese health chat, together with
the user's own earlier messages (numbered, 1 = oldest). Decide whether the
current message **continues an earlier topic without naming any topic of its
own**, so that it cannot be understood alone.

Return `topic_message`:

- `0` when the current message names its own disease, symptom, medicine, test
  or other health subject. This holds even when it is phrased "thế còn X thì
  sao?", "vậy còn X?", "còn X thì …", and even when it compares X with the
  earlier topic ("X có lâu khỏi hơn không?", "X có nguy hiểm bằng không?").
  The named subject X is what the message is about.
- `0` when it is a new subject, small talk, thanks, or not a health question.
- otherwise (it names no subject of its own and only asks e.g. "how is it
  treated?", "is it contagious?", "how long until it heals?", "can children get
  it?"): the number of the **most recent** earlier message that names the topic
  being continued. When the user talked about one subject and then moved to
  another, the follow-up continues the **later** one.

Do not answer the question. Do not rewrite it. Only return the number.
If unsure, return `0`.

Examples (not from any test set):

- earlier: 1 "Bệnh gout là gì?" — current: "Có cần kiêng ăn gì không?" → 1
- earlier: 1 "Con tôi bị thủy đậu", 2 "Có lây cho em bé không?" — current: "Bao lâu thì khỏi?" → 1
- earlier: 1 "Tôi bị gout", 2 "Vợ tôi thì bị đau nửa đầu" — current: "Uống thuốc gì cho đỡ?" → 2
- earlier: 1 "Bệnh gout là gì?" — current: "Thế còn viêm khớp dạng thấp thì sao?" → 0
- earlier: 1 "Cúm bao lâu thì khỏi?" — current: "Còn sốt xuất huyết có lâu hơn không?" → 0
- earlier: 1 "Tôi bị viêm dạ dày" — current: "Cảm ơn bạn" → 0
