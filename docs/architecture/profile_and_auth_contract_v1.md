# Accounts, simulated medical profile and profile warnings: contract v1

Written 2026-12-02, before the code. User decisions 2026-11-27 and 2026-12-02: self-registration; chat history stored in a local file; add-only profile warnings in the Medication and Symptom tabs. **Synthetic data only.** This is a local research prototype; the authentication is not production auth.

## 1. Storage

One SQLite file, `data/local/app/app.sqlite3`. It is git-ignored (`data/local/`, `*.sqlite3`), so it is never committed. It has four tables:

| Table | Contents |
|---|---|
| `users` | id, username (unique, case-insensitive), display name, password hash, created time |
| `sessions` | SHA-256 of the session token (the raw token exists only in the cookie), user id, expiry |
| `profiles` | user id, profile JSON (validated by `MedicalProfile`), updated time |
| `conversations` | id, user id, tab, title, `ConversationState` JSON, messages JSON, updated time |

The other users' data is never readable. Every API call checks that the conversation belongs to the session's user.

## 2. Authentication

- Usernames are 3–32 characters: letters, digits, `.`, `_`, `-`.
- Passwords are 8–128 characters. They are stored with `hashlib.scrypt` (n=2^14, r=8, p=1, 16-byte random salt) and compared in constant time.
- Sessions use a random 32-byte token in an `HttpOnly`, `SameSite=Strict` cookie, valid for 7 days. Logging out deletes the session row.
- A wrong username and a wrong password return the same message.
- After 5 failed logins for one username within 5 minutes, further attempts are refused for 5 minutes (in-process counter).

## 3. Profile (`schemas/profile.py::MedicalProfile`)

All fields are optional. An empty field means "not recorded"; it never means "none".

| Field | Meaning |
|---|---|
| `date_of_birth` | Gives the age in years and, under 2 years, in months. |
| `sex` | `nam`, `nữ` or `khác` |
| `pregnant`, `breastfeeding` | Allowed only when `sex` is `nữ` |
| `allergies` | Up to 20 items. Each has the user's text, plus an RxNorm term and RxCUI once the user confirms a match. Free text that matches nothing is kept as text. |
| `current_medications` | Same structure as `allergies` |
| `chronic_conditions` | Up to 20 free-text items. **Displayed only; not used by any check in v1.** |

Medicine names are resolved with the MedicationAgent preview: an exact RxNorm or alias match, or a suggestion that the user must confirm. Nothing is stored as resolved without that confirmation.

## 4. Where the profile is used

- **Never passed to any LLM agent.** The Commander, Symptom, Medical RAG, Medication generation and Psychology agents run exactly as without a profile.
- The checks are deterministic code that runs on the finished `TurnResult`. They can only **add** a "Lưu ý theo hồ sơ của bạn" block:
  - they never remove or change an answer, a 115 alert or a safety response;
  - they never state that something is safe;
  - a check with no finding adds nothing.

### 4.1 Medication tab: the turn has `medication_output` with `medication_mentions`

| Check | Rule |
|---|---|
| Allergy | An ingredient of the asked medicine (brand → ingredients through `ingredients_for_brand`) equals a confirmed allergy ingredient, or belongs to the same curated class. The classes are: penicillins; cephalosporins (cross-reactivity note with penicillins); sulfonamide antibiotics; NSAIDs including aspirin. Warning: "Hồ sơ ghi bạn dị ứng X; thuốc này chứa Y…, không tự dùng, hỏi bác sĩ/dược sĩ". |
| Interaction | Each asked medicine is checked against each confirmed current medication with `ddinter_for_pair`. The warning gives the DDInter level and the pair. No row adds nothing: a missing row is not evidence of no interaction. |
| Pregnancy / breastfeeding | The FDA label of the asked medicine has a `pregnancy`, `nursing_mothers`, `lactation` or `pregnancy_or_breast_feeding` section. Warning: "Nhãn thuốc có mục dành cho phụ nữ mang thai/cho con bú…". The section's own wording is quoted as evidence. |
| Age | Age under 12 with a `pediatric_use` section, or age 65 or over with `geriatric_use`, adds a note that the label has a section for this age group. |

### 4.2 Symptom tab: the turn ran SymptomAgent, or the red-flag screen flagged it

- **Pregnant:** add "Bạn đang mang thai: hãy liên hệ bác sĩ sản khoa sớm. Gọi 115 nếu ra máu âm đạo, đau bụng dữ dội, đau đầu dữ dội kèm nhìn mờ, co giật hoặc phù mặt/tay đột ngột". Source: NHS pregnancy warning signs.
- **Age under 3 months and a present "fever" mention:** add an emergency note to call 115 or go to the emergency department now. Source: NICE NG143. This note is added in the profile block; the existing red-flag output is unchanged.
- **Age 65 or over:** no automatic note in v1.

## 5. Acceptance (tests before code)

- **Auth:** register, login, logout and session expiry; duplicate username; wrong password with the same message; lockout; scrypt hash never equals the password; session cookie flags.
- **Isolation:** user A cannot read, write or delete user B's conversation or profile (404).
- **Persistence:** a conversation and its `ConversationState` survive a server restart (a new store on the same file).
- **Profile validation:** pregnancy with `sex` ≠ `nữ` is rejected; item limits; a future date of birth is rejected.
- **Checks, one test per rule above:** a positive case, plus a negative case where nothing is added. A missing DDInter row adds nothing. Checks never change the other blocks.
- **The profile never reaches the agents:** a test asserts the LLM providers' inputs do not contain profile text.
