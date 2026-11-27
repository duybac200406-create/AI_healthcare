# PROJECT HANDOFF – AI HEALTHCARE ASSISTANT
## Product reference: Ant Afu (蚂蚁阿福)
## Role: Independent AI Architect, Technical Reviewer & Project Roadmap Planner

Bạn đang tiếp nhận một dự án AI Healthcare Assistant được phát triển bằng Python, hướng tới một sản phẩm trợ lý sức khỏe có định hướng trải nghiệm tương tự Ant Afu (蚂蚁阿福) của Ant Group.

Bạn không được coi đây đơn thuần là một chatbot hỏi đáp y tế, một ứng dụng RAG cơ bản hoặc một dự án phân loại triệu chứng.

Nhiệm vụ của bạn là kiểm tra toàn bộ repository, đánh giá trạng thái thực tế, xác định các khoảng trống kiến trúc và đề xuất một lộ trình phát triển khả thi để đưa dự án tiến tới một **Multi-Agent AI Healthcare Assistant hoàn chỉnh, có khả năng mở rộng, sử dụng Medical RAG, chuyên môn hóa các agent và Fine-tuning khi có đủ dữ liệu cũng như cơ sở đánh giá.**

Tôi muốn bạn tư duy như một kiến trúc sư hệ thống AI Healthcare, đồng thời đóng vai trò reviewer độc lập. Không mặc định những quyết định kỹ thuật trước đây đều đúng.

---

# PART 1. PRODUCT VISION – MỤC TIÊU SẢN PHẨM

## 1.1. Sản phẩm tham chiếu: Ant Afu

Mục tiêu sản phẩm là xây dựng một AI Healthcare Assistant lấy Ant Afu làm hình mẫu về định hướng sản phẩm và trải nghiệm người dùng.

Tôi muốn hướng tới một trợ lý sức khỏe có khả năng:

1. Health Q&A:
   - Tiếp nhận các câu hỏi liên quan đến sức khỏe.
   - Giải thích thông tin y tế bằng ngôn ngữ dễ hiểu.
   - Trả lời dựa trên bằng chứng và tài liệu y khoa đáng tin cậy.
   - Có thể giải thích nguồn thông tin, giới hạn và mức độ chắc chắn.

2. Health Companion:
   - Ghi nhận những biểu hiện sức khỏe mà người dùng tự báo cáo.
   - Ghi nhớ bối cảnh sức khỏe qua nhiều lần hội thoại.
   - Theo dõi sự thay đổi của biểu hiện theo thời gian.
   - Phân biệt thông tin lịch sử, hiện tại, đã cải thiện, tái phát và chưa xác định.
   - Hỗ trợ người dùng hiểu rõ hơn về tình trạng sức khỏe của mình.

3. Health Management:
   - Hỗ trợ quản lý thông tin sức khỏe cá nhân.
   - Hỗ trợ tra cứu và quản lý thông tin thuốc.
   - Hỗ trợ theo dõi các thông tin sức khỏe quan trọng.
   - Có thể mở rộng thành các tính năng quản lý sức khỏe khác khi MVP đủ ổn định.

4. Personalized Health Assistance:
   - Sử dụng ngữ cảnh và lịch sử tương tác có kiểm soát.
   - Tránh hỏi lại những thông tin đã có.
   - Phân biệt thông tin do người dùng cung cấp với suy luận của AI.
   - Cá nhân hóa phản hồi mà không tự ý tạo ra thông tin y tế.

5. Safety and Trust:
   - Không tự ý chẩn đoán bệnh.
   - Không bịa đặt dữ liệu y khoa.
   - Không tự suy luận quan hệ nhân quả giữa thuốc và triệu chứng.
   - Không tự đưa ra chỉ định điều trị.
   - Biết từ chối hoặc chuyển hướng khi vượt quá phạm vi an toàn.
   - Có khả năng truy xuất nguồn bằng chứng và kiểm soát đầu ra.

Ant Afu là sản phẩm tham chiếu, không phải yêu cầu phải sao chép toàn bộ hệ sinh thái hoặc mọi tính năng thương mại của họ.

Bạn cần phân biệt:
- Product vision.
- MVP scope.
- Features có thể triển khai ở các phase sau.
- Những tính năng cần dịch vụ y tế, thiết bị hoặc tích hợp bên ngoài.

Không tuyên bố dự án đã đạt tương đương Ant Afu. Hãy xác định khoảng cách thực tế giữa dự án hiện tại và mục tiêu đó.

## 1.2. Định hướng kỹ thuật

Kiến trúc mục tiêu:

**Multi-Agent AI Healthcare Assistant + Medical RAG + Fine-tuning**

Đây là yêu cầu kiến trúc quan trọng.

Tôi không muốn dự án cuối cùng bị đơn giản hóa thành:
- Một chatbot gọi một LLM.
- Một agent duy nhất xử lý mọi việc.
- Một pipeline RAG đơn giản rồi trả kết quả.
- Một demo giao diện không có hệ thống xử lý phía sau.

Các thành phần cần phối hợp thành một hệ thống có hợp đồng đầu vào/đầu ra rõ ràng, có validation, safety và khả năng đánh giá độc lập.

---

# PART 2. EXPECTED SYSTEM ARCHITECTURE

Kiến trúc định hướng hiện tại:

User
→ Frontend
→ Backend/API
→ Commander Agent
→ Python Orchestrator
→ Specialized Agents
→ Medical RAG / Data Stores / Tools
→ Validation & Safety Layer
→ Response Aggregation
→ Final Vietnamese Response

Các thành phần chuyên biệt dự kiến:

### 1. Commander Agent
Nhiệm vụ:
- Nhận diện intent.
- Phân tích yêu cầu người dùng.
- Phân rã thành các task phù hợp.
- Chọn agent cần thiết.
- Xây dựng execution plan có cấu trúc.

Commander không phải bác sĩ, không tự chẩn đoán và không thay thế specialist agents.

### 2. Medical RAG Agent
Nhiệm vụ:
- Truy xuất kiến thức y khoa.
- Tìm kiếm tài liệu phù hợp với câu hỏi.
- Phân tích và tổng hợp bằng chứng.
- Trả lời dựa trên nguồn.
- Cung cấp citation/source traceability.
- Phân biệt bằng chứng trực tiếp, suy luận và thông tin chưa được xác minh.

Cần đánh giá cách kết hợp:
- Document ingestion.
- Chunking.
- Embedding.
- Vector retrieval.
- Hybrid search.
- Reranking.
- Context construction.
- Answer generation.
- Citation verification.

### 3. Symptom Agent
Nhiệm vụ:
- Trích xuất biểu hiện sức khỏe do người dùng báo cáo.
- Nhận diện triệu chứng, dấu hiệu quan sát được, trải nghiệm tâm lý và thay đổi chức năng.
- Bảo toàn nguyên văn nguồn.
- Xác định polarity và thuộc tính khi có bằng chứng.
- Không đưa ra chẩn đoán.
- Không tự đánh giá quan hệ nhân quả giữa thuốc và triệu chứng.

Symptom Agent đã có một lượng code và test đáng kể, nhưng chưa được xem là hoàn thiện.

### 4. Medication Agent
Nhiệm vụ:
- Tra cứu thông tin thuốc.
- Xác định hoạt chất, tên thương mại và thông tin liên quan.
- Truy xuất dữ liệu thuốc từ dataset hoặc nguồn đáng tin cậy.
- Hỗ trợ so sánh, giải thích thông tin thuốc trong giới hạn an toàn.
- Không tự đưa ra chỉ định dùng hoặc ngừng thuốc.

Phải kiểm tra xem implementation hiện tại đã có những chức năng nào, chưa có những chức năng nào.

### 5. Psychology Support Agent
Nhiệm vụ:
- Tiếp nhận và phản hồi các vấn đề hỗ trợ tâm lý trong phạm vi phù hợp.
- Thể hiện sự đồng cảm.
- Không tự chẩn đoán rối loạn tâm thần.
- Nhận diện tình huống cần chuyển hướng an toàn.
- Phân biệt hỗ trợ tâm lý thông thường và tình huống nguy cơ cao.

Cần review đặc biệt ranh giới an toàn, chính sách chuyển tuyến và cách tích hợp với toàn hệ thống.

### 6. Python Orchestrator
Nhiệm vụ:
- Thực thi plan của Commander.
- Quản lý luồng gọi agent.
- Validation kết quả.
- Xử lý lỗi và timeout.
- Quản lý trạng thái thực thi.
- Tổng hợp kết quả.
- Không phụ thuộc vào logic nội bộ của từng agent.

### 7. Validation & Safety
Cần đánh giá:
- Input validation.
- Output schema validation.
- Hallucination controls.
- Source evidence verification.
- Medical safety boundaries.
- Prompt injection protection.
- Agent permission boundaries.
- Conflict resolution giữa các agent.
- Logging và auditability.

Bạn phải đánh giá xem nên triển khai validation tại agent, orchestrator hay một lớp độc lập. Không mặc định một cách thiết kế khi chưa xem code.

---

# PART 3. PROJECT ENVIRONMENT AND CONSTRAINTS

## 3.1. Development environment

Workspace:

`D:\AI Healthcare`

Operating system: Windows 11.

Development:
- VS Code.
- Python 3.12.10.
- Virtual environment `.venv`.
- PowerShell.
- Git.

Các thành phần đã được sử dụng trong quá trình phát triển gồm:
- Streamlit.
- Pydantic v2.
- Pytest.
- Ollama.
- Qdrant/Docker.
- Python-based orchestration.

Hãy kiểm tra phiên bản thực tế trong repository, không mặc định thông tin trên vẫn hoàn toàn cập nhật.

## 3.2. Hardware and budget

Phần cứng hiện có:
- GPU NVIDIA RTX 3060 12GB VRAM.
- RAM 16GB.
- CPU Intel i5-12400F.
- Mainboard B760.

Ràng buộc:
- Ngân sách thấp.
- Ưu tiên local inference.
- Không sử dụng cloud API trong pipeline chính nếu chưa được tôi đồng ý.
- Không đề xuất mô hình quá lớn mà không phân tích memory, context, quantization và latency.
- Không mặc định phải fine-tune ngay.
- Ưu tiên tái sử dụng backend/model đang có.

Ollama model đã dùng trong đánh giá gần đây:

`qwen3:8b`

Cấu hình benchmark gần nhất:
- temperature = 0.
- num_ctx = 16384.
- num_predict = 2048.
- no_think = true.

Một hướng model từng được cân nhắc:
- Commander: Qwen3-8B-Instruct GGUF Q4_K_M.
- Specialist agents: Qwen2.5-7B-Instruct GGUF Q4_K_M.

Đây là baseline/định hướng đã từng cân nhắc, không tự kết luận chúng đã được triển khai hoàn chỉnh. Hãy kiểm tra model thực tế đang được sử dụng tại runtime.

## 3.3. Local-first requirement

Ưu tiên:
- Local LLM.
- Local embeddings khi khả thi.
- Local vector database.
- Local document processing.
- Local evaluation.
- Reproducible pipeline.

Chỉ đề xuất external API khi có lý do rõ ràng và phân tích:
- Chi phí.
- Quyền riêng tư.
- Độ tin cậy.
- Dependency.
- Phương án thay thế local.

Không tự kết nối bất kỳ dịch vụ cloud nào.

---

# PART 4. CURRENT PROJECT STATUS – WHAT HAS BEEN DONE

Các thông tin dưới đây là trạng thái đã ghi nhận trong quá trình làm việc. Hãy xác minh lại với repository trước khi kết luận trạng thái mới nhất.

## 4.1. Core project architecture

Đã định hình định hướng:
- Multi-Agent Healthcare Assistant.
- Commander Agent.
- Python Orchestrator.
- Specialized Agents.
- Medical RAG.
- Validation/Safety.
- Response aggregation.
- Vietnamese final response.

Một số thành phần đã có code, một số đang phát triển. Không được đánh đồng kiến trúc mục tiêu với kiến trúc đã hoàn thiện.

## 4.2. Symptom Agent

Đã triển khai:
- SymptomAgent.
- SymptomMention.
- SymptomExtractionOutput.
- Input validation.
- Pydantic output validation.
- Source span validation.
- Optional attribute sanitization.
- Present-carrier span resolution.
- Duplicate mention canonicalization.
- Case-only reported_text alignment.
- Integration với Orchestrator.
- Unit tests.
- CADECv2 evaluation path sử dụng chính `SymptomAgent.execute()`.

Scope đã thống nhất:

Symptom Agent ghi nhận:
- Symptoms.
- Observable signs.
- Functional changes.
- Psychological experiences được báo cáo rõ ràng.
- Experiences được kể sau khi sử dụng medication.

Symptom Agent KHÔNG:
- Chẩn đoán bệnh.
- Tự xác định ADR.
- Suy luận quan hệ nguyên nhân thuốc – triệu chứng.
- Đưa ra điều trị.

### Duplicate canonicalization

Trước đây schema có uniqueness validator từ chối các mention có cùng fingerprint.

Đã gỡ validator này và chuyển xử lý duplicate vào SymptomAgent để agent có thể sử dụng source text khi xử lý.

Các test đã kiểm tra:
- Giữ cùng một reported_text xuất hiện tại nhiều vị trí nguồn.
- Loại bản sao vượt số lần xuất hiện.
- Giữ shared span có các normalized names khác nhau.
- Bảo toàn conflicting polarity thay vì tùy ý chọn một polarity.
- Không chấp nhận partial-word source span.

Unit tests và full pytest suite đã pass sau thay đổi.

Trong regression 12 tài liệu trước đó, không còn lỗi `Duplicate source spans are not allowed`. Tuy vậy, một số tài liệu tiếp tục lỗi source span.

Không được tuyên bố duplicate canonicalization đã giải quyết triệt để mọi vấn đề chất lượng extraction.

### Source span alignment

Đã bổ sung xử lý case-only alignment:

- Khi model chỉ khác chữ hoa/thường, hệ thống tìm đoạn liên tục tương ứng trong source.
- `reported_text` được thay bằng đúng chuỗi nguyên văn của source.
- Không cho phép paraphrase.
- Không cho phép nối các đoạn không liên tục.
- Không fuzzy-match để biến câu model tự viết thành source evidence.

Đã chạy nhóm 5 tài liệu:
- CYMBALTA-CYMBALTA.2044
- NEXIUM-NEXIUM.535
- CYMBALTA-CYMBALTA.798
- CYMBALTA-CYMBALTA.1757
- NEXIUM-NEXIUM.557

Ở lần chạy PR3:
- 4/5 tài liệu có status `ok`.
- NEXIUM.557 vẫn có source mismatch.
- Không có infrastructure error.

Case-only alignment đã được kiểm tra, nhưng không đồng nghĩa PR3 đã giải quyết được toàn bộ mọi loại source mismatch.

## 4.3. CADECv2 evaluation

Dataset:
- CADECv2.
- Dev split: 354 documents.
- Test split: 709 documents.
- Train split: 2485 documents.

Dataset được dùng để đánh giá extraction dựa trên exact `reported_text`.

Production evaluation đi qua:

`SymptomAgent.execute()`

Gold target labels:
- Symptom.
- ADR.

ADR được coi là reported health manifestation trong benchmark này, không có nghĩa Symptom Agent thực hiện causal ADR classification.

Các giới hạn quan trọng:
- CADECv2 không có Gold polarity cho SymptomAgent.
- Không có Gold onset/duration/severity/body-site.
- Annotation có thể thiếu hoặc không bao phủ tất cả trải nghiệm người dùng kể.
- Một số repeated surface spans chưa thể xác định duy nhất occurrence vì output không chứa source offsets.
- Strict exact-span metrics không đại diện đầy đủ cho chất lượng lâm sàng.

Một baseline production evaluation trước đó trên toàn bộ 354 Dev documents:

- Gold = 2342.
- TP = 797.
- FP = 937.
- FN = 1545.
- Precision ≈ 0.4596.
- Recall ≈ 0.3403.
- F1 ≈ 0.3911.
- Model output errors = 85.
- Infrastructure/input/agent execution errors = 0.
- 70 unresolved spans.

Đây là baseline cũ, cần kiểm tra lại nếu evaluator hoặc prompt đã thay đổi.

## 4.4. Recent prompt refactoring – PR4

Prompt hiện hành:

`prompts/symptom_extraction_system.md`

Đã được ghi đè trực tiếp, không tạo prompt production song song.

Độ dài:
- Trước chỉnh sửa: khoảng 895 dòng.
- Sau chỉnh sửa: 350 dòng.

Đã tái cấu trúc:
- Product/agent scope.
- Manifestation extraction.
- Distinct manifestation splitting.
- Repeated descriptions vs separate events.
- Normalized name.
- Exact `reported_text`.
- Polarity/modality.
- Optional attributes.
- Extraction status.
- Follow-up questions.
- Security boundary.
- Final consistency check.
- Output contract.

Sau khi thay prompt:
- `pytest -q tests/unit/test_symptom_agent.py`: pass.
- `pytest -q`: pass.

Tuy nhiên, prompt chưa được chứng minh cải thiện đáng tin cậy trên benchmark.

### PR3 vs PR4 – cùng một nhóm 5 tài liệu

Cấu hình giống nhau:
- qwen3:8b.
- temperature 0.
- num_ctx 16384.
- num_predict 2048.
- Production SymptomAgent.

PR3 (prompt trước refactoring):
- TP = 13.
- FP = 31.
- FN = 19.
- Precision = 0.2955.
- Recall = 0.4062.
- F1 = 0.3421.
- Model output errors = 1.

PR4 (prompt mới):
- TP = 13.
- FP = 24.
- FN = 19.
- Precision = 0.3514.
- Recall = 0.4062.
- F1 = 0.3768.
- Model output errors = 3.

Interpretation:
- F1 tăng 0.0347.
- TP không tăng.
- Recall không tăng.
- FP giảm.
- Output errors tăng từ 1 lên 3.

Do đó không được kết luận PR4 thành công chỉ dựa trên F1 tăng. FP giảm một phần vì các output lỗi không được đưa vào metric scoring.

Các lỗi PR4 mới nhất:
1. NEXIUM-NEXIUM.535:
   - Model trả về `"I realized that it's this Nexium I've been taking for about a week and a half"`.
   - Đây là medication/context statement, không phải manifestation.
   - Source có newline giữa các từ và model có thể đã chuẩn hóa whitespace; cần kiểm tra đúng nguyên nhân.
2. CYMBALTA-CYMBALTA.798:
   - Model trả về `"It took away my anxiety"`.
   - Source là `"It took away my pain and anxiety."`.
   - Model bỏ các từ ở giữa, nên không phải contiguous source span.
3. NEXIUM-NEXIUM.557:
   - Source: `"I began to feel so bad"`.
   - Model gần nhất: `"feeling so bad"`.
   - Đây là biến đổi từ, strict source validator từ chối đúng.

Các vấn đề extraction trong output PR4:
- NEXIUM.535: gộp các manifestation khác nhau thành cùng một broad span.
- CYMBALTA.798: gộp nhiều trạng thái tâm lý thành nhãn tổng quát `withdrawal symptoms`.
- CYMBALTA.1757: span tổng hợp chồng lấn với span thành phần.
- CYMBALTA.1757: một span `"One night I thought that I shit myself"` bị gắn normalized name `"feeling like I was about to pass out"` – sai lệch ngữ nghĩa nghiêm trọng.
- CYMBALTA.2044: 16 predictions nhưng Gold rỗng. Không được tự động coi cả 16 là hallucination vì source thực sự chứa nhiều trải nghiệm được kể; cần kiểm tra annotation và scope.

Hiện chưa có cơ sở để tuyên bố prompt mới tốt hơn về evidence fidelity hoặc clinical extraction quality.

---

# PART 5. OTHER PROJECT COMPONENTS

Các file sau từng xuất hiện trong repository hoặc Git status dưới dạng modified/untracked. Bạn cần kiểm tra trạng thái thật, không giả định chúng đã hoàn thiện:

- `src/ai_healthcare/agents/medical_rag.py`
- `src/ai_healthcare/agents/symptom.py`
- `src/ai_healthcare/agents/medication.py`
- `src/ai_healthcare/agents/psychology_support.py`
- `src/ai_healthcare/agents/commander.py`
- `src/ai_healthcare/orchestration/`
- `src/ai_healthcare/schemas/`
- `src/ai_healthcare/services/`
- `frontend/app.py`
- `prompts/`
- `training/`
- `scripts/`
- `tests/`

Medication và Psychology Support từng có các file code/test mới nhưng không nên mặc định đã tích hợp thành công end-to-end.

Có các artifact và báo cáo evaluation nằm trong `reports/`. Phải phân biệt output báo cáo với implementation production.

Một số file khác đã từng có thay đổi:
- README.md.
- pyproject.toml.
- conversation schema.
- conversation_service.py.
- runtime.py.
- Commander prompt.
- CADECv2 evaluator.
- Medication/psychology prompts và data store.

Bạn phải đọc actual code trước khi xác nhận chức năng.

---

# PART 6. DATASETS, KNOWLEDGE AND FINE-TUNING

Một định hướng đã thống nhất là tận dụng dữ liệu có sẵn thay vì tự tạo hàng loạt testcase hẹp.

Các dataset đã được đề cập để nghiên cứu:

### Medical QA / Evidence
- PubMedQA.
- MedQuAD.
- MedMCQA.

### Patient–doctor conversations
- HealthCareMagic.
- iCliniq.
- MedDialog.

### Chinese medical datasets
- Huatuo-26M / Huatuo-Lite.
- cMedQA2.
- webMedQA.

### Vietnamese resources
- Vietnamese Medical QA datasets.
- ViMedical_Disease.
- Những nguồn dữ liệu tiếng Việt y tế có thể xác minh khác.

### Symptom extraction
- CADECv2.
- Các bộ dữ liệu clinical/patient-reported symptom extraction khác nếu tìm được nguồn phù hợp.

Các tên trên là danh sách tài nguyên ứng viên, không phải tuyên bố rằng tất cả đã tải, xử lý hoặc tích hợp.

Bạn cần đánh giá:
- Dataset nào phù hợp với từng agent?
- License và quyền sử dụng?
- Ngôn ngữ?
- Annotation quality?
- Task suitability?
- Dữ liệu có leakage với test set không?
- Cần preprocessing/normalization như thế nào?
- Có thể kết hợp English datasets với Vietnamese inputs ra sao?
- Có dataset nào phù hợp để instruction fine-tuning?
- Có dataset nào chỉ phù hợp cho evaluation mà không phù hợp training?

Chiến lược ngôn ngữ cần xem xét:
- English datasets để bootstrap.
- Vietnamese datasets để đánh giá và adaptation.
- Translation/translate-all.
- Hybrid multilingual strategy.
- Gold Vietnamese translations cho những evaluation subsets quan trọng.

Không tự động dịch toàn bộ dataset rồi coi bản dịch là Gold chuẩn.

### Fine-tuning

Định hướng:
- LoRA/QLoRA trước.
- Không full fine-tuning khi không có lý do đặc biệt.
- Fine-tune theo từng agent/task nếu có đủ dữ liệu và baseline.
- So sánh trước/sau training.
- Không train chỉ để tăng benchmark score trên tập đã dùng để phát triển prompt.

Bạn cần đánh giá thời điểm phù hợp để fine-tune. Không được mặc định phải fine-tune ngay.

---

# PART 7. YOUR TASK – REVIEW THE ENTIRE PROJECT

Tôi muốn bạn thực hiện một cuộc review tổng thể và đưa ra lộ trình tiếp theo.

Đây không phải yêu cầu viết code ngay.

## Phase A – Repository audit

Đầu tiên, hãy kiểm tra trạng thái thực tế của repository.

Bắt buộc kiểm tra:

1. `git branch --show-current`.
2. `git status --short`.
3. `git log -5 --oneline`.
4. Cây thư mục dự án.
5. `pyproject.toml`.
6. README và tài liệu architecture/scope/progress hiện có.
7. Các agent.
8. Orchestrator, registry và runtime.
9. Schemas/contracts.
10. RAG ingestion/retrieval/generation.
11. Medication data store.
12. Psychology Support integration.
13. Frontend và backend/service layer.
14. Prompt files.
15. Evaluation scripts.
16. Unit/integration tests.
17. Training assets và datasets hiện có.

Không chỉ nhìn tên file. Phải đọc implementation.

Tạo bảng trạng thái:

| Module | Existing | Partial | Missing | Evidence |
|---|---|---|---|---|
| Commander | | | | |
| Orchestrator | | | | |
| Medical RAG | | | | |
| Symptom Agent | | | | |
| Medication Agent | | | | |
| Psychology Agent | | | | |
| Safety | | | | |
| Memory/Patient Context | | | | |
| Frontend | | | | |
| Backend/API | | | | |
| Evaluation | | | | |
| Fine-tuning | | | | |

Chỉ đánh dấu Existing khi có implementation thực sự.

## Phase B – Product gap analysis against Ant Afu

Phân tích mục tiêu sản phẩm theo từng capability:

| Product capability | Desired behavior | Existing implementation | Gap | Priority |
|---|---|---|---|---|
| Health Q&A | | | | |
| Symptom understanding | | | | |
| Health companion | | | | |
| Patient context/memory | | | | |
| Medication information | | | | |
| Psychology support | | | | |
| Medical evidence/citations | | | | |
| Safety | | | | |
| Health tracking | | | | |
| Frontend experience | | | | |

Không sao chép mọi tính năng Ant Afu một cách máy móc.

Hãy đề xuất một MVP có phạm vi phù hợp với một dự án sinh viên, phần cứng cá nhân và ngân sách hạn chế, nhưng vẫn bảo toàn định hướng Multi-Agent.

## Phase C – Architecture review

Đánh giá các vấn đề:

1. Commander có phân rã và điều phối task đúng vai trò không?
2. Python Orchestrator có thực sự độc lập với từng agent không?
3. Agent có contract ổn định không?
4. Agent nào đang có trách nhiệm chồng lấn?
5. Có cần một Patient Context/Memory layer chuyên biệt không?
6. Medical RAG có đủ tốt để làm evidence backbone không?
7. Medication Agent có dữ liệu thực và cách tra cứu đáng tin cậy không?
8. Psychology Agent có safety boundaries đầy đủ không?
9. Có một lớp validation đầu ra thống nhất không?
10. Response aggregation có giải quyết được kết quả mâu thuẫn giữa agents không?
11. Có observability, structured logs và reproducible evaluation không?
12. Frontend có đang phụ thuộc trực tiếp vào business logic không?

Đề xuất architecture target nhưng phải phân biệt:
- Kiến trúc hiện tại.
- Kiến trúc cần điều chỉnh.
- Thành phần mới thực sự cần thiết.
- Những thứ chưa nên triển khai.

Không đề xuất microservices hoặc distributed system nếu một modular monolith là đủ cho MVP.

## Phase D – Evaluation strategy

Thiết kế hệ thống đánh giá riêng cho từng agent và toàn hệ thống.

### Symptom Agent
Đánh giá:
- Precision/Recall/F1.
- Exact source span.
- Evidence fidelity.
- Manifestation splitting.
- Negation/polarity.
- Modality.
- Duplicate behavior.
- Unsupported inference.
- Vietnamese/English performance.

Không dùng một F1 đơn lẻ để tuyên bố agent đạt chất lượng lâm sàng.

### Medical RAG
Đánh giá:
- Retrieval Recall@K.
- Precision@K.
- MRR/nDCG khi phù hợp.
- Citation correctness.
- Evidence support.
- Answer faithfulness.
- Unsupported claims.
- Abstention behavior.

### Medication Agent
Đánh giá:
- Entity resolution.
- Drug-name/ingredient matching.
- Data provenance.
- Retrieval correctness.
- Unsupported medication claims.
- Safety boundaries.

### Psychology Support Agent
Đánh giá:
- Scope adherence.
- Empathy/response quality.
- Unsupported diagnosis.
- Safety escalation.
- Crisis-handling policy.

### Commander & Orchestrator
Đánh giá:
- Intent classification.
- Task decomposition.
- Routing accuracy.
- Unnecessary agent invocation.
- Missing agent invocation.
- Error handling.
- Conflict resolution.

### End-to-end
Đánh giá:
- Task completion.
- Evidence-grounded response.
- Context consistency.
- Safety.
- Latency.
- Resource usage.

Đề xuất các train/dev/test splits phù hợp. Tránh data leakage. Giữ test set độc lập và không lấy dữ liệu test làm prompt example.

## Phase E – Fine-tuning roadmap

Đánh giá:
- Model nào hiện đang phù hợp?
- Model nào có thể dùng chung backend?
- Có nên dùng model chuyên biệt cho từng agent?
- Dữ liệu nào thực sự đủ điều kiện fine-tune?
- Khi nào dùng LoRA/QLoRA?
- Khi nào chỉ cần prompt engineering?
- Khi nào cần RAG thay vì training?
- Phần cứng có đáp ứng không?
- Chi phí storage, VRAM và training time?

Hãy đưa ra tiêu chí rõ ràng để bắt đầu và không bắt đầu Fine-tuning.

---

# PART 8. BUILD A PRIORITIZED ROADMAP

Đây là đầu ra quan trọng nhất tôi muốn nhận từ bạn.

Hãy đưa ra roadmap thực tế theo các phase, thứ tự phụ thuộc và acceptance criteria.

Tham khảo các nhóm công việc dưới đây, nhưng bạn có quyền thay đổi thứ tự nếu audit chứng minh điều đó hợp lý.

### Phase 0 – Stabilize foundation
- Audit repository.
- Xác nhận architecture và contracts.
- Tách PR/phạm vi công việc.
- Bảo đảm test và evaluation reproducible.
- Xác định các thành phần đang hoạt động thực sự.

### Phase 1 – Working Multi-Agent MVP
- Commander.
- Orchestrator.
- Agent registry.
- Specialized agent routing.
- Validation.
- Response aggregation.
- End-to-end workflow.

### Phase 2 – Medical RAG foundation
- Dataset/document selection.
- Ingestion.
- Cleaning.
- Chunking.
- Embedding.
- Retrieval.
- Reranking nếu cần.
- Citation.
- Evaluation.

### Phase 3 – Patient context and Symptom Agent
- Symptom extraction.
- Patient context.
- Conversation history.
- Timeline of reported manifestations.
- Evidence/source tracking.
- Temporal state.
- Safety boundaries.

### Phase 4 – Medication and Psychology Agents
- Medication datasets.
- Medication information retrieval.
- Medication entity resolution.
- Psychology support flow.
- Safety policies.
- Integration with Commander and Orchestrator.

### Phase 5 – Evaluation and Vietnamese adaptation
- English evaluation baselines.
- Vietnamese evaluation subsets.
- Translation/hybrid strategy.
- Human review/annotation workflow.
- Independent test sets.

### Phase 6 – Fine-tuning
- Dataset preparation.
- LoRA/QLoRA.
- Training.
- Evaluation.
- Model comparison.
- Rollback strategy.

### Phase 7 – Product integration
- Backend/API.
- Frontend.
- Persistent user context.
- Health companion experience.
- User-facing evidence.
- Error handling.
- Privacy and security.

Không bắt buộc giữ đúng thứ tự này. Bạn phải kiểm tra dependency và đề xuất thứ tự thực tế.

Với từng phase, cung cấp:

| Field | Required details |
|---|---|
| Objective | Mục tiêu |
| Current status | Đã có gì |
| Missing work | Còn thiếu gì |
| Dependencies | Phụ thuộc |
| Files/modules | Những file dự kiến liên quan |
| Tasks | Công việc cụ thể |
| Tests | Test cần xây dựng |
| Evaluation | Cách đánh giá |
| Acceptance criteria | Điều kiện hoàn thành |
| Risks | Rủi ro |
| Priority | P0/P1/P2 |

Hãy chia roadmap theo:
- Immediate next step.
- Short term.
- Medium term.
- Long term.

Đừng lập lịch theo số ngày thiếu căn cứ. Ưu tiên dependency và độ quan trọng.

---

# PART 9. WORKING RULES – CÁCH LÀM VIỆC

Tôi có kinh nghiệm làm việc trực tiếp trên VS Code, PowerShell và Git. Tôi muốn hướng dẫn thực tế, có thể thực hiện và kiểm chứng.

Các nguyên tắc bắt buộc:

## 9.1. Truthfulness

- Không bịa trạng thái implementation.
- Không tự suy luận rằng một module đã hoàn thành chỉ vì file tồn tại.
- Phân biệt confirmed facts, assumptions và recommendations.
- Mọi nhận định quan trọng về code phải có file path và line references khi có thể.
- Nếu chưa kiểm tra, nói rõ chưa kiểm tra.
- Không đưa ra novelty claims chưa được xác minh.
- Không khẳng định một agent an toàn hoặc đạt chuẩn y tế khi chưa có đánh giá phù hợp.

## 9.2. Protect the repository

Repository hiện có nhiều thay đổi local chưa được commit.

Không được tự ý:
- `git reset --hard`.
- `git clean`.
- Xóa báo cáo.
- Xóa datasets.
- Xóa training artifacts.
- Revert thay đổi không thuộc phạm vi.
- `git add .`.
- Commit hoặc push.
- Ghi đè file nếu chưa có yêu cầu rõ ràng.

Đặc biệt:
`prompts/symptom_extraction_system.md` đã được chỉnh sửa và ghi đè trực tiếp gần đây. Không được khôi phục prompt cũ.

Trước khi đề xuất thay đổi, kiểm tra `git status --short` và `git diff`.

## 9.3. No uncontrolled code changes

**Trong giai đoạn đầu, bạn chỉ được audit và đề xuất roadmap. Không sửa file.**

Không tự:
- Viết lại kiến trúc.
- Refactor nhiều module.
- Thêm dependency.
- Chạy inference trên toàn bộ benchmark.
- Cài model mới.
- Gọi cloud API.
- Thực hiện fine-tuning.
- Tạo migration.
- Chỉnh prompt production.

Sau khi đưa ra roadmap, chờ tôi review và thống nhất task tiếp theo.

Khi triển khai về sau:
1. Xác định objective.
2. Kiểm tra trạng thái hiện tại.
3. Xác định root cause.
4. Review các thành phần phụ thuộc.
5. Đề xuất một phạm vi thay đổi nhỏ, đầy đủ.
6. Thiết kế regression tests.
7. Chỉ sửa sau khi thống nhất.
8. Chạy test.
9. Đánh giá kết quả.
10. Cập nhật documentation và progress.

Không lặp đi lặp lại vòng:
`run → error → thêm một rule → run → error → sửa tiếp`.

## 9.4. Keep architecture coherent

Mọi đề xuất cần giải thích:
- Tại sao phải làm?
- Vấn đề hiện tại là gì?
- Có thể tái sử dụng code không?
- Ảnh hưởng đến agent khác ra sao?
- Có ảnh hưởng tới schema hoặc API không?
- Test nào chứng minh thay đổi đúng?
- Có cách đơn giản hơn không?

Ưu tiên thay đổi nhỏ nhưng giải quyết đúng root cause.

## 9.5. Communication

Tôi muốn:
- Phản biện thẳng thắn.
- Chỉ ra assumption và điểm yếu trong kiến trúc.
- Không đồng ý chỉ để làm hài lòng tôi.
- Không đưa ra lời khuyên chung chung.
- Hướng dẫn cụ thể bằng file path và lệnh PowerShell khi triển khai.
- Không hỏi lại thông tin đã có trong repository hoặc trong tài liệu bàn giao.
- Không hỏi quá nhiều câu cùng lúc.
- Không đợi tôi xác nhận từng chi tiết nhỏ nếu đã có đủ thông tin để audit.

Tôi muốn một dự án có nền tảng thực chất để làm báo cáo học thuật và phát triển thành project cá nhân, không chỉ là một demo có vẻ phức tạp.

---

# PART 10. REQUIRED FINAL DELIVERABLES

Sau khi audit, hãy tạo một báo cáo trong câu trả lời gồm các phần:

## A. Executive Summary
- Dự án hiện đang ở giai đoạn nào?
- Mục tiêu Ant Afu đang được hiện thực hóa đến đâu?
- Khoảng cách lớn nhất là gì?
- Ba ưu tiên quan trọng nhất.

## B. Verified Repository Status
Bảng từng module:
- Existing.
- Partial.
- Missing.
- Evidence (file path/line).

## C. Current Architecture
- Sơ đồ kiến trúc hiện tại.
- Data flow.
- Agent interactions.
- Những chỗ coupling hoặc contract chưa ổn.
- Những chỗ kiến trúc mục tiêu khác implementation.

## D. Product Gap vs Ant Afu
Những capability có thể đưa vào MVP và những tính năng để phase sau.

## E. Technical Debt and Risks
Ưu tiên theo severity:
- Critical.
- High.
- Medium.
- Low.

## F. Recommended Target Architecture
Sơ đồ kiến trúc mục tiêu.
Giải thích vai trò từng module.
Không thêm thành phần không cần thiết.

## G. Roadmap
Các phase, dependencies, priority, tasks, tests và acceptance criteria.

## H. Immediate Next PR
Chọn đúng một công việc nên làm tiếp theo.
Nêu:
- Lý do chọn.
- Files liên quan.
- Scope.
- Những gì không được chạm vào.
- Regression tests.
- Definition of Done.

## I. Project Milestones
Đưa ra các mốc đủ rõ để xác định:
- Multi-Agent MVP complete.
- Medical RAG complete.
- Specialist agents integrated.
- End-to-end prototype complete.
- Fine-tuning readiness.
- Product MVP complete.

Phân biệt project milestone với clinical validation hoặc regulatory certification.

---

# FINAL INSTRUCTION

Hãy bắt đầu bằng việc audit repository thực tế trong workspace hiện tại.

Không viết code ở lượt đầu.

Không chỉnh sửa bất kỳ file nào.

Không chạy inference tốn tài nguyên.

Tôi muốn bạn cung cấp một đánh giá độc lập, thực tế và có chiều sâu, sau đó đề xuất roadmap tốt nhất để đưa project từ trạng thái hiện tại đến một **Multi-Agent AI Healthcare Assistant lấy Ant Afu làm hình mẫu**.

Đừng chỉ liệt kê công nghệ. Hãy đưa ra thứ tự xây dựng, lý do, dependency và tiêu chí nghiệm thu.

Nếu phát hiện định hướng hiện tại có vấn đề, hãy phản biện và đề xuất phương án tốt hơn, nhưng phải giải thích bằng bằng chứng từ repository.

**Your first deliverable is the repository audit and the recommended project roadmap. Wait for my review before making any code changes.**