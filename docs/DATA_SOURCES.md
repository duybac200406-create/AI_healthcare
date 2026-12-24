# Nguồn dữ liệu (DATA_SOURCES)

Thư mục `data/local/` (~20 GB) và `data/external/` bị `.gitignore` loại, nên không có trong git. File này ghi lại **mọi nguồn đã tải**, để sau khi clone có thể tải lại hoặc dựng lại. Chỉ dùng dữ liệu công khai/tổng hợp, không có dữ liệu bệnh nhân thật.

Ghi chú về độ tin cậy: link trong các mục 1–2 lấy trực tiếp từ manifest trong git (`data/manifests/*.json`, có `source_url` từng tài liệu). Link ở mục 3–5 là trang gốc của dataset/model; phiên bản đã dùng ghi theo repo (tên file, revision), phần nào repo không ghi lại thì đánh dấu *(cần kiểm tra lại)*.

## 1. Kho tri thức y khoa (Qdrant) — corpus văn bản

| Nguồn | Số tài liệu | Cách lấy lại |
|---|---|---|
| MedlinePlus Health Topics (NLM) | 982 chủ đề | Pattern `https://medlineplus.gov/<slug>.html`; danh sách đầy đủ ở `data/manifests/medlineplus_full_v1.json`. Bộ XML: `mplus_topics_compressed_2026-12-01.zip` từ https://medlineplus.gov/xml.html. Script: `scripts/build_medlineplus_full_corpus.py` (dùng thêm https://wsearch.nlm.nih.gov/ws/query) |
| MedQuAD (NIDDK, NHLBI) | 124 QA | https://github.com/abachaa/MedQuAD — script `scripts/capture_medquad_subset.py` |
| Self-care NIH/CDC/NEI/NIDCD/FDA | 12 + 6 + 55 | Danh sách bên dưới; script `scripts/build_selfcare_corpus.py` |
| Tâm lý (NIMH, VA PTSD, WHO, MedlinePlus...) | 43 + 18 + 9 | Danh sách bên dưới; script `scripts/build_psychology_corpus.py`, `build_psychology_corpus_v2.py` |

Collection mặc định: `medical_knowledge_bge_m3_niddk_nhlbi_medlineplus_selfcare_v3` (xem `data/manifests/index_builds/*.provenance.json`). Dựng lại: tải corpus → `scripts/index_knowledge_corpus.py` (cần Ollama `bge-m3` + Qdrant).

## 2. Danh sách URL trang web đã tải

### Self-care v1 (12)

- https://www.niddk.nih.gov/health-information/digestive-diseases/acid-reflux-ger-gerd-adults/treatment
- https://www.niddk.nih.gov/health-information/digestive-diseases/acid-reflux-ger-gerd-adults/eating-diet-nutrition
- https://www.niddk.nih.gov/health-information/digestive-diseases/indigestion-dyspepsia/treatment
- https://www.niddk.nih.gov/health-information/digestive-diseases/constipation/treatment
- https://www.niddk.nih.gov/health-information/digestive-diseases/diarrhea/treatment
- https://www.niddk.nih.gov/health-information/digestive-diseases/gas-digestive-tract/treatment
- https://www.niddk.nih.gov/health-information/digestive-diseases/hemorrhoids/treatment
- https://www.niams.nih.gov/health-topics/back-pain/diagnosis-treatment-and-steps-to-take
- https://www.niams.nih.gov/health-topics/sprains-and-strains
- https://www.niams.nih.gov/health-topics/acne/diagnosis-treatment-and-steps-to-take
- https://www.nei.nih.gov/learn-about-eye-health/eye-conditions-and-diseases/dry-eye
- https://www.nidcd.nih.gov/health/balance-disorders

### Self-care v2 (bổ sung) (6)

- https://www.cdc.gov/common-cold/treatment/index.html
- https://www.cdc.gov/sore-throat/about/index.html
- https://www.cdc.gov/sinus-infection/about/index.html
- https://www.cdc.gov/conjunctivitis/treatment/index.html
- https://www.cdc.gov/skin-cancer/prevention/sunburn.html
- https://wwwnc.cdc.gov/travel/page/sun-exposure

### Self-care v3 (bổ sung) (55)

- https://www.cdc.gov/dengue/about/index.html
- https://www.cdc.gov/dengue/transmission/index.html
- https://www.cdc.gov/dengue/prevention/index.html
- https://www.cdc.gov/dengue/treatment/index.html
- https://www.cdc.gov/hand-foot-mouth/about/index.html
- https://www.cdc.gov/tb/about/index.html
- https://www.cdc.gov/tb/causes/index.html
- https://www.cdc.gov/tb/treatment/index.html
- https://www.cdc.gov/flu/about/index.html
- https://www.cdc.gov/flu/spread/index.html
- https://www.cdc.gov/flu/prevention/index.html
- https://www.cdc.gov/flu/treatment/index.html
- https://www.cdc.gov/common-cold/about/index.html
- https://www.cdc.gov/covid/about/index.html
- https://www.cdc.gov/rsv/about/index.html
- https://www.cdc.gov/pertussis/about/index.html
- https://www.cdc.gov/measles/about/index.html
- https://www.cdc.gov/chickenpox/about/index.html
- https://www.cdc.gov/japanese-encephalitis/about/index.html
- https://www.cdc.gov/ear-infection/about/index.html
- https://www.cdc.gov/acute-bronchitis/about/index.html
- https://www.cdc.gov/hepatitis-a/about/index.html
- https://www.cdc.gov/hepatitis-a/prevention/index.html
- https://www.cdc.gov/hepatitis-b/about/index.html
- https://www.cdc.gov/hepatitis-b/prevention/index.html
- https://www.cdc.gov/hepatitis-c/about/index.html
- https://www.cdc.gov/norovirus/about/index.html
- https://www.cdc.gov/norovirus/prevention/index.html
- https://www.cdc.gov/rotavirus/about/index.html
- https://www.cdc.gov/salmonella/about/index.html
- https://www.cdc.gov/cholera/about/index.html
- https://www.cdc.gov/typhoid-fever/about/index.html
- https://www.cdc.gov/food-safety/signs-symptoms/index.html
- https://www.cdc.gov/food-safety/prevention/index.html
- https://www.cdc.gov/clean-hands/about/index.html
- https://www.cdc.gov/conjunctivitis/about/index.html
- https://www.cdc.gov/conjunctivitis/causes/index.html
- https://www.cdc.gov/conjunctivitis/prevention/index.html
- https://www.cdc.gov/scabies/about/index.html
- https://www.cdc.gov/scabies/treatment/index.html
- https://www.cdc.gov/ringworm/about/index.html
- https://www.cdc.gov/ringworm/treatment/index.html
- https://www.cdc.gov/group-a-strep/about/impetigo.html
- https://www.cdc.gov/uti/about/index.html
- https://www.cdc.gov/high-blood-pressure/about/index.html
- https://www.cdc.gov/high-blood-pressure/prevention/index.html
- https://www.cdc.gov/high-blood-pressure/living-with/index.html
- https://www.cdc.gov/diabetes/living-with/index.html
- https://www.cdc.gov/diabetes/living-with/managing-sick-days.html
- https://www.cdc.gov/diabetes/treatment/index.html
- https://www.nei.nih.gov/eye-health-information/eye-conditions-and-diseases/pink-eye
- https://www.nidcd.nih.gov/health/ear-infections-children
- https://www.nidcd.nih.gov/health/tinnitus
- https://www.fda.gov/consumers/consumer-updates/should-you-give-kids-medicine-coughs-and-colds
- https://www.fda.gov/consumers/consumer-updates/dont-overuse-acetaminophen

### Tâm lý v1 (43)

- https://www.nimh.nih.gov/health/topics/caring-for-your-mental-health
- https://www.nimh.nih.gov/health/publications/so-stressed-out-fact-sheet
- https://www.nimh.nih.gov/health/topics/depression
- https://www.nimh.nih.gov/health/topics/anxiety-disorders
- https://www.nimh.nih.gov/health/publications/generalized-anxiety-disorder-gad
- https://www.nimh.nih.gov/health/publications/panic-disorder-when-fear-overwhelms
- https://www.nimh.nih.gov/health/publications/social-anxiety-disorder-more-than-just-shyness
- https://www.nimh.nih.gov/health/topics/post-traumatic-stress-disorder-ptsd
- https://www.nimh.nih.gov/health/topics/coping-with-traumatic-events
- https://www.nimh.nih.gov/health/publications/my-mental-health-do-i-need-help
- https://www.nimh.nih.gov/health/publications/perinatal-depression
- https://www.nimh.nih.gov/health/publications/teen-depression
- https://www.nimh.nih.gov/health/publications/depression-in-women
- https://www.nimh.nih.gov/health/publications/chronic-illness-mental-health
- https://www.nimh.nih.gov/health/topics/obsessive-compulsive-disorder-ocd
- https://www.ptsd.va.gov/gethelp/coping_stress_reactions.asp
- https://www.ptsd.va.gov/gethelp/negative_coping.asp
- https://www.ptsd.va.gov/understand/related/anger.asp
- https://www.ptsd.va.gov/understand/related/sleep_problems.asp
- https://www.ptsd.va.gov/understand/related/depression_trauma.asp
- https://www.ptsd.va.gov/understand/isitptsd/common_reactions.asp
- https://www.ptsd.va.gov/family/how_help.asp
- https://iris.who.int/handle/10665/331901
- https://medlineplus.gov/anxiety.html
- https://medlineplus.gov/bereavement.html
- https://medlineplus.gov/bipolardisorder.html
- https://medlineplus.gov/childmentalhealth.html
- https://medlineplus.gov/copingwithchronicillness.html
- https://medlineplus.gov/copingwithdisasters.html
- https://medlineplus.gov/eatingdisorders.html
- https://medlineplus.gov/healthysleep.html
- https://medlineplus.gov/howtoimprovementalhealth.html
- https://medlineplus.gov/insomnia.html
- https://medlineplus.gov/mentaldisorders.html
- https://medlineplus.gov/mentalhealth.html
- https://medlineplus.gov/olderadultmentalhealth.html
- https://medlineplus.gov/panicdisorder.html
- https://medlineplus.gov/postpartumdepression.html
- https://medlineplus.gov/posttraumaticstressdisorder.html
- https://medlineplus.gov/sleepdisorders.html
- https://medlineplus.gov/stress.html
- https://medlineplus.gov/teendepression.html
- https://medlineplus.gov/teenmentalhealth.html

### Tâm lý v2 (18)

- https://medlineplus.gov/alcohol.html
- https://medlineplus.gov/alcoholusedisorderaud.html
- https://medlineplus.gov/bullyingandcyberbullying.html
- https://medlineplus.gov/caregiverhealth.html
- https://medlineplus.gov/caregivers.html
- https://medlineplus.gov/childbehaviordisorders.html
- https://medlineplus.gov/compulsivegambling.html
- https://medlineplus.gov/familyissues.html
- https://medlineplus.gov/mooddisorders.html
- https://medlineplus.gov/parenting.html
- https://medlineplus.gov/phobias.html
- https://medlineplus.gov/seasonalaffectivedisorder.html
- https://medlineplus.gov/teendevelopment.html
- https://medlineplus.gov/teenviolence.html
- https://medlineplus.gov/childabuse.html
- https://medlineplus.gov/alzheimerscaregivers.html
- https://medlineplus.gov/cancerlivingwithcancer.html
- https://medlineplus.gov/personalitydisorders.html

### Tâm lý v2 additions (hotline VN: `data/external/psychology_v2_additions/hotlines_vn.json`, đã tách riêng) (9)

- https://medlineplus.gov/intimatepartnerviolence.html
- https://womenshealth.gov/relationships-and-safety/domestic-violence/leaving-abusive-relationship
- https://womenshealth.gov/relationships-and-safety/domestic-violence/effects-domestic-violence-children
- https://www.who.int/news-room/fact-sheets/detail/violence-against-women
- https://datafiles.chinhphu.vn/cpp/files/vbpq/2023/4/luat13.pdf
- https://www.nia.nih.gov/health/loneliness-and-social-isolation/loneliness-and-social-isolation-tips-staying-connected
- https://www.who.int/news-room/questions-and-answers/item/social-connection
- https://www.gov.uk/government/publications/coping-with-exam-pressure-a-guide-for-students/coping-with-exam-pressure-a-guide-for-students
- https://assets.publishing.service.gov.uk/media/5e45825340f0b677bf6eb3ea/A_review_of_the_literature_concerning_anxiety_for_educational_assessment.pdf

### MedQuAD – NIDDK (digestive) (36)

- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/abdominal-adhesions/Pages/facts.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/celiac-disease/Pages/facts.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/diarrhea/Pages/diarrhea-in-children-facts.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/crohns-disease/Pages/facts.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/cyclic-vomiting-syndrome/Pages/facts.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/diarrhea/Pages/facts.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/diverticular-disease/Pages/facts.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/dumping-syndrome/Pages/facts.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/fecal-incontinence/Pages/facts.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/foodborne-illnesses/Pages/facts.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/gallstones/Pages/facts.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/gas/Pages/facts.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/gastritis/Pages/facts.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/gastroparesis/Pages/facts.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/hemorrhoids/Pages/facts.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/indigestion/Pages/facts.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/inguinal-hernia/Pages/facts.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/intestinal-pseudo-obstruction/Pages/facts.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/ibs-in-children/Pages/facts.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/lactose-intolerance/Pages/facts.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/menetriers-disease/Pages/facts.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/microscopic-colitis/Pages/facts.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/proctitis/Pages/facts.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/short-bowel-syndrome/Pages/facts.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/smoking/Pages/facts.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/ulcerative-colitis/Pages/facts.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/viral-gastroenteritis/Pages/facts.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/crohns-disease/Pages/ez.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/diarrhea/Pages/ez.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/diverticular-disease/Pages/ez.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/gas/Pages/ez.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/hirschsprung-disease/Pages/ez.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/lactose-intolerance/Pages/ez.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/whipple-disease/Pages/facts.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/wilson-disease/Pages/facts.aspx
- http://www.niddk.nih.gov/health-information/health-topics/digestive-diseases/zollinger-ellison-syndrome/Pages/facts.aspx

### MedQuAD – NHLBI (88)

- http://www.nhlbi.nih.gov/health/health-topics/topics/aat
- http://www.nhlbi.nih.gov/health/health-topics/topics/anemia
- http://www.nhlbi.nih.gov/health/health-topics/topics/arm
- http://www.nhlbi.nih.gov/health/health-topics/topics/angina
- http://www.nhlbi.nih.gov/health/health-topics/topics/aps
- http://www.nhlbi.nih.gov/health/health-topics/topics/aplastic
- http://www.nhlbi.nih.gov/health/health-topics/topics/ards
- http://www.nhlbi.nih.gov/health/health-topics/topics/arr
- http://www.nhlbi.nih.gov/health/health-topics/topics/asb
- http://www.nhlbi.nih.gov/health/health-topics/topics/asthma
- http://www.nhlbi.nih.gov/health/health-topics/topics/atherosclerosis
- http://www.nhlbi.nih.gov/health/health-topics/topics/af
- http://www.nhlbi.nih.gov/health/health-topics/topics/broken-heart-syndrome
- http://www.nhlbi.nih.gov/health/health-topics/topics/brn
- http://www.nhlbi.nih.gov/health/health-topics/topics/brnchi
- http://www.nhlbi.nih.gov/health/health-topics/topics/bpd
- http://www.nhlbi.nih.gov/health/health-topics/topics/shock
- http://www.nhlbi.nih.gov/health/health-topics/topics/cm
- http://www.nhlbi.nih.gov/health/health-topics/topics/catd
- http://www.nhlbi.nih.gov/health/health-topics/topics/chld
- http://www.nhlbi.nih.gov/health/health-topics/topics/chd
- http://www.nhlbi.nih.gov/health/health-topics/topics/cad
- http://www.nhlbi.nih.gov/health/health-topics/topics/hd
- http://www.nhlbi.nih.gov/health/health-topics/topics/cmd
- http://www.nhlbi.nih.gov/health/health-topics/topics/cough
- http://www.nhlbi.nih.gov/health/health-topics/topics/cf
- http://www.nhlbi.nih.gov/health/health-topics/topics/dvt
- http://www.nhlbi.nih.gov/health/health-topics/topics/dhd
- http://www.nhlbi.nih.gov/health/health-topics/topics/dic
- http://www.nhlbi.nih.gov/health/health-topics/topics/ekg
- http://www.nhlbi.nih.gov/health/health-topics/topics/endo
- http://www.nhlbi.nih.gov/health/health-topics/topics/fanconi
- http://www.nhlbi.nih.gov/health/health-topics/topics/heartattack
- http://www.nhlbi.nih.gov/health/health-topics/topics/hb
- http://www.nhlbi.nih.gov/health/health-topics/topics/hdw
- http://www.nhlbi.nih.gov/health/health-topics/topics/hf
- http://www.nhlbi.nih.gov/health/health-topics/topics/heartmurmur
- http://www.nhlbi.nih.gov/health/health-topics/topics/hpl
- http://www.nhlbi.nih.gov/health/health-topics/topics/hvd
- http://www.nhlbi.nih.gov/health/health-topics/topics/hemo
- http://www.nhlbi.nih.gov/health/health-topics/topics/ha
- http://www.nhlbi.nih.gov/health/health-topics/topics/hemophilia
- http://www.nhlbi.nih.gov/health/health-topics/topics/hbc
- http://www.nhlbi.nih.gov/health/health-topics/topics/hbp
- http://www.nhlbi.nih.gov/health/health-topics/topics/holes
- http://www.nhlbi.nih.gov/health/health-topics/topics/hp
- http://www.nhlbi.nih.gov/health/health-topics/topics/hyp
- http://www.nhlbi.nih.gov/health/health-topics/topics/idiopathic-pulmonary-fibrosis
- http://www.nhlbi.nih.gov/health/health-topics/topics/itp
- http://www.nhlbi.nih.gov/health/health-topics/topics/inso
- http://www.nhlbi.nih.gov/health-topics/topics/ida
- http://www.nhlbi.nih.gov/health/health-topics/topics/kd
- http://www.nhlbi.nih.gov/health/health-topics/topics/mar
- http://www.nhlbi.nih.gov/health/health-topics/topics/ms
- http://www.nhlbi.nih.gov/health/health-topics/topics/mvp
- http://www.nhlbi.nih.gov/health/health-topics/topics/nar
- http://www.nhlbi.nih.gov/health/health-topics/topics/ohs
- http://www.nhlbi.nih.gov/health/health-topics/topics/obe
- http://www.nhlbi.nih.gov/health/health-topics/topics/oxt
- http://www.nhlbi.nih.gov/health/health-topics/topics/pda
- http://www.nhlbi.nih.gov/health/health-topics/topics/peri
- http://www.nhlbi.nih.gov/health/health-topics/topics/pad
- http://www.nhlbi.nih.gov/health/health-topics/topics/prnanmia
- http://www.nhlbi.nih.gov/health/health-topics/topics/pleurisy
- http://www.nhlbi.nih.gov/health/health-topics/topics/pnu
- http://www.nhlbi.nih.gov/health/health-topics/topics/poly
- http://www.nhlbi.nih.gov/health/health-topics/topics/pcd
- http://www.nhlbi.nih.gov/health/health-topics/topics/pe
- http://www.nhlbi.nih.gov/health/health-topics/topics/pah
- http://www.nhlbi.nih.gov/health/health-topics/topics/rds
- http://www.nhlbi.nih.gov/health/health-topics/topics/rf
- http://www.nhlbi.nih.gov/health/health-topics/topics/rls
- http://www.nhlbi.nih.gov/health/health-topics/topics/rh
- http://www.nhlbi.nih.gov/health/health-topics/topics/sarc
- http://www.nhlbi.nih.gov/health/health-topics/topics/sca
- http://www.nhlbi.nih.gov/health/health-topics/topics/sleepapnea
- http://www.nhlbi.nih.gov/health/health-topics/topics/sdd
- http://www.nhlbi.nih.gov/health/health-topics/topics/smo
- http://www.nhlbi.nih.gov/health/health-topics/topics/stroke
- http://www.nhlbi.nih.gov/health/health-topics/topics/scda
- http://www.nhlbi.nih.gov/health/health-topics/topics/tof
- http://www.nhlbi.nih.gov/health/health-topics/topics/thalassemia
- http://www.nhlbi.nih.gov/health/health-topics/topics/thrm
- http://www.nhlbi.nih.gov/health/health-topics/topics/thcp
- http://www.nhlbi.nih.gov/health/health-topics/topics/ttp
- http://www.nhlbi.nih.gov/health/health-topics/topics/vv
- http://www.nhlbi.nih.gov/health/health-topics/topics/vas
- http://www.nhlbi.nih.gov/health/health-topics/topics/vwd

## 3. Dữ liệu thuốc (`data/local/medication_sources/`, ~18 GB)

Dựng bằng `scripts/build_medication_store.py` (→ `medication_store.sqlite3`) và `scripts/build_medication_label_sections.py` (→ `label_sections_v1.sqlite3`). **Đừng build lại nếu không cần** — mất nhiều giờ.

| Nguồn | Phiên bản đã dùng | Trang gốc |
|---|---|---|
| RxNorm Full Prescribable | `RxNorm_full_prescribe_11022026.zip` (bản 02/11/2026) | https://www.nlm.nih.gov/research/umls/rxnorm/docs/rxnormfiles.html (cần tài khoản UMLS, miễn phí) |
| OnSIDES | `onsides-v3.1.1.zip` | https://github.com/tatonetti-lab/onsides |
| DDInter | 8 file `ddinter_downloads_code_{A,B,D,H,L,P,R,V}.csv` | https://ddinter.scbdd.com/download/ *(cần kiểm tra lại)* |
| openFDA (drug label ×14, drugsfda, enforcement, ndc, orangebook, shortages) | bản tải 2026-12 | https://open.fda.gov/apis/downloads/ (giấy phép: https://open.fda.gov/license/) |

## 4. Dataset ngoài (`data/external/`)

| Thư mục | Nguồn | Ghi chú |
|---|---|---|
| `conversation_training/esconv` | https://huggingface.co/datasets/thu-coai/esconv | revision `32c54c15e7651cd68dfab18eee39f63ff0cc1e82`, cc-by-nc-4.0 |
| `conversation_training/empathetic_dialogues` | https://github.com/facebookresearch/EmpatheticDialogues | `empatheticdialogues.tar.gz`; license trong repo (`data/external/conversation_training/licenses/`, nếu còn) |
| `conversation_training/oasst1` | https://huggingface.co/datasets/OpenAssistant/oasst1 | *(cần kiểm tra lại)* |
| `mh_crisis_benchmark` | "Between Help and Harm – Crisis Benchmark" trên Hugging Face | cc-by-nc-4.0; commit `7f0a0d31bb8309b0e52e670d535d954d6fa7a386` (`hf_revision.txt`); id dataset chính xác *(cần kiểm tra lại)* |
| `vimq` | ViMQ (Vietnamese medical question dataset) — https://github.com/HaDung2002/visolex liên quan | commit `b35341cd506f012a4d868674210c532d5a771063` (`revision.txt`); nguồn chính xác *(cần kiểm tra lại)* |
| `who_dwm_v1` | WHO – Disease/Where-there-is-no-doctor series, https://iris.who.int/handle/10665/331901 | PDF EN + VI (`9789240003910-eng.pdf`, `-vie.pdf`) |
| `wikidata_symptom_lexicon_v1` | https://query.wikidata.org/sparql | 2 file query `*.rq` nằm cùng thư mục (không có trong git) |
| `medical_qa` | MedQuAD — https://github.com/abachaa/MedQuAD | `MedQuAD-master.zip` |
| `data/local/pubmedqa_pilot`, `ori_pqal.json` | https://github.com/pubmedqa/pubmedqa | pilot nhỏ |

## 5. Model (không nằm trong git)

| Model | Nguồn | Dùng cho |
|---|---|---|
| `qwen3:8b` | `ollama pull qwen3:8b` | chat/Commander/agents |
| `bge-m3` | `ollama pull bge-m3` | embedding 1024-dim |
| Hunyuan-MT-7B (GGUF Q4_K_M) | Ollama: `hf.co/mradermacher/Hunyuan-MT-7B-GGUF:Q4_K_M` | dịch EN→VI |
| `bge-reranker-v2-m3` | https://huggingface.co/BAAI/bge-reranker-v2-m3 → `data/local/models/bge-reranker-v2-m3` | reranker (mặc định tắt) |

## 6. Sinh ra từ code, KHÔNG tải về (cần chạy lại script)

- `data/local/translation_cache/segments_hunyuan_v1.sqlite3` (51 MB): `scripts/build_translation_cache.py` (cần Hunyuan-MT trên GPU). **Mất cache này thì RAG tiếng Việt mất bản dịch offline** — cân nhắc giữ lại file này (51 MB) trước khi xóa.
- `data/local/psychology_cards`, `psychology_playbooks`: `scripts/build_psychology_playbooks.py` và các script liên quan.
- Qdrant: volume docker ngoài `ai-healthcare-qdrant-data` — **nằm ngoài thư mục project**, xóa project không xóa volume này; dựng lại bằng `scripts/index_*.py`.
- `data/local/demo`, `traces`, `app`, `manual_check`, `*_calibration`: log/kết quả chạy, không cần giữ.

## 7. Không có trong git và không tải lại được

- Các bộ blind test `data/evaluation/*_blind_test_*.jsonl` (đã spent, cố ý không commit) và 3 file `reports/*/items.jsonl|run.log`. Nếu muốn giữ, copy ra ngoài trước khi xóa.
