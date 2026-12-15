# Medical RAG document catalog (production collection)

Collection `medical_knowledge_bge_m3_4b_lite_niddk_nhlbi_structured_v1`: 138 English documents, 1974 chunks. Use `document_id` as `expected_doc_ids` in the R2 blind set.

MedQuAD question types show which aspects a page covers (information, causes, symptoms, exams and tests, treatment, prevention, ...).

## MedlinePlus symptom and topic summaries (14, short: 42 chunks)

| document_id | Title | Domain | Chunks | Aspects |
|---|---|---|---|---|
| `doc_medlineplus_heart_diseases` | Heart Diseases | cardiovascular | 5 | summary |
| `doc_medlineplus_type2_diabetes` | Diabetes Type 2 | endocrine_metabolic | 5 | summary |
| `doc_medlineplus_abdominal_pain` | Abdominal Pain | gastrointestinal | 1 | summary |
| `doc_medlineplus_gerd` | GERD | gastrointestinal | 3 | summary |
| `doc_medlineplus_nausea_and_vomiting` | Nausea and Vomiting | gastrointestinal | 2 | summary |
| `doc_medlineplus_depression` | Depression | mental_health | 7 | summary |
| `doc_medlineplus_headache` | Headache | neurology | 1 | summary |
| `doc_medlineplus_migraine` | Migraine | neurology | 5 | summary |
| `doc_medlineplus_chest_pain` | Chest Pain | other | 1 | summary |
| `doc_medlineplus_fever` | Fever | other | 1 | summary |
| `doc_medlineplus_chronic_kidney_disease` | Chronic Kidney Disease | renal | 2 | summary |
| `doc_medlineplus_breathing_problems` | Breathing Problems | respiratory | 1 | summary |
| `doc_medlineplus_copd` | COPD | respiratory | 7 | summary |
| `doc_medlineplus_cough` | Cough | respiratory | 1 | summary |

## NIDDK digestive diseases via MedQuAD (36)

| document_id | Title | Domain | Chunks | Aspects |
|---|---|---|---|---|
| `doc_medquad_niddk_abdominal_adhesions` | Abdominal Adhesions | gastrointestinal | 8 | information, information, causes, susceptibility, symptoms, complications, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_niddk_celiac_disease` | Celiac Disease | gastrointestinal | 15 | information, causes, frequency, symptoms, symptoms, exams and tests, exams and tests, treatment |
| `doc_medquad_niddk_chronic_diarrhea_in_children` | Chronic Diarrhea in Children | gastrointestinal | 23 | information, causes, symptoms, causes, treatment |
| `doc_medquad_niddk_crohn_s_disease` | Crohn's Disease | gastrointestinal | 23 | information, information, causes, symptoms, exams and tests, treatment, complications |
| `doc_medquad_niddk_cyclic_vomiting_syndrome` | Cyclic Vomiting Syndrome | gastrointestinal | 18 | information, information, causes, frequency, symptoms, complications, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_niddk_diarrhea` | Diarrhea | gastrointestinal | 9 | information, causes, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_niddk_diverticular_disease` | Diverticular Disease | gastrointestinal | 19 | information, information, causes, information, susceptibility, symptoms, exams and tests, treatment, treatment |
| `doc_medquad_niddk_dumping_syndrome` | Dumping Syndrome | gastrointestinal | 8 | information, information, causes, symptoms, exams and tests, treatment |
| `doc_medquad_niddk_fecal_incontinence` | Fecal Incontinence | gastrointestinal | 20 | information, susceptibility, information, causes, exams and tests, treatment, information |
| `doc_medquad_niddk_foodborne_illnesses` | Foodborne Illnesses | gastrointestinal | 15 | information, causes, susceptibility, symptoms, complications, exams and tests, treatment, prevention |
| `doc_medquad_niddk_gallstones` | Gallstones | gastrointestinal | 18 | information, information, causes, susceptibility, symptoms, information, exams and tests, treatment |
| `doc_medquad_niddk_gas_in_the_digestive_tract` | Gas in the Digestive Tract | gastrointestinal | 10 | information, causes, causes, symptoms, causes, treatment |
| `doc_medquad_niddk_gastritis` | Gastritis | gastrointestinal | 16 | information, causes, symptoms, symptoms, complications, exams and tests, treatment, prevention |
| `doc_medquad_niddk_gastroparesis` | Gastroparesis | gastrointestinal | 11 | information, causes, symptoms, exams and tests, treatment, treatment, information |
| `doc_medquad_niddk_hemorrhoids` | Hemorrhoids | gastrointestinal | 6 | information, symptoms, frequency, causes, exams and tests, treatment |
| `doc_medquad_niddk_indigestion` | Indigestion | gastrointestinal | 6 | information, causes, symptoms, exams and tests, treatment |
| `doc_medquad_niddk_inguinal_hernia` | Inguinal Hernia | gastrointestinal | 13 | information, information, causes, symptoms, complications, exams and tests, treatment, prevention |
| `doc_medquad_niddk_intestinal_pseudo_obstruction` | Intestinal Pseudo-obstruction | gastrointestinal | 19 | information, causes, symptoms, exams and tests, treatment |
| `doc_medquad_niddk_irritable_bowel_syndrome_in_children` | Irritable Bowel Syndrome in Children | gastrointestinal | 11 | information, information, frequency, symptoms, causes, exams and tests, treatment |
| `doc_medquad_niddk_lactose_intolerance` | Lactose Intolerance | gastrointestinal | 8 | information, information, information, symptoms, exams and tests, treatment |
| `doc_medquad_niddk_microscopic_colitis_collagenous_colitis_and_lymphocytic_colitis` | Microscopic Colitis: Collagenous Colitis and Lymphocytic Colitis | gastrointestinal | 22 | information, information, causes, symptoms, exams and tests, treatment, prevention, susceptibility |
| `doc_medquad_niddk_mntriers_disease` | Mntriers Disease | gastrointestinal | 10 | information, causes, susceptibility, symptoms, exams and tests, treatment |
| `doc_medquad_niddk_proctitis` | Proctitis | gastrointestinal | 16 | information, information, causes, causes, symptoms, exams and tests, treatment, treatment, prevention |
| `doc_medquad_niddk_short_bowel_syndrome` | Short Bowel Syndrome | gastrointestinal | 17 | information, information, information, causes, frequency, symptoms, complications, symptoms, exams and tests, treatment, prevention, information |
| `doc_medquad_niddk_smoking_and_the_digestive_system` | Smoking and the Digestive System | gastrointestinal | 2 | information, susceptibility, information |
| `doc_medquad_niddk_ulcerative_colitis` | Ulcerative Colitis | gastrointestinal | 22 | information, information, causes, symptoms, exams and tests, treatment, complications |
| `doc_medquad_niddk_viral_gastroenteritis` | Viral Gastroenteritis | gastrointestinal | 8 | information, symptoms, complications, causes, exams and tests, treatment, prevention |
| `doc_medquad_niddk_what_i_need_to_know_about_crohn_s_disease` | What I need to know about Crohn's Disease | gastrointestinal | 15 | information, susceptibility, causes, symptoms, exams and tests, information, treatment |
| `doc_medquad_niddk_what_i_need_to_know_about_diarrhea` | What I need to know about Diarrhea | gastrointestinal | 7 | information, causes, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_niddk_what_i_need_to_know_about_diverticular_disease` | What I need to know about Diverticular Disease | gastrointestinal | 5 | information, causes, symptoms, susceptibility, treatment, treatment, treatment, information |
| `doc_medquad_niddk_what_i_need_to_know_about_gas` | What I need to know about Gas | gastrointestinal | 6 | information, causes, causes, symptoms, causes, treatment |
| `doc_medquad_niddk_what_i_need_to_know_about_hirschsprung_disease` | What I need to know about Hirschsprung Disease | gastrointestinal | 6 | information, information, causes, causes, symptoms, exams and tests, treatment |
| `doc_medquad_niddk_what_i_need_to_know_about_lactose_intolerance` | What I need to know about Lactose Intolerance | gastrointestinal | 3 | information, information, symptoms |
| `doc_medquad_niddk_whipple_disease` | Whipple Disease | gastrointestinal | 11 | information, information, causes, symptoms, complications, exams and tests, treatment, prevention |
| `doc_medquad_niddk_wilson_disease` | Wilson Disease | gastrointestinal | 17 | information, information, causes, symptoms, complications, exams and tests, treatment, prevention |
| `doc_medquad_niddk_zollinger_ellison_syndrome` | Zollinger-Ellison Syndrome | gastrointestinal | 14 | information, information, causes, frequency, symptoms, symptoms, exams and tests, treatment |

## NHLBI heart, lung, blood, sleep via MedQuAD (88)

| document_id | Title | Domain | Chunks | Aspects |
|---|---|---|---|---|
| `doc_medquad_nhlbi_aneurysm` | Aneurysm | cardiovascular | 15 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_angina` | Angina | cardiovascular | 22 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_arrhythmia` | Arrhythmia | cardiovascular | 17 | information, causes, susceptibility, symptoms, exams and tests, treatment |
| `doc_medquad_nhlbi_atherosclerosis` | Atherosclerosis | cardiovascular | 27 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_atrial_fibrillation` | Atrial Fibrillation | cardiovascular | 24 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_broken_heart_syndrome` | Broken Heart Syndrome | cardiovascular | 18 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_cardiogenic_shock` | Cardiogenic Shock | cardiovascular | 17 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_cardiomyopathy` | Cardiomyopathy | cardiovascular | 25 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_carotid_artery_disease` | Carotid Artery Disease | cardiovascular | 22 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_congenital_heart_defects` | Congenital Heart Defects | cardiovascular | 11 | information, causes, symptoms, exams and tests, treatment |
| `doc_medquad_nhlbi_coronary_heart_disease` | Coronary Heart Disease | cardiovascular | 26 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_coronary_heart_disease_risk_factors` | Coronary Heart Disease Risk Factors | cardiovascular | 22 | information, susceptibility, prevention |
| `doc_medquad_nhlbi_coronary_microvascular_disease` | Coronary Microvascular Disease | cardiovascular | 19 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_deep_vein_thrombosis` | Deep Vein Thrombosis | cardiovascular | 12 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_diabetic_heart_disease` | Diabetic Heart Disease | cardiovascular | 28 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_electrocardiogram` | Electrocardiogram | cardiovascular | 4 | information, outlook, outlook, outlook, susceptibility |
| `doc_medquad_nhlbi_endocarditis` | Endocarditis | cardiovascular | 14 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_heart_attack` | Heart Attack | cardiovascular | 26 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_heart_block` | Heart Block | cardiovascular | 12 | information, causes, susceptibility, symptoms, exams and tests, treatment |
| `doc_medquad_nhlbi_heart_disease_in_women` | Heart Disease in Women | cardiovascular | 35 | causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_heart_failure` | Heart Failure | cardiovascular | 25 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_heart_murmur` | Heart Murmur | cardiovascular | 12 | information, causes, symptoms, exams and tests, treatment |
| `doc_medquad_nhlbi_heart_palpitations` | Heart Palpitations | cardiovascular | 12 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_heart_valve_disease` | Heart Valve Disease | cardiovascular | 29 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_high_blood_cholesterol` | High Blood Cholesterol | cardiovascular | 16 | information, causes, symptoms, exams and tests, treatment |
| `doc_medquad_nhlbi_high_blood_pressure` | High Blood Pressure | cardiovascular | 24 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_holes_in_the_heart` | Holes in the Heart | cardiovascular | 12 | information, causes, symptoms, exams and tests, treatment |
| `doc_medquad_nhlbi_hypotension` | Hypotension | cardiovascular | 17 | information, causes, susceptibility, symptoms, exams and tests, treatment |
| `doc_medquad_nhlbi_kawasaki_disease` | Kawasaki Disease | cardiovascular | 11 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_marfan_syndrome` | Marfan Syndrome | cardiovascular | 17 | information, causes, susceptibility, symptoms, exams and tests, treatment |
| `doc_medquad_nhlbi_mitral_valve_prolapse` | Mitral Valve Prolapse | cardiovascular | 13 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_patent_ductus_arteriosus` | Patent Ductus Arteriosus | cardiovascular | 10 | information, causes, susceptibility, symptoms, exams and tests, treatment |
| `doc_medquad_nhlbi_pericarditis` | Pericarditis | cardiovascular | 10 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_peripheral_artery_disease` | Peripheral Artery Disease | cardiovascular | 15 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_pulmonary_embolism` | Pulmonary Embolism | cardiovascular | 15 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_pulmonary_hypertension` | Pulmonary Hypertension | cardiovascular | 16 | information, causes, susceptibility, symptoms, exams and tests, treatment |
| `doc_medquad_nhlbi_smoking_and_your_heart` | Smoking and Your Heart | cardiovascular | 4 | susceptibility |
| `doc_medquad_nhlbi_sudden_cardiac_arrest` | Sudden Cardiac Arrest | cardiovascular | 22 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_tetralogy_of_fallot` | Tetralogy of Fallot | cardiovascular | 12 | information, causes, symptoms, exams and tests, treatment |
| `doc_medquad_nhlbi_varicose_veins` | Varicose Veins | cardiovascular | 15 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_vasculitis` | Vasculitis | cardiovascular | 12 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_metabolic_syndrome` | Metabolic Syndrome | endocrine_metabolic | 18 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_overweight_and_obesity` | Overweight and Obesity | endocrine_metabolic | 38 | information, causes, susceptibility, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_narcolepsy` | Narcolepsy | neurology | 13 | information, causes, susceptibility, symptoms, exams and tests, treatment |
| `doc_medquad_nhlbi_restless_legs_syndrome` | Restless Legs Syndrome | neurology | 14 | information, causes, susceptibility, symptoms, exams and tests, treatment |
| `doc_medquad_nhlbi_stroke` | Stroke | neurology | 28 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_anemia` | Anemia | other | 18 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_antiphospholipid_antibody_syndrome` | Antiphospholipid Antibody Syndrome | other | 12 | information, causes, susceptibility, symptoms, exams and tests, treatment |
| `doc_medquad_nhlbi_aplastic_anemia` | Aplastic Anemia | other | 16 | information, causes, susceptibility, symptoms, exams and tests, treatment |
| `doc_medquad_nhlbi_disseminated_intravascular_coagulation` | Disseminated Intravascular Coagulation | other | 11 | information, causes, susceptibility, symptoms, exams and tests, treatment |
| `doc_medquad_nhlbi_fanconi_anemia` | Fanconi Anemia | other | 22 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_hemochromatosis` | Hemochromatosis | other | 15 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_hemolytic_anemia` | Hemolytic Anemia | other | 18 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_hemophilia` | Hemophilia | other | 14 | information, causes, symptoms, exams and tests, treatment |
| `doc_medquad_nhlbi_immune_thrombocytopenia` | Immune Thrombocytopenia | other | 11 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_insomnia` | Insomnia | other | 14 | information, causes, susceptibility, symptoms, exams and tests, treatment |
| `doc_medquad_nhlbi_iron_deficiency_anemia` | Iron-Deficiency Anemia | other | 20 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_pernicious_anemia` | Pernicious Anemia | other | 17 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_polycythemia_vera` | Polycythemia Vera | other | 14 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_rh_incompatibility` | Rh Incompatibility | other | 14 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_sickle_cell_disease` | Sickle Cell Disease | other | 40 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_sleep_deprivation_and_deficiency` | Sleep Deprivation and Deficiency | other | 8 | information, susceptibility, symptoms |
| `doc_medquad_nhlbi_thalassemias` | Thalassemias | other | 16 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_thrombocythemia_and_thrombocytosis` | Thrombocythemia and Thrombocytosis | other | 14 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_thrombocytopenia` | Thrombocytopenia | other | 16 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_thrombotic_thrombocytopenic_purpura` | Thrombotic Thrombocytopenic Purpura | other | 15 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_von_willebrand_disease` | Von Willebrand Disease | other | 10 | information, causes, symptoms, exams and tests, treatment |
| `doc_medquad_nhlbi_ards` | ARDS | respiratory | 11 | information, causes, susceptibility, symptoms, exams and tests, treatment |
| `doc_medquad_nhlbi_alpha_1_antitrypsin_deficiency` | Alpha-1 Antitrypsin Deficiency | respiratory | 12 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_asbestos_related_lung_diseases` | Asbestos-Related Lung Diseases | respiratory | 18 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_asthma` | Asthma | respiratory | 30 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_bronchiectasis` | Bronchiectasis | respiratory | 14 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_bronchitis` | Bronchitis | respiratory | 10 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_bronchopulmonary_dysplasia` | Bronchopulmonary Dysplasia | respiratory | 14 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_childhood_interstitial_lung_disease` | Childhood Interstitial Lung Disease | respiratory | 15 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_cough` | Cough | respiratory | 13 | information, causes, susceptibility, symptoms, exams and tests, treatment |
| `doc_medquad_nhlbi_cystic_fibrosis` | Cystic Fibrosis | respiratory | 19 | information, causes, susceptibility, symptoms, exams and tests, treatment |
| `doc_medquad_nhlbi_hypersensitivity_pneumonitis` | Hypersensitivity Pneumonitis | respiratory | 13 | information, causes, susceptibility, symptoms, exams and tests, treatment |
| `doc_medquad_nhlbi_idiopathic_pulmonary_fibrosis` | Idiopathic Pulmonary Fibrosis | respiratory | 14 | information, causes, symptoms, exams and tests, treatment |
| `doc_medquad_nhlbi_obesity_hypoventilation_syndrome` | Obesity Hypoventilation Syndrome | respiratory | 17 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_oxygen_therapy` | Oxygen Therapy | respiratory | 9 | information, outlook, outlook, susceptibility |
| `doc_medquad_nhlbi_pleurisy_and_other_pleural_disorders` | Pleurisy and Other Pleural Disorders | respiratory | 15 | information, causes, symptoms, exams and tests, treatment |
| `doc_medquad_nhlbi_pneumonia` | Pneumonia | respiratory | 18 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_primary_ciliary_dyskinesia` | Primary Ciliary Dyskinesia | respiratory | 17 | information, causes, susceptibility, symptoms, exams and tests, treatment |
| `doc_medquad_nhlbi_respiratory_distress_syndrome` | Respiratory Distress Syndrome | respiratory | 12 | information, causes, susceptibility, symptoms, exams and tests, treatment, prevention |
| `doc_medquad_nhlbi_respiratory_failure` | Respiratory Failure | respiratory | 11 | information, causes, susceptibility, symptoms, exams and tests, treatment |
| `doc_medquad_nhlbi_sarcoidosis` | Sarcoidosis | respiratory | 15 | information, causes, susceptibility, symptoms, exams and tests, treatment |
| `doc_medquad_nhlbi_sleep_apnea` | Sleep Apnea | respiratory | 17 | information, causes, susceptibility, symptoms, exams and tests, treatment |
