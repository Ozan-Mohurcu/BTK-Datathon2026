# Datathon 2026

Bu repo, Datathon 2026 yarismasinda kullandigim final notebooku, o finale
giden egitim notebooklarini, metin/LLM ozellik uretim hattini ve final
notebookun tekrar calismasi icin gereken ek veri dosyalarini toplar.

Yarismanin ham `train.csv` ve `test_x.csv` dosyalari bu repo icine yeniden
konulmadi. yeniden-calisma icin onlarin Kaggle yarismasi inputu
olarak eklenmesi gerekir.

## Klasor yapisi

- `notebooks/final_submission_notebooks`
  Final teslim notebooku burada durur.
  Icerik:
  `FINAL_NOTEBOOK_2.ipynb` -> Kaggle `final-2` notebookunun yerel kopyasi.
  Bu notebook `submission.csv` uretir.

- `notebooks/training_notebooks`
  Finale giden ana model egitim notebooklari burada durur.
  Icerik:
  `01_EDA_SIGNAL_HUNT_AND_FEATURE_DISCOVERY.ipynb` -> sinyal avciligi ve EDA.
  `02_TRAIN_OOF74_840_EDA10_CATBOOST.ipynb` -> EDA10 CatBoost egitimi.
  `03_TRAIN_OOF74_504_EDA10_TABM.ipynb` -> EDA10 TabM egitimi.
  `04_TRAIN_DIVERSE7_PACK_FT_MLP_TREE_10FOLD.ipynb` -> farkli ailelerden 10-fold paket.
  `05_TRAIN_RICH_V3_NEURAL_SEEDBAG_10FOLD.ipynb` -> neural seedbag denemesi.
  `06_TEXT_BERTURK_MULTITASK_BASELINE_OOF127_711.ipynb` -> dogrudan BERTurk metin baseline.
  `07_TEXT_E5_TABULAR_PACK_OOF75_167.ipynb` -> E5 embedding + tabular paket.
  `08_TEXT_NATIVE_CATBOOST_SEEDBAG_OOF76_196.ipynb` -> native text CatBoost seedbag.
  `09_TABPFN3_MEDIUMDATA16_SELECTED_OOF75_148.ipynb` -> TabPFN3 MediumData16 selected.
  `10_TABPFN3_MEDIUMDATA16_IMPORTANCE100_OOF75_042.ipynb` -> fold-local importance100 TabPFN3.
  `11_RESIDUAL_PRIOR_CATBOOST_SEEDBAG_OOF74_699.ipynb` -> residual prior CatBoost seedbag.
  `12_RESIDUAL_PRIOR_NEURAL_SEEDBAG.ipynb` -> residual prior neural seedbag.

- `pipelines/llm_nlp_pipeline`
  Mentor geri bildiriminden ek ozellik ureten scriptler burada durur.
  Icerik:
  `01_generate_llm_dimensions_120b_prompt.py` -> 120B prompt ile 6 boyutlu skor uretimi.
  `02_validate_llm_dimensions.py` -> uretilen boyutlarin satir/ID/dolu olma kontrolu.
  `03_train_tabular_models_with_llm_features.py` -> LLM ozellikleriyle tabular model egitimi.
  `04_distill_llm_dimensions_student_model.py` -> kismi buyuk-model ciktilarindan student distillation.
  `05_complete_partial_test_llm_dimensions.py` -> eksik test boyutlarini tamamlama.
  `06_train_lgb_and_restack_with_llm.py` -> LLM ozellikleriyle yeniden egitim ve restack.
  `07_train_dimension_gbdt_models.py` -> boyut bazli GBDT denemeleri.
  `08_claude_pilot_student_distill.py` -> 500 pilot etiket uzerinden student tahmin hattı.

- `pipelines/stack_build_pipeline`
  Final notebookun kullandigi prediction paketini ve stack yapisini hazirlayan scriptler burada durur.
  Icerik:
  `01_build_final_notebooks.py` -> final notebook hucrelerini olusturan builder.
  `02_build_final_prediction_input.py` -> `final_level1_oof.csv` ve `final_level1_test.csv` paketini uretir.
  `03_validate_final_notebooks.py` -> final notebookun referans submission ile ayni tahmini urettigini kontrol eder.
  `04_inventory_oof_members.py` -> havuzdaki OOF/test uye dosyalarini envantere alir.
  `05_honest_stack_builder.py` -> honest stack kurulum mantigi.
  `06_robust_final_stack_selection.py` -> daha kararlı final stack secimi.
  `07_build_final_submission_claude_stack.py` -> stack'ten final submission ureten script.
  `08_make_kaggle_stack_input.py` -> Kaggle'a yuklenecek stack input paketini olusturur.

- `data_artifacts`
  Final notebookun calismasi icin gereken ek veri dosyalari burada durur.
  Alt klasorler:
  `datathon-final-extra-features` -> train/test icin uretilmis final ekstra feature csv dosyalari.
  `final_model_prediction_input` -> level-1 model tahminleri.
  `llm_dimension_features` -> mentor metninden uretilmis boyut skorlari.

- `submissions`
  Secili final submission dosyasi burada durur.
  Icerik:
  `submission.csv` 

- `docs`
  Yardimci raporlar ve aciklamalar burada durur.
  Icerik:
  `INDEPENDENT_EDA_REPORT.md` -> veri dagilimi ve year-IWCV analiz notlari.
  `FINAL_NOTEBOOK_INPUTS.md` -> final notebook input ozetleri.
  `SONGUN_OUTPUT_STATUS.md` -> ara model aileleri ve OOF notlari.
  `final_notebook_2_kaggle.log` -> Kaggle `final-2` calisma logu.

## Final notebook

`notebooks/final_submission_notebooks/FINAL_NOTEBOOK_2.ipynb`

- Kaggle public LB: `82.072291`
- Kaggle notebook: `https://www.kaggle.com/code/analyticaobscura/final-2`
- Urettigi dosya: `submission.csv`
- Beklenen inputlar:
  - yarismaya ait `train.csv`
  - yarismaya ait `test_x.csv`
  - `data_artifacts/datathon-final-extra-features`
  - `data_artifacts/final_model_prediction_input`

## Data artifacts detayi

- `data_artifacts/datathon-final-extra-features/final_extra_features_train.csv`
  Train tarafinda final modele verilen ekstra ozellikler.
- `data_artifacts/datathon-final-extra-features/final_extra_features_test.csv`
  Test tarafinda final modele verilen ekstra ozellikler.
- `data_artifacts/datathon-final-extra-features/feature_metadata.json`
  Ek feature kolonlarinin kisa aciklamasi.
- `data_artifacts/final_model_prediction_input/final_level1_oof.csv`
  Train icin cross-fitted level-1 model tahminleri.
- `data_artifacts/final_model_prediction_input/final_level1_test.csv`
  Test icin ayni model ailesinin tahminleri.
- `data_artifacts/final_model_prediction_input/manifest.json`
  Bu level-1 tahmin paketinin kaynak ve agirlik metadatasi.
- `data_artifacts/llm_dimension_features/llm_dimensions_120b_hybrid_complete_train.csv`
  120B tabanli train boyut skorları.
- `data_artifacts/llm_dimension_features/llm_dimensions_120b_hybrid_complete_test.csv`
  120B tabanli test boyut skorları.
- `data_artifacts/llm_dimension_features/llm_dimensions_distilled_train.csv`
  Student/distilled train boyut skorları.
- `data_artifacts/llm_dimension_features/llm_dimensions_distilled_test.csv`
  Student/distilled test boyut skorları.
- `data_artifacts/llm_dimension_features/pilot_student_scores_train.csv`
  Pilot etiketlerden ogrenilmis ek student train skorları.
- `data_artifacts/llm_dimension_features/pilot_student_scores_test.csv`
  Pilot etiketlerden ogrenilmis ek student test skorları.

## Not

- `LB` dosya adlari Kaggle public leaderboard skorunu ifade eder.
- `OOF` veya `OOF_MSE` yerel cross-validation sonucudur.
- Final teslim hattinda tek notebook ve tek submission dosyasi birakildi.
