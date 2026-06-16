# Final Notebook Inputlari

## Kaggle'a Eklenecek Datasetler

Her iki notebook icin ayni uc input yeterlidir:

1. Yarışma datası: `datathon-2026`
2. Mevcut dataset: `datathon-final-extra-features`
3. Yeni dataset: `datathon-final-model-predictions`

Yeni dataset oluştururken şu klasörün içindeki dosyaların tamamını tek
seferde yükleyin:

`codex final notebook/final_model_prediction_input`

Dosyalar:

- `final_level1_oof.csv`
- `final_level1_test.csv`
- `manifest.json`

TabPFN Kaggle Model inputu gerekli değildir. TabPFN ve diğer modellerin
cross-fitted OOF/test tahminleri üçüncü dataset içinde bulunmaktadır.

## Notebooklar

### Ana Final Seçimi

`FINAL_01_NATIVE_MEDIUM16_HONEST.ipynb`

Ürettiği dosya:

`submission.csv`

## İçerik

Her notebook:

- veri şeması ve eksik değer EDA'sı,
- train/test application-year kayması,
- hedef ve rol analizleri,
- mentor yorumlarını olumlu/nötr/olumsuz gruplama,
- üç grup için TF-IDF kelime/ifade grafikleri,
- LLM boyut heatmap'i,
- feature engineering açıklaması,
- kullanılan model aileleri ve eğitim parametreleri,
- OOF MSE/RMSE, yıl-IWCV ve 2024-2026 MSE,
- model korelasyonu ve ağırlık grafikleri,
- gerçek-tahmin, residual ve yıl-hata grafikleri,
- final submission doğrulamaları

içerir.
