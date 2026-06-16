# Songun Output Durumu

## TabPFN-3

### selected_llm_under100

- OOF MSE: `75.482124`
- Year-weighted MSE: `85.698048`
- 2024-2026 MSE: `93.956865`
- OOF/test satiri: `10000 / 10000`
- ID ve sira kontrolu: gecti
- NaN/Inf kontrolu: gecti

### raw_compact

- OOF MSE: `75.656865`
- Year-weighted MSE: `85.832921`
- 2024-2026 MSE: `94.055293`
- OOF/test satiri: `10000 / 10000`
- ID ve sira kontrolu: gecti
- NaN/Inf kontrolu: gecti

### Ilk karar

`selected_llm_under100`, uc ana metrikte de `raw_compact` modelinden daha iyi.
Iki modelin OOF korelasyonu `0.99527`, test korelasyonu `0.99691`; dolayisiyla
final meta havuzunda iki bagimsiz aile gibi degerlendirilmeyecekler. Ana
TabPFN-3 adayi selected surumdur. Raw surum yalnizca OOF stack katkisi ayrica
kanitlanirsa tutulur.

## Native Turkish Text CatBoost SeedBag

| Uye | OOF MSE | Year-weighted | 2024-2026 |
|---|---:|---:|---:|
| Family mean | 76.195875 | 86.593179 | 95.303194 |
| Depth 7 seed 1 | 76.289545 | 86.604828 | 95.157718 |
| Depth 6 seed 2 | 76.435982 | 86.921878 | 95.724375 |
| Depth 6 seed 1 | 76.523636 | 86.944979 | 95.695934 |
| Depth 5 seed 2 | 76.557350 | 87.034006 | 95.795453 |
| Depth 7 seed 2 | 76.630618 | 86.994330 | 95.620748 |
| Depth 5 seed 1 | 76.850956 | 87.253826 | 96.090542 |

Family mean normal OOF'te onceki native-text modelini gelistirdi
(`76.367238 -> 76.195875`), ancak year-weighted ve recent metrikleri kotulesti.
Bu nedenle eski native-text uyesi otomatik olarak degistirilmeyecek. Eski ve
yeni text ailesi honest nested stackte birlikte test edilecek.

## XLM-R Gated Multimodal

- OOF MSE: `82.007121`
- Year-weighted MSE: `93.585982`
- 2024-2026 MSE: `104.098516`
- ID, sira ve NaN kontrolu: gecti
- Karar: tek model performansi belirgin zayif; final ana havuzdan reddedildi.
  Yalnizca hata korelasyonu olagan disi dusuk cikarsa tekrar incelenebilir.

## Nested XLM-R Text Residual

- Tabular baseline OOF: `75.798172`
- Baseline + text residual OOF: `75.793534`
- OOF kazanci: `-0.004638`
- Year-weighted kazanc: `-0.015189`
- 2024-2026 kazanc: `-0.040316`
- Foldlarda iyilesme: `2/5` belirgin, `3/5` kotu veya notr
- ID, sira ve NaN kontrolu: gecti
- Karar: iyilesme gercek yone isaret ediyor fakat kabul esiginin cok altinda.
  Bagimsiz submission adayi degil; residual tahmini meta havuzda dusuk
  oncelikle test edilecek.

## Dosya Dogrulamasi

Yeni indirilen toplam `11` OOF/test cifti icin:

- train/test satiri: `10000 / 10000`
- unique ID: `10000 / 10000`
- train ve test ID sirasi: dogru
- NaN/Inf: yok

## Multilingual E5 Tabular Pack

### E5 + MLP-PLR

- OOF MSE: `75.167093`
- Year-weighted MSE: `85.562463`
- 2024-2026 MSE: `94.235676`
- Test tahmin ortalama/std: `76.185479 / 13.113187`

### E5 + CatBoost

- OOF MSE: `75.280688`
- Year-weighted MSE: `85.456961`
- 2024-2026 MSE: `93.804797`
- Test tahmin ortalama/std: `76.113515 / 13.148935`

### Dogrulama ve karar

- OOF/test satiri: `10000 / 10000`
- ID ve sira kontrolu: gecti
- NaN/Inf: yok
- E5 embedding train/test: `(10000, 64) / (10000, 64)`, finite
- Iki modelin OOF korelasyonu: `0.98174`
- Iki modelin test korelasyonu: `0.98820`

E5 + MLP-PLR normal OOF'te Songun paketinin su ana kadarki en iyi modelidir.
E5 + CatBoost ise normal OOF biraz daha kotu olmasina ragmen year-weighted ve
2024-2026 metriklerinde daha iyidir. Ikisi de final honest stack havuzuna
alindi; aile ortalamasi ve ayri uyeler nested meta-CV ile karsilastirilacak.

## Corrected BERTurk Target Multitask

- OOF MSE: `127.710719`
- Year-weighted MSE: `144.199379`
- 2024-2026 MSE: `157.350672`
- OOF/test, embedding ve ID kontrolleri: gecti
- Native/base stack ile nested simplex sonucu: uc metrigi de kotulestirdi
- Karar: dogrudan model ve final stack uyesi olarak reddedildi

## TabPFN-3 MediumData, Selected 100, 16 Estimator

- OOF MSE: `75.147528`
- Year-weighted MSE: `85.538651`
- 2024-2026 MSE: `93.916956`
- Default TabPFN-3'ten tek model olarak uc metrikte de daha iyi
- OOF/test satiri, ID sirasi ve finite kontrolleri: gecti

Mevcut native-text bazina nested simplex ile eklenince:

- Normal OOF delta: `-0.004687`
- Year-weighted delta: `+0.006886`
- Recent delta: `+0.002108`
- Karar: yil-agirlikli ve recent metrikleri bozdugu icin final stackten
  reddedildi. Default TabPFN-3 selected modelinin kucuk fakat uc metrikte
  tutarli katkisi korunuyor.

## Ek Residual ve Uzman Auditleri

### E5 cosine-kNN residual

- Nested delta: `+0.032971 / +0.040934 / +0.044471`
- Karar: uc metrikte de kotu, reddedildi

### Target-role ayri CatBoost uzmanlari

- Expert OOF: `85.733964`
- Expert year-weighted: `97.563685`
- Native baz ile nested meta agirligi: yaklasik `0`
- Karar: kucuk rol gruplari genellemeyi bozdu, reddedildi

## TabPFN-3 Fold-Local Importance100

- OOF MSE: `75.457777`
- Year-weighted MSE: `85.274437`
- 2024-2026 MSE: `93.278129`
- Onceki selected-100 kolon sirasi ile kirpiliyordu; bu model her outer
  foldun yalnizca fit parcasinda LightGBM gain ile 100 ozellik secti.
- Native baz ile nested simplex agirligi:
  `native=0.903365`, `importance100=0.096635`
- Mevcut gonderilmis native + Default8 stackine gore nested delta:
  `-0.017072 / -0.044087 / -0.061382`
- Karar: uc metrikte de tutarli iyilesme; onayli fakat MediumData16 ayni
  gorunum sonucu beklenmeden submission harcanmayacak.

## Reddedilen Meta ve Loss Deneyleri

### CatBoost robust/uncertainty

- RMSE control: `75.637040`
- Huber delta 5: `90.575617`
- Huber delta 10: `90.807648`
- RMSEWithUncertainty: `79.048737`
- Nested simplex tum yeni modellere sifira yakin agirlik verdi.
- Karar: reddedildi.

### Deotte logistic stacker regresyon analogu

- Fold-ici standardizasyon, 5 seed ve Ridge ile compact/genis havuz denendi.
- En iyi varyant Importance100 bazina gore:
  `+0.037979 / +0.042186 / +0.048899`
- Karar: siniflandirmadaki logistic stacker fikri MSE regresyonda mevcut
  Ridge/simplex yaklasimindan daha iyi degil.

### Singer TabPFN nonlinear stacker

- Kaynak notebook meta OOF uretmeden full-train fit yapiyor; aynen
  kullanilmadi.
- Dürüst 15-model OOF/test input paketi:
  `songun/kaggle_tabpfn_stacker_input`
- LightGBM direct-target proxy en iyi OOF: `72.970884`, yetersiz.
- Residual proxy genel MSE'yi `71.862760` seviyesine indirdi fakat
  year/recent metriklerini Importance100 stackine gore bozdu.
- Karar: `12_TABPFN3_HONEST_NONLINEAR_STACKER_5FOLD.ipynb` hazir, ancak
  MediumData16 Importance100 sonrasinda yalnizca GPU zamani kalirsa calisacak.

## Final Importance100 ve Nonlinear Stacker Sonuclari

### MediumData16 Fold-Local Importance100

- OOF MSE: `75.042441`
- Year-weighted MSE: `85.084880`
- 2024-2026 MSE: `93.338758`
- Dosya/ID/NaN/Inf kontrolleri: gecti
- Native ile nested simplex:
  `native=0.880359`, `medium16=0.119641`
- Mevcut native + Default8 Importance100 adayina gore nested delta:
  `-0.021244 / -0.012273 / -0.002972`
- 25 outer fold agirlik ortalamasi/std:
  `medium=0.119605 ± 0.022581`
- Karar: uc metrikte de iyilesme ve agirlik stabil; yeni birinci submission
  adayi.

### Honest TabPFN-3 nonlinear stacker

- OOF MSE: `72.020374`
- Year-weighted MSE: `82.147749`
- 2024-2026 MSE: `90.449467`
- Native ile optimizer agirligi yaklasik `%37` iken normal OOF iyilesti,
  year-weighted ve recent metrikleri kotulesti.
- Kucuk agirliklar full OOF'te olumlu gorunse de dis-fold agirlik secimi
  kararsiz kaldi ve nested audit uc metrigi bozdu.
- Ayrica bazi meta input stack agirliklari tum OOF hedefiyle secildigi icin
  tam nested level-2 modele gore iyimserlik riski bulunuyor.
- Karar: submissiondan reddedildi; final notebook ana tahminine alinmayacak.

## Final Residual-Prior Hamlesi

Yerel 5-fold taramada structured Ridge onculu + residual CatBoost:

- Tek model OOF MSE: `74.698906`
- Mevcut final bazla nested simplex MSE: `71.817099`
- Year-weighted MSE: `81.762870`
- 2024-2026 MSE: `89.899516`
- Baz deltalari: `-0.027440 / -0.019911 / -0.025677`
- Nested CatBoost agirligi: yaklasik `%12.1`

Bu ilk kez yeni bir agac gorunumunun uc metrigi birlikte dusurmesidir.

Calistirma sirasi:

1. `14_RIDGE_PRIOR_RESIDUAL_CATBOOST_SEEDBAG_5FOLD.ipynb`
2. `15_RIDGE_PRIOR_RESIDUAL_NEURAL_SEEDBAG_5FOLD.ipynb`
3. Ciktilari indirdikten sonra `45_audit_final_residual_seedbags.py`

Son uc submission hakki, public LB agirligi uydurularak degil, bu scriptin
nested OOF onay sirasi ile kullanilacak.
