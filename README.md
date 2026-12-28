# Veri Analizi Final Projesi

Sigorta masrafı tahmini (regresyon) ve diyabet tahmini (sınıflandırma).

**Öğrenci:** Murat Köreken · **No:** 24430070039 · **Ders:** Veri Analizi (Dr. Öğr. Üyesi Hüseyin Yanık)

## Problem ve Amaç
1. Kişinin özelliklerinden yıllık sağlık sigortası masrafını tahmin etmek.
2. Ölçüm değerlerinden diyabet olup olmadığını tahmin etmek.

## Veri Setleri
| Dosya | Kaynak | Boyut | Hedef |
|---|---|---|---|
| `data/insurance.csv` | [Kaggle: Medical Cost](https://www.kaggle.com/datasets/mirichoi0218/insurance) | 1338 × 7 | `charges` |
| `data/diabetes.csv` | [Kaggle: Pima Diabetes](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) | 768 × 9 | `Outcome` |

## Proje Yapısı
```
├── analiz.py          # tüm analiz ve modeller
├── data/              # veri setleri
├── figures/           # üretilen grafikler
└── requirements.txt
```

## İş Akışı
```mermaid
flowchart TD
    A[Veri yükleme] --> B[EDA]
    B --> C[Temizleme]
    C --> D[Eğitim / test ayrımı %80-%20]
    D --> E[Pipeline: eksik doldurma, kodlama, ölçekleme]
    E --> F[5 katlı çapraz doğrulama]
    F --> G[Model seçimi]
    G --> H[Test verisinde değerlendirme]
```

## Model Tasarımı
```mermaid
flowchart LR
    V[Veri] --> R[Regresyon]
    V --> S[Sınıflandırma]
    R --> R1[Doğrusal Regresyon]
    R --> R2[Random Forest]
    R --> R3[Gradient Boosting]
    S --> S1[Lojistik Regresyon]
    S --> S2[KNN]
    S --> S3[Karar Ağacı]
    S --> S4[Random Forest]
    S --> S5[SVM]
```

## Yöntemler
- **EDA:** eksik/tekrar kontrolü, dağılım grafikleri, korelasyon.
- **Ön işleme:** one-hot kodlama, standartlaştırma; diyabet verisinde imkânsız 0 değerleri medyanla dolduruldu.
- **Değerlendirme:** regresyonda R², MAE, RMSE; sınıflandırmada Accuracy, Precision, Recall, F1, ROC AUC.
- Sınıf dengesizliği için destekleyen modellerde `class_weight="balanced"`.

## Regresyon Sonuçları
| Model | CV R² | Test R² | MAE | RMSE |
|---|---|---|---|---|
| Doğrusal Regresyon | 0,723 | 0,807 | 4177 | 5956 |
| Random Forest | 0,839 | 0,898 | 2458 | 4332 |
| **Gradient Boosting** | 0,843 | 0,900 | 2508 | 4277 |

![Regresyon EDA](figures/reg_eda.png)
![Regresyon sonucu](figures/reg_sonuc.png)

## Sınıflandırma Sonuçları
| Model | CV AUC | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|---|
| **Lojistik Regresyon** | 0,842 | 0,734 | 0,603 | 0,704 | 0,650 | 0,813 |
| KNN (k=15) | 0,830 | 0,740 | 0,652 | 0,556 | 0,600 | 0,807 |
| Karar Ağacı | 0,798 | 0,708 | 0,556 | 0,833 | 0,667 | 0,767 |
| Random Forest | 0,828 | 0,747 | 0,623 | 0,704 | 0,661 | 0,824 |
| SVM (RBF) | 0,830 | 0,727 | 0,591 | 0,722 | 0,650 | 0,814 |

![Sınıflandırma EDA](figures/sinif_eda.png)
![Karışıklık matrisi](figures/sinif_sonuc.png)

## Sonuç ve Sınırlılıklar
Regresyonda Gradient Boosting, sınıflandırmada Lojistik Regresyon CV sonucuna göre seçildi. Diyabet veri seti küçük ve tek topluluğa ait olduğundan model tıbbi tanı için kullanılamaz.

## Çalıştırma
```bash
pip install -r requirements.txt
python analiz.py
```
