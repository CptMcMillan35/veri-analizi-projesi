"""Veri Analizi Dersi Final Projesi: regresyon ve sınıflandırma."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (GradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

KOK = Path(__file__).parent
FIG = KOK / "figures"
FIG.mkdir(exist_ok=True)
SEED = 42
sns.set_theme(style="whitegrid")


def kaydet(ad):
    plt.tight_layout()
    plt.savefig(FIG / f"{ad}.png", dpi=130)
    plt.close()


def regresyon():
    df = pd.read_csv(KOK / "data" / "insurance.csv")
    print("=== REGRESYON ===")
    print(df.shape, "eksik:", df.isna().sum().sum(), "tekrar:", df.duplicated().sum())
    df = df.drop_duplicates()
    print(df.describe().round(2))
    print(df.groupby("smoker")["charges"].mean().round(0))

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    sns.histplot(df["charges"], kde=True, ax=ax[0])
    ax[0].set_title("Sigorta masrafı dağılımı")
    sns.scatterplot(data=df, x="bmi", y="charges", hue="smoker", ax=ax[1], s=15)
    ax[1].set_title("BMI, masraf ve sigara")
    kaydet("reg_eda")

    X, y = df.drop(columns="charges"), df["charges"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
    on_isleme = ColumnTransformer(
        [("kategorik", OneHotEncoder(drop="first"), ["sex", "smoker", "region"])],
        remainder=StandardScaler())
    modeller = {
        "Doğrusal Regresyon": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                                               random_state=SEED),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, max_depth=3,
                                                       learning_rate=0.05,
                                                       random_state=SEED),
    }
    cv = KFold(5, shuffle=True, random_state=SEED)
    sonuc, tahminler = [], {}
    for ad, m in modeller.items():
        boru = make_pipeline(on_isleme, m)
        cv_r2 = cross_val_score(boru, X_tr, y_tr, cv=cv, scoring="r2").mean()
        p = boru.fit(X_tr, y_tr).predict(X_te)
        tahminler[ad] = p
        sonuc.append([ad, cv_r2, r2_score(y_te, p), mean_absolute_error(y_te, p),
                      np.sqrt(mean_squared_error(y_te, p))])
    t = pd.DataFrame(sonuc, columns=["Model", "CV R2", "Test R2", "MAE", "RMSE"])
    print(t.round(3).to_string(index=False))

    en_iyi = t.loc[t["CV R2"].idxmax(), "Model"]
    plt.figure(figsize=(5.5, 4.5))
    plt.scatter(y_te, tahminler[en_iyi], s=14)
    plt.plot([y.min(), y.max()], [y.min(), y.max()], "r--")
    plt.xlabel("Gerçek masraf")
    plt.ylabel("Tahmin edilen masraf")
    plt.title(f"{en_iyi}: gerçek ve tahmin")
    kaydet("reg_sonuc")


def skor(model, X):
    """AUC için sürekli skor döndürür."""
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


def siniflandirma():
    df = pd.read_csv(KOK / "data" / "diabetes.csv")
    print("\n=== SINIFLANDIRMA ===")
    sifir = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    print(df.shape, "tekrar:", df.duplicated().sum())
    print("Sıfır (eksik) sayıları:\n", (df[sifir] == 0).sum())
    df[sifir] = df[sifir].replace(0, np.nan)
    print(df["Outcome"].value_counts())

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.histplot(data=df, x="Glucose", hue="Outcome", kde=True, ax=ax[0])
    ax[0].set_title("Sınıflara göre glikoz")
    sns.heatmap(df.corr(), cmap="coolwarm", annot=True, fmt=".1f",
                annot_kws={"size": 7}, ax=ax[1])
    ax[1].set_title("Korelasyon matrisi")
    kaydet("sinif_eda")

    X, y = df.drop(columns="Outcome"), df["Outcome"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y,
                                              random_state=SEED)
    modeller = {
        "Lojistik Regresyon": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "KNN (k=15)": KNeighborsClassifier(n_neighbors=15),
        "Karar Ağacı": DecisionTreeClassifier(max_depth=4, class_weight="balanced",
                                              random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                class_weight="balanced",
                                                random_state=SEED),
        "SVM (RBF)": SVC(class_weight="balanced"),
    }
    sonuc, kurulu = [], {}
    for ad, m in modeller.items():
        boru = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), m)
        cv_auc = cross_val_score(boru, X_tr, y_tr, cv=5, scoring="roc_auc").mean()
        boru.fit(X_tr, y_tr)
        kurulu[ad] = boru
        p = boru.predict(X_te)
        sonuc.append([ad, cv_auc, accuracy_score(y_te, p), precision_score(y_te, p),
                      recall_score(y_te, p), f1_score(y_te, p),
                      roc_auc_score(y_te, skor(boru, X_te))])
    t = pd.DataFrame(sonuc, columns=["Model", "CV AUC", "Accuracy", "Precision",
                                     "Recall", "F1", "AUC"])
    print(t.round(3).to_string(index=False))

    en_iyi = t.loc[t["CV AUC"].idxmax(), "Model"]
    ConfusionMatrixDisplay.from_estimator(kurulu[en_iyi], X_te, y_te,
                                          display_labels=["Sağlıklı", "Diyabet"],
                                          cmap="Blues", colorbar=False)
    plt.grid(False)
    plt.title(f"Karışıklık matrisi: {en_iyi}")
    plt.xlabel("Tahmin")
    plt.ylabel("Gerçek")
    kaydet("sinif_sonuc")


if __name__ == "__main__":
    regresyon()
    siniflandirma()
