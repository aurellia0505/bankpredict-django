from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# =======================================================
#           PROJECT MACHINE LEARNING BANKPREDICT
#           TAHAP 1: DATA LOADING DAN EDA
# =======================================================
print("=======================================================")
print("          PROJECT MACHINE LEARNING BANKPREDICT")
print("          TAHAP 1: DATA LOADING DAN EDA")
print("=======================================================")

BASE_DIR = Path(__file__).resolve().parent
csv_path = BASE_DIR / "BankPredict" / "bank-full.csv"
df = pd.read_csv(csv_path, sep=";")

print("Ukuran dataset (baris, kolom):", df.shape)
print("Jumlah missing value:\n", df.isnull().sum())
print("Distribusi target y:\n", df["y"].value_counts())

# =======================================================
#           PROJECT MACHINE LEARNING BANKPREDICT
#           TAHAP 2: PREPROCESSING DATA
# =======================================================
print("\n=======================================================")
print("          PROJECT MACHINE LEARNING BANKPREDICT")
print("          TAHAP 2: PREPROCESSING DATA")
print("=======================================================")

df_proc = df.copy()
df_proc["y"] = df_proc["y"].map({"yes": 1, "no": 0})

if df_proc["y"].isna().any():
    raise ValueError("Terdapat nilai pada kolom 'y' selain 'yes' dan 'no'.")

categorical_cols = ["job", "marital", "education", "housing", "loan", "poutcome"]
df_encoded = pd.get_dummies(
    df_proc,
    columns=categorical_cols,
    drop_first=True,
    dtype=int,
)

X = df_encoded.drop(columns=["y"])
y = df_encoded["y"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

print("Jumlah fitur setelah encoding :", X.shape[1])
print("Ukuran X_train, y_train      :", X_train.shape, y_train.shape)
print("Ukuran X_test, y_test        :", X_test.shape, y_test.shape)
print("Proporsi target y_train      :\n", y_train.value_counts(normalize=True))
print("Proporsi target y_test       :\n", y_test.value_counts(normalize=True))

# =======================================================
#           PROJECT MACHINE LEARNING BANKPREDICT
#           TAHAP 3: PELATIHAN & PERBANDINGAN MODEL
# =======================================================
print("\n=======================================================")
print("          PROJECT MACHINE LEARNING BANKPREDICT")
print("          TAHAP 3: PELATIHAN & PERBANDINGAN MODEL")
print("=======================================================")

cat_cols_remaining = X_train.select_dtypes(include=["object", "string"]).columns.tolist()
num_cols = [col for col in X_train.columns if col not in cat_cols_remaining]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols_remaining),
    ]
)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest Classifier": RandomForestClassifier(random_state=42),
}

trained_pipelines = {}

for name, clf in models.items():
    pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", clf),
        ]
    )

    pipe.fit(X_train, y_train)
    trained_pipelines[name] = pipe

    train_pred = pipe.predict(X_train)
    test_pred = pipe.predict(X_test)

    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)
    gap = train_acc - test_acc

    print(f"\nModel: {name}")
    print(f"  Akurasi Data Latih (Train) : {train_acc:.4f} ({train_acc * 100:.2f}%)")
    print(f"  Akurasi Data Uji (Test)    : {test_acc:.4f} ({test_acc * 100:.2f}%)")
    print(f"  Selisih (Train - Test)     : {gap:.4f}")

# =======================================================
#           PROJECT MACHINE LEARNING BANKPREDICT
#           TAHAP 4: EVALUASI MODEL & EKSPOR BERKAS
# =======================================================
print("\n=======================================================")
print("          PROJECT MACHINE LEARNING BANKPREDICT")
print("          TAHAP 4: EVALUASI MODEL & EKSPOR BERKAS")
print("=======================================================")

evaluation_results = []
fig, axes = plt.subplots(1, len(trained_pipelines), figsize=(12, 4.5))
if len(trained_pipelines) == 1:
    axes = [axes]

for ax, (name, pipe) in zip(axes, trained_pipelines.items()):
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)

    evaluation_results.append(
        {
            "model": name,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "roc_auc": roc_auc,
        }
    )

    print(f"\nMetrik Evaluasi Data Uji — {name}:")
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    print(f"  ROC-AUC   : {roc_auc:.4f}")

    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Prediksi 0 (No)", "Prediksi 1 (Yes)"],
        yticklabels=["Aktual 0 (No)", "Aktual 1 (Yes)"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix\n{name}")
    ax.set_xlabel("Label Prediksi")
    ax.set_ylabel("Label Aktual")

plt.tight_layout()
cm_plot_path = BASE_DIR / "confusion_matrix_bankpredict.png"
plt.savefig(cm_plot_path, dpi=150)
print(f"\nVisualisasi Confusion Matrix disimpan ke: {cm_plot_path}")
plt.show()

best_result = max(
    evaluation_results,
    key=lambda item: (item["roc_auc"], item["f1_score"]),
)
best_model_name = best_result["model"]
best_pipeline = trained_pipelines[best_model_name]

print("\n--- Ringkasan Perbandingan Model ---")
for res in evaluation_results:
    print(
        f"  {res['model']:25s} | "
        f"Precision: {res['precision']:.4f} | "
        f"Recall: {res['recall']:.4f} | "
        f"F1: {res['f1_score']:.4f} | "
        f"ROC-AUC: {res['roc_auc']:.4f}"
    )

print(f"\nModel terbaik terpilih otomatis : {best_model_name}")
print(
    f"Skor model terbaik             : "
    f"ROC-AUC = {best_result['roc_auc']:.4f}, F1-Score = {best_result['f1_score']:.4f}"
)

export_path = BASE_DIR / "best_model_bankpredict.joblib"
artifact = {
    "model_name": best_model_name,
    "pipeline": best_pipeline,
    "preprocessor": best_pipeline.named_steps["preprocessor"],
    "feature_columns": X_train.columns.tolist(),
    "categorical_columns_remaining": cat_cols_remaining,
    "numerical_columns": num_cols,
    "metrics_test": best_result,
}
joblib.dump(artifact, export_path)
print(f"Berkas model terbaik berhasil disimpan ke: {export_path}")