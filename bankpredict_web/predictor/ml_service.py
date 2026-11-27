from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# bankpredict_web/predictor/ml_service.py -> naik 3 level ke UASsmt3/
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODEL_PATH = PROJECT_ROOT / "best_model_bankpredict.joblib"
CSV_PATH = PROJECT_ROOT / "BankPredict" / "bank-full.csv"

CATEGORICAL_DUMMIES_COLS = ["job", "marital", "education", "housing", "loan", "poutcome"]


@lru_cache(maxsize=1)
def get_artifact() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Berkas model tidak ditemukan: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def get_dataset() -> pd.DataFrame:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Berkas dataset tidak ditemukan: {CSV_PATH}")
    df = pd.read_csv(CSV_PATH, sep=";")
    df["y_binary"] = df["y"].map({"yes": 1, "no": 0})
    return df


def build_features(raw_df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    df_temp = raw_df.copy()
    for col in ["y", "y_binary"]:
        if col in df_temp.columns:
            df_temp = df_temp.drop(columns=[col])

    existing_cat = [c for c in CATEGORICAL_DUMMIES_COLS if c in df_temp.columns]
    df_encoded = pd.get_dummies(
        df_temp,
        columns=existing_cat,
        drop_first=True,
        dtype=int,
    )
    return df_encoded.reindex(columns=feature_columns, fill_value=0)


def predict_customer(input_dict: dict) -> dict:
    artifact = get_artifact()
    pipeline = artifact["pipeline"]
    feature_columns = artifact["feature_columns"]

    raw_df = pd.DataFrame([input_dict])
    X_input = build_features(raw_df, feature_columns)

    pred_label = int(pipeline.predict(X_input)[0])
    prob_yes = float(pipeline.predict_proba(X_input)[0][1])
    prob_no = float(pipeline.predict_proba(X_input)[0][0])

    status = "Berpotensi Langganan" if pred_label == 1 else "Tidak Berpotensi"
    if pred_label == 1:
        rekomendasi = (
            "Prioritaskan panggilan personal oleh relationship manager, "
            "paparkan manfaat suku bunga serta tenor, lalu follow-up dalam 1–2 hari kerja."
        )
    else:
        rekomendasi = (
            "Hindari menghubungi terlalu sering; kirimkan informasi ringan via email/aplikasi "
            "dan evaluasi kembali pada periode kampanye berikutnya."
        )

    return {
        "model_name": artifact.get("model_name", "Model Terbaik"),
        "pred_label": pred_label,
        "status": status,
        "prob_yes_pct": round(prob_yes * 100, 2),
        "prob_no_pct": round(prob_no * 100, 2),
        "rekomendasi": rekomendasi,
    }


@lru_cache(maxsize=1)
def get_dashboard_and_metrics() -> dict:
    df = get_dataset()
    artifact = get_artifact()
    feature_columns = artifact["feature_columns"]

    total_rows = len(df)
    yes_count = int((df["y"] == "yes").sum())
    yes_pct = round((yes_count / total_rows) * 100, 2)
    avg_balance = round(float(df["balance"].mean()), 2)

    X_all = build_features(df, feature_columns)
    y_all = df["y_binary"]
    X_train, X_test, y_train, y_test = train_test_split(
        X_all,
        y_all,
        test_size=0.2,
        random_state=42,
        stratify=y_all,
    )

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest Classifier": RandomForestClassifier(random_state=42),
    }

    metrics_list = []
    for name, clf in candidates.items():
        if name == artifact.get("model_name"):
            pipe = artifact["pipeline"]
        else:
            pipe = Pipeline(
                steps=[
                    ("preprocessor", artifact["preprocessor"]),
                    ("classifier", clf),
                ]
            )
            pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        metrics_list.append(
            {
                "model": name,
                "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            }
        )

    return {
        "total_rows": total_rows,
        "yes_count": yes_count,
        "yes_pct": yes_pct,
        "avg_balance": avg_balance,
        "metrics_list": metrics_list,
    }