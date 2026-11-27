from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# ==============================================================================
# KONFIGURASI HALAMAN & PATH
# ==============================================================================
st.set_page_config(
    page_title="BankPredict — Prediksi Deposito Berjangka",
    page_icon="🏦",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_model_bankpredict.joblib"
CSV_PATH = BASE_DIR / "BankPredict" / "bank-full.csv"

CATEGORICAL_DUMMIES_COLS = ["job", "marital", "education", "housing", "loan", "poutcome"]


# ==============================================================================
# FUNGSI CACHE & HELPER
# ==============================================================================
@st.cache_resource
def load_model_artifact(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Berkas model tidak ditemukan di: {path}. Jalankan main.py terlebih dahulu."
        )
    return joblib.load(path)


@st.cache_data
def load_dataset(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Berkas dataset tidak ditemukan di: {csv_path}.")
    df = pd.read_csv(csv_path, sep=";")
    df["y_binary"] = df["y"].map({"yes": 1, "no": 0})
    return df


def build_feature_matrix(raw_df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """Menyamakan struktur fitur input mentah dengan X_train saat pelatihan."""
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

    # Pastikan semua kolom fitur saat training ada dan urutannya identik
    aligned = df_encoded.reindex(columns=feature_columns, fill_value=0)
    return aligned


@st.cache_data
def compute_evaluation_bundle(df: pd.DataFrame, feature_columns: tuple[str, ...]):
    """Menyiapkan data uji stratifikasi yang sama & mengevaluasi Logistic Regression vs Random Forest."""
    feat_cols = list(feature_columns)
    X_all = build_feature_matrix(df, feat_cols)
    y_all = df["y_binary"]

    _, X_test, _, y_test = train_test_split(
        X_all,
        y_all,
        test_size=0.2,
        random_state=42,
        stratify=y_all,
    )

    # Gunakan preprocessor yang sudah fit di dalam model terbaik agar konsisten
    artifact = load_model_artifact(MODEL_PATH)
    base_preprocessor = artifact["preprocessor"]

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest Classifier": RandomForestClassifier(random_state=42),
    }

    # Latih ulang kandidat pada split 80/20 yang identik untuk perbandingan visual di Tab 4
    X_train, _, y_train, _ = train_test_split(
        X_all,
        y_all,
        test_size=0.2,
        random_state=42,
        stratify=y_all,
    )

    results = {}
    for name, clf in candidates.items():
        if name == artifact.get("model_name"):
            pipe = artifact["pipeline"]
        else:
            pipe = Pipeline(
                steps=[
                    ("preprocessor", base_preprocessor),
                    ("classifier", clf),
                ]
            )
            pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)

        results[name] = {
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1_score": f1_score(y_test, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, y_prob),
            "cm": confusion_matrix(y_test, y_pred),
            "fpr": fpr,
            "tpr": tpr,
        }

    return results


# ==============================================================================
# INISIALISASI STATE & LOAD MODEL / DATA
# ==============================================================================
if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None

st.title("🏦 BankPredict — Sistem Prediksi Langganan Deposito Nasabah")
st.caption("Aplikasi interaktif berbasis Machine Learning (UCI Bank Marketing Dataset)")

try:
    artifact = load_model_artifact(MODEL_PATH)
    df = load_dataset(CSV_PATH)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

best_model_name = artifact.get("model_name", "Model Terbaik")
pipeline = artifact["pipeline"]
feature_columns = artifact["feature_columns"]

st.sidebar.success(f"Model Aktif: **{best_model_name}**")
st.sidebar.markdown(f"**Jumlah Fitur Input:** `{len(feature_columns)}` fitur")
st.sidebar.markdown("**Dataset:** `bank-full.csv` (45.211 baris)")

# ==============================================================================
# 4 TAB UTAMA APLIKASI
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Tab 1: Dashboard Analytics",
        "📝 Tab 2: Form Prediksi Nasabah",
        "🎯 Tab 3: Hasil Prediksi & Probabilitas",
        "📈 Tab 4: Evaluasi Model",
    ]
)

# ------------------------------------------------------------------------------
# TAB 1: DASHBOARD ANALYTICS
# ------------------------------------------------------------------------------
with tab1:
    st.header("Dashboard Analytics Dataset Bank Marketing")

    total_rows, total_cols = df.shape[0], df.shape[1] - 1  # mengecualikan kolom bantu y_binary
    yes_count = int((df["y"] == "yes").sum())
    no_count = int((df["y"] == "no").sum())
    yes_pct = (yes_count / total_rows) * 100
    avg_balance = df["balance"].mean()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Data Nasabah", f"{total_rows:,}")
    col2.metric("Jumlah Fitur Awal", f"{total_cols} kolom")
    col3.metric("Nasabah Tertarik ('yes')", f"{yes_pct:.2f}%", f"{yes_count:,} nasabah")
    col4.metric("Rata-rata Saldo (Balance)", f"€{avg_balance:,.0f}")

    st.divider()

    st.subheader("Ringkasan Dataset")
    with st.expander("Lihat Cuplikan Data & Info Tipe Kolom"):
        st.dataframe(df.drop(columns=["y_binary"]).head(15), use_container_width=True)
        info_df = pd.DataFrame(
            {
                "Tipe Data": df.drop(columns=["y_binary"]).dtypes.astype(str),
                "Missing Value": df.drop(columns=["y_binary"]).isnull().sum(),
                "Unique Values": df.drop(columns=["y_binary"]).nunique(),
            }
        )
        st.dataframe(info_df, use_container_width=True)

    st.subheader("Visualisasi Distribusi Data")
    g1, g2 = st.columns(2)

    with g1:
        fig, ax = plt.subplots(figsize=(6, 4))
        target_counts = df["y"].value_counts()
        sns.barplot(
            x=target_counts.index,
            y=target_counts.values,
            palette=["#64748B", "#0EA5E9"],
            ax=ax,
        )
        ax.set_title("Distribusi Target Langganan Deposito (y)")
        ax.set_xlabel("Status Langganan")
        ax.set_ylabel("Jumlah Nasabah")
        for idx, val in enumerate(target_counts.values):
            ax.text(idx, val + 500, f"{val:,}\n({val/total_rows*100:.1f}%)", ha="center", fontsize=9)
        st.pyplot(fig)
        plt.close(fig)

    with g2:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(data=df, x="age", hue="y", bins=30, kde=True, element="step", ax=ax)
        ax.set_title("Distribusi Usia Berdasarkan Status Target")
        ax.set_xlabel("Usia (Tahun)")
        ax.set_ylabel("Frekuensi")
        st.pyplot(fig)
        plt.close(fig)

    g3, g4 = st.columns(2)

    with g3:
        fig, ax = plt.subplots(figsize=(6, 4))
        job_rate = (
            df.groupby("job")["y_binary"]
            .mean()
            .sort_values(ascending=True)
            * 100
        )
        job_rate.plot(kind="barh", color="#2563EB", ax=ax)
        ax.set_title("Persentase 'Yes' Berdasarkan Jenis Pekerjaan (%)")
        ax.set_xlabel("Persentase Tertarik (%)")
        ax.set_ylabel("Pekerjaan")
        st.pyplot(fig)
        plt.close(fig)

    with g4:
        fig, ax = plt.subplots(figsize=(6, 4))
        poutcome_rate = (
            df.groupby("poutcome")["y_binary"]
            .mean()
            .sort_values(ascending=False)
            * 100
        )
        sns.barplot(x=poutcome_rate.index, y=poutcome_rate.values, palette="viridis", ax=ax)
        ax.set_title("Persentase 'Yes' Berdasarkan Hasil Kampanye Sebelumnya")
        ax.set_xlabel("Status Kampanye Sebelumnya (poutcome)")
        ax.set_ylabel("Persentase Tertarik (%)")
        st.pyplot(fig)
        plt.close(fig)


# ------------------------------------------------------------------------------
# TAB 2: FORM PREDIKSI NASABAH
# ------------------------------------------------------------------------------
with tab2:
    st.header("Form Prediksi Nasabah")
    st.write("Lengkapi profil dan riwayat kampanye nasabah di bawah ini, lalu klik **Prediksi Sekarang**.")

    job_options = sorted(df["job"].dropna().unique().tolist())
    marital_options = sorted(df["marital"].dropna().unique().tolist())
    education_options = sorted(df["education"].dropna().unique().tolist())
    poutcome_options = sorted(df["poutcome"].dropna().unique().tolist())
    contact_options = sorted(df["contact"].dropna().unique().tolist())
    month_options = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]

    with st.form("form_prediksi_nasabah"):
        st.subheader("1. Profil Demografi & Finansial")
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Usia (Tahun)", min_value=18, max_value=100, value=35, step=1)
            job = st.selectbox("Pekerjaan", options=job_options)
        with c2:
            marital = st.selectbox("Status Pernikahan", options=marital_options)
            education = st.selectbox("Pendidikan", options=education_options)
        with c3:
            balance = st.number_input(
                "Saldo Tahunan Rata-rata (Balance)",
                min_value=-10000,
                max_value=200000,
                value=1500,
                step=100,
            )
            default_status = st.selectbox("Gagal Bayar Kredit (Default)?", options=["no", "yes"])

        st.subheader("2. Pinjaman & Riwayat Kampanye")
        c4, c5, c6 = st.columns(3)
        with c4:
            housing = st.selectbox("Pinjaman Rumah (Housing Loan)?", options=["no", "yes"])
            loan = st.selectbox("Pinjaman Pribadi (Personal Loan)?", options=["no", "yes"])
        with c5:
            poutcome = st.selectbox("Riwayat Kampanye Sebelumnya (poutcome)", options=poutcome_options)
            campaign = st.number_input(
                "Jumlah Kontak pada Kampanye Ini (campaign)",
                min_value=1,
                max_value=60,
                value=2,
                step=1,
            )
        with c6:
            pdays = st.number_input(
                "Hari Sejak Kontak Kampanye Sebelumnya (pdays, -1 jika belum pernah)",
                min_value=-1,
                max_value=999,
                value=-1,
                step=1,
            )
            previous = st.number_input(
                "Jumlah Kontak Sebelum Kampanye Ini (previous)",
                min_value=0,
                max_value=300,
                value=0,
                step=1,
            )

        with st.expander("Pengaturan Detail Kontak Tambahan (Opsional)"):
            d1, d2, d3 = st.columns(3)
            with d1:
                contact = st.selectbox("Tipe Komunikasi (contact)", options=contact_options)
            with d2:
                month = st.selectbox("Bulan Kontak Terakhir (month)", options=month_options, index=4)
            with d3:
                day = st.number_input("Tanggal Kontak Terakhir (day)", min_value=1, max_value=31, value=15)
                duration = st.number_input(
                    "Durasi Panggilan Terakhir (detik, duration)",
                    min_value=0,
                    max_value=5000,
                    value=180,
                    step=10,
                )

        submitted = st.form_submit_button("🚀 Prediksi Sekarang", type="primary")

    if submitted:
        input_raw = pd.DataFrame(
            [
                {
                    "age": age,
                    "job": job,
                    "marital": marital,
                    "education": education,
                    "default": default_status,
                    "balance": balance,
                    "housing": housing,
                    "loan": loan,
                    "contact": contact,
                    "day": day,
                    "month": month,
                    "duration": duration,
                    "campaign": campaign,
                    "pdays": pdays,
                    "previous": previous,
                    "poutcome": poutcome,
                }
            ]
        )

        X_input = build_feature_matrix(input_raw, feature_columns)
        pred_label = int(pipeline.predict(X_input)[0])
        prob_yes = float(pipeline.predict_proba(X_input)[0][1])
        prob_no = float(pipeline.predict_proba(X_input)[0][0])

        st.session_state.prediction_result = {
            "pred_label": pred_label,
            "prob_yes": prob_yes,
            "prob_no": prob_no,
            "profile_summary": {
                "Usia": age,
                "Pekerjaan": job,
                "Status": marital,
                "Pendidikan": education,
                "Saldo": balance,
                "Pinjaman Rumah": housing,
                "Pinjaman Pribadi": loan,
                "Riwayat Kampanye": poutcome,
                "Jumlah Kontak (campaign)": campaign,
                "Hari Sejak Kontak Lalu (pdays)": pdays,
                "Kontak Sebelumnya (previous)": previous,
            },
        }

        st.success(
            "Prediksi berhasil dihitung! Silakan lihat detail lengkap di **Tab 3: Hasil Prediksi & Probabilitas**."
        )
        st.metric(
            "Pratinjau Hasil",
            "Berpotensi Langganan" if pred_label == 1 else "Tidak Berpotensi",
            f"Probabilitas Langganan: {prob_yes * 100:.2f}%",
        )


# ------------------------------------------------------------------------------
# TAB 3: HASIL PREDIKSI & PROBABILITAS
# ------------------------------------------------------------------------------
with tab3:
    st.header("Hasil Prediksi & Probabilitas")

    result = st.session_state.prediction_result
    if result is None:
        st.info(
            "Belum ada data nasabah yang diprediksi. Silakan isi form pada **Tab 2: Form Prediksi Nasabah** terlebih dahulu."
        )
    else:
        pred_label = result["pred_label"]
        prob_yes = result["prob_yes"]
        prob_no = result["prob_no"]
        pct_yes = prob_yes * 100
        pct_no = prob_no * 100

        if pred_label == 1:
            st.success("### Status Prediksi: Berpotensi Langganan")
            rekomendasi = (
                "Nasabah memiliki peluang tinggi untuk membuka deposito berjangka. "
                "**Rekomendasi tindak lanjut:** Prioritaskan panggilan/penawaran personal oleh tim *relationship manager*, "
                "jelaskan manfaat suku bunga serta fleksibilitas tenor, dan jadwalkan *follow-up* dalam 1–2 hari kerja."
            )
        else:
            st.warning("### Status Prediksi: Tidak Berpotensi")
            rekomendasi = (
                "Nasabah cenderung belum berminat berlangganan deposito berjangka pada kampanye ini. "
                "**Rekomendasi tindak lanjut:** Hindari menghubungi terlalu sering agar tidak mengganggu pengalaman nasabah, "
                "arahkan ke kanal informasi ringan (email/notifikasi aplikasi), dan evaluasi ulang pada periode kampanye berikutnya."
            )

        m1, m2, m3 = st.columns(3)
        m1.metric("Status Akhir", "Berpotensi Langganan" if pred_label == 1 else "Tidak Berpotensi")
        m2.metric("Probabilitas Langganan ('Yes')", f"{pct_yes:.2f}%")
        m3.metric("Probabilitas Tidak ('No')", f"{pct_no:.2f}%")

        st.progress(min(max(prob_yes, 0.0), 1.0), text=f"Tingkat Keyakinan Langganan: {pct_yes:.2f}%")

        st.subheader("Rekomendasi Tindak Lanjut")
        st.write(rekomendasi)

        st.subheader("Ringkasan Input Nasabah")
        st.table(pd.DataFrame([result["profile_summary"]]).T.rename(columns={0: "Nilai Input"}))


# ------------------------------------------------------------------------------
# TAB 4: EVALUASI MODEL
# ------------------------------------------------------------------------------
with tab4:
    st.header("Evaluasi Model: Logistic Regression vs Random Forest Classifier")

    with st.spinner("Menghitung metrik evaluasi, Confusion Matrix, dan kurva ROC-AUC..."):
        eval_results = compute_evaluation_bundle(df, tuple(feature_columns))

    # 1. Tabel & Grafik Perbandingan Kinerja
    st.subheader("1. Perbandingan Kinerja Kedua Model")
    metrics_rows = []
    for model_name, res in eval_results.items():
        metrics_rows.append(
            {
                "Model": model_name,
                "Precision": round(res["precision"], 4),
                "Recall": round(res["recall"], 4),
                "F1-Score": round(res["f1_score"], 4),
                "ROC-AUC": round(res["roc_auc"], 4),
            }
        )
    metrics_df = pd.DataFrame(metrics_rows)
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    melted_df = metrics_df.melt(
        id_vars="Model",
        value_vars=["Precision", "Recall", "F1-Score", "ROC-AUC"],
        var_name="Metrik",
        value_name="Skor",
    )

    fig_bar, ax_bar = plt.subplots(figsize=(8, 4))
    sns.barplot(data=melted_df, x="Metrik", y="Skor", hue="Model", ax=ax_bar)
    ax_bar.set_ylim(0, 1.05)
    ax_bar.set_title("Perbandingan Metrik Evaluasi pada Data Uji")
    ax_bar.set_ylabel("Skor")
    for container in ax_bar.containers:
        ax_bar.bar_label(container, fmt="%.3f", padding=2, fontsize=8)
    st.pyplot(fig_bar)
    plt.close(fig_bar)

    st.divider()

    # 2. Visualisasi Confusion Matrix & Kurva ROC-AUC
    v1, v2 = st.columns(2)

    with v1:
        st.subheader("2. Confusion Matrix")
        cm_saved_path = BASE_DIR / "confusion_matrix_bankpredict.png"
        if cm_saved_path.exists():
            st.image(str(cm_saved_path), caption="Confusion Matrix Tersimpan", use_container_width=True)
        else:
            fig_cm, axes_cm = plt.subplots(1, 2, figsize=(10, 4))
            for ax, (model_name, res) in zip(axes_cm, eval_results.items()):
                sns.heatmap(
                    res["cm"],
                    annot=True,
                    fmt="d",
                    cmap="Blues",
                    cbar=False,
                    xticklabels=["Pred 0", "Pred 1"],
                    yticklabels=["Akt 0", "Akt 1"],
                    ax=ax,
                )
                ax.set_title(model_name)
                ax.set_xlabel("Prediksi")
                ax.set_ylabel("Aktual")
            plt.tight_layout()
            st.pyplot(fig_cm)
            plt.close(fig_cm)

    with v2:
        st.subheader("3. Grafik Kurva ROC-AUC")
        fig_roc, ax_roc = plt.subplots(figsize=(6, 4.5))
        for model_name, res in eval_results.items():
            ax_roc.plot(
                res["fpr"],
                res["tpr"],
                linewidth=2,
                label=f"{model_name} (AUC = {res['roc_auc']:.4f})",
            )
        ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Guess (AUC = 0.5000)")
        ax_roc.set_title("ROC Curve — Perbandingan Model")
        ax_roc.set_xlabel("False Positive Rate (1 - Specificity)")
        ax_roc.set_ylabel("True Positive Rate (Recall)")
        ax_roc.legend(loc="lower right")
        ax_roc.grid(alpha=0.3)
        st.pyplot(fig_roc)
        plt.close(fig_roc)