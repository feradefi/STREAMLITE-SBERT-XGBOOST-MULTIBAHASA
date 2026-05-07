import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

from xgboost import XGBClassifier

LABEL_ORDER = ['Negatif', 'Netral', 'Positif']

st.set_page_config(page_title="Dashboard Skripsi", layout="wide")
st.title("📊 Dashboard Sentiment Analysis (SBERT + XGBoost)")

@st.cache_data
def load_data(file):
    return pd.read_csv(file)

# =========================
# CLASSIFICATION REPORT
# =========================
def classification_report_table(y_true, y_pred):
    report = classification_report(y_true, y_pred, labels=LABEL_ORDER, output_dict=True)
    df = pd.DataFrame(report).transpose()

    df = df.loc[LABEL_ORDER + ['accuracy', 'macro avg', 'weighted avg']]

    df = df.rename(columns={
        'precision': 'Precision',
        'recall': 'Recall',
        'f1-score': 'F1-Score',
        'support': 'Support'
    })

    return df.round(3)

# =========================
# CONFUSION MATRIX
# =========================
def plot_cm(y_true, y_pred, title, cmap):
    cm = confusion_matrix(y_true, y_pred, labels=LABEL_ORDER)
    cm_df = pd.DataFrame(cm, index=LABEL_ORDER, columns=LABEL_ORDER)

    fig, ax = plt.subplots()
    sns.heatmap(cm_df, annot=True, fmt='d', cmap=cmap, ax=ax)

    ax.set_title(title)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")

    st.pyplot(fig)

# =========================
# MODEL FUNCTION (FULL)
# =========================
def run_model(df, name, method=None):

    st.subheader(f"📌 {name}")

    df["LABEL_SENTIMEN"] = df["LABEL_SENTIMEN"].astype(str).str.strip().str.capitalize()

    X = df.drop(columns=["LABEL_SENTIMEN"])
    y = df["LABEL_SENTIMEN"]

    X = X.select_dtypes(include=[np.number])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    if method == "smote":
        X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    elif method == "rus":
        X_train, y_train = RandomUnderSampler(random_state=42).fit_resample(X_train, y_train)

    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc = le.transform(y_test)

    model = XGBClassifier(
        objective='multi:softprob',
        num_class=len(np.unique(y_train_enc)),
        eval_metric='mlogloss',
        max_depth=4,
        learning_rate=0.05,
        n_estimators=150,
        subsample=0.7,
        colsample_bytree=0.7,
        gamma=0.3,
        reg_alpha=0.5,
        reg_lambda=5,
        random_state=42,
        tree_method='hist',
        n_jobs=-1
    )

    model.fit(X_train, y_train_enc)

    # =========================
    # PREDIKSI
    # =========================
    y_train_pred = le.inverse_transform(model.predict(X_train))
    y_test_pred = le.inverse_transform(model.predict(X_test))

    # =========================
    # AKURASI
    # =========================
    acc_train = accuracy_score(y_train, y_train_pred)
    acc_test = accuracy_score(y_test, y_test_pred)

    st.write(f"📌 Akurasi Training: {acc_train*100:.2f}%")
    st.write(f"📌 Akurasi Testing : {acc_test*100:.2f}%")

    # =========================
    # REPORT
    # =========================
    st.subheader("📋 Classification Report Training")
    st.dataframe(classification_report_table(y_train, y_train_pred))

    st.subheader("📋 Classification Report Testing")
    st.dataframe(classification_report_table(y_test, y_test_pred))

    # =========================
    # CONFUSION MATRIX
    # =========================
    col1, col2 = st.columns(2)

    with col1:
        plot_cm(y_train, y_train_pred, "Training", "Greens")
    with col2:
        plot_cm(y_test, y_test_pred, "Testing", "Blues")

    return acc_train, acc_test

# =========================
# SIDEBAR
# =========================
file_non = st.sidebar.file_uploader("Dataset Non-Translate", type=["csv"])
file_trans = st.sidebar.file_uploader("Dataset Translate", type=["csv"])

run = st.sidebar.button("🚀 Jalankan")

# =========================
# MAIN
# =========================
if run:
    df_non = load_data(file_non)
    df_trans = load_data(file_trans)

    labels = ['S1','S2','S3','S4']
    x = np.arange(len(labels))
    width = 0.35

    # =========================
    # SMOTE
    # =========================
    st.header("📊 HASIL SMOTE")

    s1_tr_s, s1_te_s = run_model(df_non, "S1 Baseline", None)
    s2_tr_s, s2_te_s = run_model(df_non, "S2 Baseline + SMOTE", "smote")
    s3_tr_s, s3_te_s = run_model(df_trans, "S3 Translate", None)
    s4_tr_s, s4_te_s = run_model(df_trans, "S4 Translate + SMOTE", "smote")

    # BAR CHART SMOTE
    fig1, ax1 = plt.subplots()

    train_s = [s1_tr_s*100, s2_tr_s*100, s3_tr_s*100, s4_tr_s*100]
    test_s  = [s1_te_s*100, s2_te_s*100, s3_te_s*100, s4_te_s*100]

    bars1 = ax1.bar(x - width/2, train_s, width)
    bars2 = ax1.bar(x + width/2, test_s, width)

    for i in range(len(labels)):
        ax1.text(x[i]-width/2, train_s[i], f"{train_s[i]:.2f}%", ha='center')
        ax1.text(x[i]+width/2, test_s[i], f"{test_s[i]:.2f}%", ha='center')

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Akurasi (%)")
    ax1.set_title("Perbandingan SMOTE")

    st.pyplot(fig1)

    # =========================
    # RUS
    # =========================
    st.header("📊 HASIL RUS")

    s2_tr_r, s2_te_r = run_model(df_non, "S2 Baseline + RUS", "rus")
    s4_tr_r, s4_te_r = run_model(df_trans, "S4 Translate + RUS", "rus")

    train_r = [s1_tr_s*100, s2_tr_r*100, s3_tr_s*100, s4_tr_r*100]
    test_r  = [s1_te_s*100, s2_te_r*100, s3_te_s*100, s4_te_r*100]

    # BAR CHART RUS
    fig2, ax2 = plt.subplots()

    ax2.bar(x - width/2, train_r, width)
    ax2.bar(x + width/2, test_r, width)

    for i in range(len(labels)):
        ax2.text(x[i]-width/2, train_r[i], f"{train_r[i]:.2f}%", ha='center')
        ax2.text(x[i]+width/2, test_r[i], f"{test_r[i]:.2f}%", ha='center')

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Akurasi (%)")
    ax2.set_title("Perbandingan RUS")

    st.pyplot(fig2)

    # =========================
    # LINE CHART GABUNGAN
    # =========================
    st.header("📈 Grafik Perbandingan SMOTE vs RUS")

    fig3, ax3 = plt.subplots()

    ax3.plot(labels, train_s, marker='o', label='Training SMOTE')
    ax3.plot(labels, test_s, marker='o', linestyle='--', label='Testing SMOTE')

    ax3.plot(labels, train_r, marker='s', label='Training RUS')
    ax3.plot(labels, test_r, marker='s', linestyle='--', label='Testing RUS')

    # =========================
    # BATAS Y AXIS (BIAR GA KELUAR)
    # =========================
    all_values = train_s + test_s + train_r + test_r
    y_min = min(all_values) - 5
    y_max = max(all_values) + 5
    ax3.set_ylim(y_min, y_max)

    # =========================
    # ANOTASI RAPI
    # =========================
    for i in range(len(labels)):

        # 🔹 S1 & S3 (tidak usah dobel)
        if i == 0 or i == 2:
            ax3.text(i, train_s[i] + 1, f"{train_s[i]:.1f}%", ha='center', fontsize=9, weight='bold')
            ax3.text(i, test_s[i] - 2, f"{test_s[i]:.1f}%", ha='center', fontsize=9)

        # 🔹 S2 & S4 (SMOTE vs RUS beda)
        else:
            # SMOTE
            ax3.text(i, train_s[i] + 1, f"{train_s[i]:.1f}%", ha='center', fontsize=9)
            ax3.text(i, test_s[i] - 2, f"{test_s[i]:.1f}%", ha='center', fontsize=9)

            # RUS (dikasih offset biar ga nabrak)
            ax3.text(i, train_r[i] + 3, f"{train_r[i]:.1f}%", ha='center', fontsize=9)
            ax3.text(i, test_r[i] - 4, f"{test_r[i]:.1f}%", ha='center', fontsize=9)

    # =========================
    # STYLE
    # =========================
    ax3.set_ylabel("Akurasi (%)")
    ax3.set_title("Perbandingan Akurasi SMOTE vs RUS")
    ax3.legend()
    ax3.grid(True, linestyle='--', alpha=0.5)

    st.pyplot(fig3)