import os
import warnings
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import classification_report, confusion_matrix, precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

st.set_page_config(page_title="Loan Credit Policy Predictor", page_icon="📝", layout="centered")

st.title("📝 Loan Credit Policy Prediction")
st.write(
    "Predicts whether an applicant meets credit underwriting policy criteria (`credit.policy`) "
    "using a neural network trained on Lending Club loan records."
)

SEED = 2501
CSV_PATH = "loan_data.csv"

RAW_FEATURE_COLS = [
    "purpose",
    "int.rate",
    "installment",
    "log.annual.inc",
    "dti",
    "fico",
    "days.with.cr.line",
    "revol.bal",
    "revol.util",
    "inq.last.6mths",
    "delinq.2yrs",
    "pub.rec",
    "not.fully.paid",
]

PURPOSE_OPTIONS = [
    "debt_consolidation",
    "credit_card",
    "all_other",
    "home_improvement",
    "small_business",
    "major_purchase",
    "educational",
]


def build_and_fit_model(csv_path: str = CSV_PATH):
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    df = pd.read_csv(csv_path).drop_duplicates().reset_index(drop=True)
    if "credit.policy" not in df.columns:
        raise ValueError("Dataset must include a 'credit.policy' target column.")

    missing_cols = [c for c in RAW_FEATURE_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {missing_cols}")

    X_all = pd.get_dummies(df[RAW_FEATURE_COLS], columns=["purpose"], drop_first=False, dtype=float)
    y_all = df["credit.policy"].astype(int).values

    stratify_target = y_all if len(np.unique(y_all)) > 1 and np.min(np.bincount(y_all)) >= 2 else None
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_all,
        y_all,
        test_size=0.20,
        random_state=SEED,
        stratify=stratify_target,
    )

    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_te_s = sc.transform(X_te)

    clf = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X_tr_s.shape[1],)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dropout(0.15),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])

    clf.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=15,
        restore_best_weights=True,
    )

    clf.fit(
        X_tr_s,
        y_tr,
        epochs=120,
        batch_size=64,
        validation_data=(X_te_s, y_te),
        callbacks=[early_stop],
        verbose=0,
    )

    test_probs = clf.predict(X_te_s, verbose=0).ravel()
    test_preds = (test_probs >= 0.5).astype(int)
    val_prec = float(precision_score(y_te, test_preds, zero_division=0))
    val_acc = float(np.mean(test_preds == y_te))

    _ = confusion_matrix(y_te, test_preds)
    _ = classification_report(y_te, test_preds, zero_division=0, output_dict=True)

    feature_cols = list(X_all.columns)
    try:
        clf.save("classification_model.keras")
        joblib.dump(sc, "scaler.joblib")
        joblib.dump(feature_cols, "feature_columns.joblib")
    except OSError:
        pass

    return sc, feature_cols, clf, {"val_acc": val_acc, "val_prec": val_prec, "rows": len(df)}


@st.cache_resource(show_spinner="Loading credit policy model...")
def load_or_train_bundle():
    artifacts = ["classification_model.keras", "scaler.joblib", "feature_columns.joblib"]
    if all(os.path.exists(p) for p in artifacts):
        sc = joblib.load("scaler.joblib")
        fcols = joblib.load("feature_columns.joblib")
        clf = tf.keras.models.load_model("classification_model.keras")
        return sc, fcols, clf, None, None

    if os.path.exists(CSV_PATH):
        sc, fcols, clf, summary = build_and_fit_model(CSV_PATH)
        return sc, fcols, clf, summary, None

    return None, None, None, None, f"Missing `{CSV_PATH}` in repository root."


scaler, feature_cols, model, train_summary, load_err = load_or_train_bundle()

if load_err or model is None:
    st.error(
        f"{load_err or 'Unable to initialize model.'} "
        "Please make sure `loan_data.csv` is in the repository root and reboot the app."
    )
    st.stop()

if train_summary:
    st.caption(
        f"Trained on {train_summary['rows']:,} rows • "
        f"Holdout Accuracy: {train_summary['val_acc']:.1%} • "
        f"Holdout Precision: {train_summary['val_prec']:.1%}"
    )

st.subheader("Enter Applicant Information")
with st.form("prediction_form"):
    purpose = st.selectbox("Purpose of Loan", options=PURPOSE_OPTIONS, index=0)
    col1, col2 = st.columns(2)
    with col1:
        int_rate = st.number_input("Interest Rate", min_value=0.0, max_value=1.0, value=0.1189, step=0.0001, format="%.4f")
        installment = st.number_input("Monthly Installment ($)", min_value=0.0, value=300.0, step=10.0)
        log_annual_inc = st.number_input("Log of Annual Income", min_value=0.0, value=11.0, step=0.1)
        dti = st.number_input("Debt-to-Income Ratio (DTI)", min_value=0.0, value=15.0, step=0.1)
        fico = st.slider("FICO Score", min_value=300, max_value=850, value=700)
        days_with_cr_line = st.number_input("Days with Credit Line", min_value=0.0, value=4000.0, step=100.0)
    with col2:
        revol_bal = st.number_input("Revolving Balance ($)", min_value=0.0, value=10000.0, step=500.0)
        revol_util = st.number_input("Revolving Line Utilization (%)", min_value=0.0, max_value=200.0, value=50.0, step=1.0)
        inq_last_6mths = st.number_input("Inquiries in Last 6 Months", min_value=0, value=1, step=1)
        delinq_2yrs = st.number_input("Delinquencies in Past 2 Years", min_value=0, value=0, step=1)
        pub_rec = st.number_input("Public Records", min_value=0, value=0, step=1)
        not_fully_paid = st.selectbox("Not Fully Paid (0 = No, 1 = Yes)", options=[0, 1], index=0)

    submitted = st.form_submit_button("Predict Credit Policy Eligibility", use_container_width=True)

if submitted:
    row_dict = {
        "purpose": purpose,
        "int.rate": float(int_rate),
        "installment": float(installment),
        "log.annual.inc": float(log_annual_inc),
        "dti": float(dti),
        "fico": int(fico),
        "days.with.cr.line": float(days_with_cr_line),
        "revol.bal": float(revol_bal),
        "revol.util": float(revol_util),
        "inq.last.6mths": int(inq_last_6mths),
        "delinq.2yrs": int(delinq_2yrs),
        "pub.rec": int(pub_rec),
        "not.fully.paid": int(not_fully_paid),
    }
    input_df = pd.DataFrame([row_dict])
    encoded_df = pd.get_dummies(input_df, columns=["purpose"], drop_first=False, dtype=float)
    aligned_df = encoded_df.reindex(columns=feature_cols, fill_value=0.0)
    scaled_x = scaler.transform(aligned_df)

    prob = float(model.predict(scaled_x, verbose=0)[0][0])
    eligible = prob >= 0.5

    st.subheader("Prediction Result")
    if eligible:
        st.success(f"Applicant meets credit underwriting criteria (Probability: {prob:.2%}).")
    else:
        st.error(f"Applicant does not meet credit underwriting criteria (Probability: {prob:.2%}).")
