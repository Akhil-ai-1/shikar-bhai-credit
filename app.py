import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 2501
np.random.seed(SEED)
tf.random.set_seed(SEED)

# 1. Load & deduplicate data
data = pd.read_csv("loan_data.csv").drop_duplicates().reset_index(drop=True)

target_col = "credit.policy"
feature_cols = [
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

# One-hot encode categorical 'purpose' instead of arbitrary integer labels
X_raw = pd.get_dummies(data[feature_cols], columns=["purpose"], drop_first=False, dtype=float)
y = data[target_col].astype(int).values

# 2. Split BEFORE scaling to prevent test-set leakage
X_train_df, X_test_df, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.20, random_state=SEED, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_df)
X_test = scaler.transform(X_test_df)

# 3. Build neural network with dropout & early stopping
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dropout(0.15),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=15,
    restore_best_weights=True,
)

model.fit(
    X_train,
    y_train,
    epochs=150,
    batch_size=64,
    validation_data=(X_test, y_test),
    callbacks=[early_stop],
    verbose=0,
)

# 4. Evaluate on held-out test set
test_probs = model.predict(X_test, verbose=0).ravel()
test_preds = (test_probs >= 0.5).astype(int)
print("Test Confusion Matrix:\n", confusion_matrix(y_test, test_preds))
print("\nTest Classification Report:\n", classification_report(y_test, test_preds, digits=4))

# 5. Save model and preprocessing artifacts
model.save("classification_model.keras")
joblib.dump(scaler, "scaler.joblib")
joblib.dump(list(X_raw.columns), "feature_columns.joblib")
print("Saved classification_model.keras, scaler.joblib, and feature_columns.joblib.")
