# Normal_DataSet.py
import os
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

def train_and_save(
    csv_path=r"DataSets\Book3.csv",
    scaler_path="scaler.pkl",
    features_path="features.pkl",
    model_path="pcos_model.h5",
    random_state=42
):
    # 1) Load data
    data = pd.read_csv(csv_path)

    # 2) Select features (remove ID column)
    feature_cols = [
        'BMI', 'FSH/LH', 'Waist:Hip Ratio', 'Vit D3 (ng/mL)',
        'PRG(ng/mL)', 'RBS(mg/dl)', 'Follicle No. (L)',
        'Follicle No. (R)', 'Endometrium (mm)'
    ]
    X = data[feature_cols].copy()

    # 3) Convert target to numeric 0/1 (assumes values 'Y' and 'N')
    y_raw = data['PCOS (Y/N)']
    y = y_raw.map({'Y': 1, 'N': 0})
    if y.isnull().any():
        # if other labels exist, drop rows with missing target
        mask = y.notna() & X.notna().all(axis=1)
        X = X.loc[mask]
        y = y.loc[mask]

    # 4) Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=random_state, stratify=y
    )

    # 5) Scale
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # 6) Build a small neural network for binary classification
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X_train_s.shape[1],)),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    # 7) Train
    model.fit(X_train_s, y_train, epochs=30, batch_size=32, validation_split=0.2)

    # 8) Evaluate
    probs = model.predict(X_test_s)
    preds = (probs.flatten() > 0.5).astype(int)
    print("Test accuracy:", accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))

    # 9) Save artifacts
    joblib.dump(scaler, scaler_path)
    joblib.dump(feature_cols, features_path)
    model.save(model_path)
    print("Saved scaler ->", scaler_path)
    print("Saved features ->", features_path)
    print("Saved model ->", model_path)

if __name__ == "__main__":
    train_and_save()
