
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)
from sklearn.utils.class_weight import compute_class_weight

import os

# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="ECG Arrhythmia AI",
    page_icon="❤️",
    layout="wide"
)

st.title("❤️ AI-Based Arrhythmia Detection")
st.subheader("ECG Signal Classification Using SVM, Random Forest and CNN")

st.info(
    "Academic research prototype for Normal / Abnormal ECG "
    "heartbeat classification. Not for medical diagnosis."
)

# ---------------- DATASET ----------------

TRAIN_URL = "https://huggingface.co/datasets/Ish26/arrythmiadetection/resolve/main/mitbih_train.csv"
TEST_URL = "https://huggingface.co/datasets/Ish26/arrythmiadetection/resolve/main/mitbih_test.csv"

@st.cache_data
def load_data():
    train = pd.read_csv(TRAIN_URL, header=None)
    test = pd.read_csv(TEST_URL, header=None)

    if train.shape[1] != 188 or test.shape[1] != 188:
        raise ValueError(
            "Dataset must contain 187 ECG values and 1 label."
        )

    X_train = train.iloc[:, :-1].to_numpy(dtype=np.float32)
    y_train = train.iloc[:, -1].to_numpy()

    X_test = test.iloc[:, :-1].to_numpy(dtype=np.float32)
    y_test = test.iloc[:, -1].to_numpy()

    if not np.isfinite(X_train).all() or not np.isfinite(X_test).all():
        raise ValueError("Dataset contains missing or invalid values.")

    if not np.isin(y_train, [0, 1, 2, 3, 4]).all():
        raise ValueError("Unexpected training labels.")
    if not np.isin(y_test, [0, 1, 2, 3, 4]).all():
        raise ValueError("Unexpected testing labels.")

    # Binary labels: 0 = Normal, 1 = Abnormal
    y_train = (y_train != 0).astype(int)
    y_test = (y_test != 0).astype(int)

    return X_train, y_train, X_test, y_test


# ---------------- FEATURE EXTRACTION ----------------

def extract_features(X):
    return np.column_stack([
        np.mean(X, axis=1),
        np.std(X, axis=1),
        np.min(X, axis=1),
        np.max(X, axis=1),
        np.median(X, axis=1),
        np.percentile(X, 25, axis=1),
        np.percentile(X, 75, axis=1),
        np.sqrt(np.mean(X ** 2, axis=1)),
        np.mean(np.abs(np.diff(X, axis=1)), axis=1),
        np.std(np.diff(X, axis=1), axis=1)
    ])


# ---------------- CNN ----------------

def build_cnn():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(187, 1)),
        tf.keras.layers.Conv1D(32, 5, activation="relu"),
        tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.Conv1D(64, 5, activation="relu"),
        tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.Conv1D(128, 3, activation="relu"),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ---------------- SIDEBAR ----------------

st.sidebar.title("Model Settings")

sample_limit = st.sidebar.selectbox(
    "Training samples",
    [5000, 10000, 20000, 0],
    index=1,
    format_func=lambda x: "Full dataset" if x == 0 else str(x)
)

epochs = st.sidebar.slider("CNN epochs", 2, 10, 5)

trees = st.sidebar.selectbox(
    "Random Forest trees", [50, 100, 150], index=1
)

# ---------------- LOAD DATA ----------------

try:
    X_train, y_train, X_test, y_test = load_data()

    c1, c2, c3 = st.columns(3)
    c1.metric("Training records", f"{len(X_train):,}")
    c2.metric("Testing records", f"{len(X_test):,}")
    c3.metric("Values per ECG beat", "187")

    st.success("ECG dataset loaded successfully!")

except Exception as e:
    st.error(f"Dataset loading error: {e}")
    st.stop()


# ---------------- TRAINING ----------------

if st.button("🚀 Train All Three Models", type="primary"):

    try:
        with st.spinner("Training AI models. Please wait..."):

            # Stratified sampling for faster training
            if sample_limit > 0 and len(X_train) > sample_limit:
                rng = np.random.default_rng(42)
                chosen = []

                for cls in [0, 1]:
                    indices = np.where(y_train == cls)[0]
                    count = max(
                        1,
                        round(sample_limit * len(indices) / len(y_train))
                    )
                    chosen.extend(
                        rng.choice(
                            indices,
                            min(count, len(indices)),
                            replace=False
                        )
                    )

                chosen = np.array(chosen)
                rng.shuffle(chosen)

                Xtr = X_train[chosen]
                ytr = y_train[chosen]
            else:
                Xtr = X_train.copy()
                ytr = y_train.copy()

            # Shuffle before CNN validation split
            rng = np.random.default_rng(42)
            order = rng.permutation(len(Xtr))
            Xtr, ytr = Xtr[order], ytr[order]

            # Statistical features for SVM and RF
            Ftr = extract_features(Xtr)
            Ftest = extract_features(X_test)

            scaler = StandardScaler()
            Ftr_scaled = scaler.fit_transform(Ftr)
            Ftest_scaled = scaler.transform(Ftest)

            models = {}
            predictions = {}

            progress = st.progress(0)
            status = st.empty()

            # SVM
            status.write("Training SVM...")
            svm = SVC(
                kernel="rbf",
                C=2,
                class_weight="balanced",
                probability=True,
                random_state=42
            )
            svm.fit(Ftr_scaled, ytr)
            predictions["SVM"] = svm.predict(Ftest_scaled)
            models["SVM"] = svm
            progress.progress(30)

            # Random Forest
            status.write("Training Random Forest...")
            rf = RandomForestClassifier(
                n_estimators=trees,
                max_depth=18,
                class_weight="balanced",
                n_jobs=-1,
                random_state=42
            )
            rf.fit(Ftr, ytr)
            predictions["Random Forest"] = rf.predict(Ftest)
            models["Random Forest"] = rf
            progress.progress(60)

            # CNN
            status.write("Training CNN...")
            cnn = build_cnn()

            classes = np.unique(ytr)
            weights = compute_class_weight(
                class_weight="balanced",
                classes=classes,
                y=ytr
            )
            class_weights = {
                int(c): float(w) for c, w in zip(classes, weights)
            }

            cnn.fit(
                Xtr.reshape(-1, 187, 1),
                ytr,
                epochs=epochs,
                batch_size=128,
                validation_split=0.15,
                class_weight=class_weights,
                callbacks=[
                    tf.keras.callbacks.EarlyStopping(
                        monitor="val_loss",
                        patience=2,
                        restore_best_weights=True
                    )
                ],
                verbose=0
            )

            cnn_prob = cnn.predict(
                X_test.reshape(-1, 187, 1),
                verbose=0
            ).ravel()

            predictions["CNN"] = (cnn_prob >= 0.5).astype(int)
            models["CNN"] = cnn
            progress.progress(100)

            # Evaluation
            metrics = {}

            for name, pred in predictions.items():
                metrics[name] = {
                    "Accuracy": accuracy_score(y_test, pred),
                    "Precision": precision_score(
                        y_test, pred, zero_division=0
                    ),
                    "Recall": recall_score(
                        y_test, pred, zero_division=0
                    ),
                    "F1 Score": f1_score(
                        y_test, pred, zero_division=0
                    )
                }

            st.session_state["models"] = models
            st.session_state["scaler"] = scaler
            st.session_state["predictions"] = predictions
            st.session_state["metrics"] = metrics
            st.session_state["X_test"] = X_test
            st.session_state["y_test"] = y_test
            st.session_state["cnn_prob"] = cnn_prob

            status.success("All three models trained successfully!")

    except Exception as e:
        st.error(f"Training error: {e}")


# ---------------- RESULTS ----------------

if "metrics" in st.session_state:

    st.divider()
    st.header("📊 Model Performance")

    metrics = st.session_state["metrics"]
    results_df = pd.DataFrame(metrics).T * 100

    st.dataframe(
        results_df.round(2).style.format("{:.2f}%"),
        use_container_width=True
    )

    # Accuracy chart
    st.subheader("Algorithm Accuracy Comparison")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(
        list(metrics.keys()),
        [m["Accuracy"] * 100 for m in metrics.values()]
    )
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title("SVM vs Random Forest vs CNN")
    ax.grid(axis="y", alpha=0.3)

    st.pyplot(fig)
    plt.close(fig)

    # Confusion matrix
    st.subheader("Confusion Matrix")

    selected = st.selectbox(
        "Choose algorithm",
        list(st.session_state["predictions"].keys())
    )

    y_pred = st.session_state["predictions"][selected]
    y_true = st.session_state["y_test"]

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Normal", "Abnormal"])
    ax.set_yticklabels(["Normal", "Abnormal"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(selected)

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")

    st.pyplot(fig)
    plt.close(fig)

    # ---------------- UPLOAD ECG ----------------

    st.divider()
    st.header("❤️ Upload and Analyse ECG")

    st.write(
        "Upload a CSV file containing exactly 187 ECG signal values "
        "for one heartbeat, without the label column."
    )

    upload = st.file_uploader("Upload ECG CSV", type=["csv"])

    if upload is not None:
        try:
            data = pd.read_csv(upload, header=None)
            signal = data.to_numpy(dtype=float).ravel()

            if len(signal) != 187:
                st.error("ECG CSV must contain exactly 187 values.")
            elif not np.isfinite(signal).all():
                st.error("ECG file contains invalid values.")
            else:
                fig, ax = plt.subplots(figsize=(10, 3))
                ax.plot(signal)
                ax.set_title("Uploaded ECG Waveform")
                ax.set_xlabel("Sample")
                ax.set_ylabel("Amplitude")
                ax.grid(alpha=0.3)
                st.pyplot(fig)
                plt.close(fig)

                algorithm = st.selectbox(
                    "Select prediction algorithm",
                    ["SVM", "Random Forest", "CNN"],
                    key="prediction_algorithm"
                )

                if st.button("🔍 Analyse ECG"):
                    models = st.session_state["models"]

                    if algorithm == "SVM":
                        features = extract_features(signal.reshape(1, -1))
                        features = st.session_state["scaler"].transform(features)
                        probability = models["SVM"].predict_proba(features)[0, 1]

                    elif algorithm == "Random Forest":
                        features = extract_features(signal.reshape(1, -1))
                        probability = models["Random Forest"].predict_proba(features)[0, 1]

                    else:
                        probability = float(
                            models["CNN"].predict(
                                signal.reshape(1, 187, 1),
                                verbose=0
                            )[0, 0]
                        )

                    if probability >= 0.5:
                        st.error("Prediction: ABNORMAL RHYTHM")
                        confidence = probability
                    else:
                        st.success("Prediction: NORMAL RHYTHM")
                        confidence = 1 - probability

                    st.metric(
                        "Model confidence for predicted class",
                        f"{confidence * 100:.2f}%"
                    )

                    st.caption(
                        "This is a model probability, not clinically "
                        "validated diagnostic certainty."
                    )

        except Exception as e:
            st.error(f"ECG analysis error: {e}")


# ---------------- FOOTER ----------------

st.divider()
st.caption(
    "AI-Based Arrhythmia Detection | SVM | Random Forest | CNN"
)
st.caption(
    "Educational research prototype only. Not intended for clinical diagnosis."
)
