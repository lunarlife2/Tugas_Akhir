import os
import re
from pathlib import Path

import joblib
import numpy as np
import streamlit as st

# ── Preprocessing ─────────────────────────────────────────────────────────────
# Must be identical to preprocess_text in data_pipeline_final_v5.ipynb, and must be
# defined BEFORE joblib.load(): the saved sklearn Pipelines refer to this function.
def preprocess_text(text: str) -> str:
    """Basic text preprocessing used consistently by ML and BiLSTM."""
    text = str(text).lower()
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ── Model registry ────────────────────────────────────────────────────────────
# Copy the server folder models_final/all_experiments_final/ next to this file.
# Cloud version: Random Forest models (90–152 MB each) are left out; upload only SVM, BiLSTM,
# tokenizer and multilabel_binarizer files.
MODEL_DIR = Path(__file__).parent / "all_experiments_final"

MODEL_CONFIGS = {
    # ── SVM ─────────────────────────────────────────────────────────────────
    'SVM (Chain, balanced)':   {'type': 'sklearn', 'path': 'svm_chain_balanced.joblib'},   # best model (5.2.1)
    'SVM (BR, balanced)':      {'type': 'sklearn', 'path': 'svm_br_balanced.joblib'},
    'SVM (Chain, default)':    {'type': 'sklearn', 'path': 'svm_chain_default.joblib'},
    'SVM (Chain, GridSearch)': {'type': 'sklearn', 'path': 'svm_chain_gridsearch.joblib'},
    'SVM (BR, default)':       {'type': 'sklearn', 'path': 'svm_br_default.joblib'},
    'SVM (BR, GridSearch)':    {'type': 'sklearn', 'path': 'svm_br_gridsearch.joblib'},
    # ── BiLSTM (native multi-label) ────────────────────────────────────────
    'BiLSTM': {
        'type': 'keras',
        'model_path': 'bilstm_model.keras',
        'tokenizer_path': 'keras_tokenizer.json',
        'max_len': 38,  # 95th percentile of training review length in v5 (was 95 by mistake)
    },
}

MLB_PATH = MODEL_DIR / 'multilabel_binarizer.joblib'

# ── Loaders ───────────────────────────────────────────────────────────────────
@st.cache_resource
def load_mlb():
    return joblib.load(MLB_PATH)

@st.cache_resource
def load_sklearn_model(path):
    return joblib.load(MODEL_DIR / path)

@st.cache_resource
def load_keras_model(model_path, tokenizer_path):
    # Imported lazily so the app doesn't require tensorflow unless BiLSTM is used
    import json
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing.text import tokenizer_from_json

    model = load_model(MODEL_DIR / model_path)

    with open(MODEL_DIR / tokenizer_path, 'r', encoding='utf-8') as f:
        raw = f.read()

    # The notebook saves tokenizer.to_json() through save_json, so the file may hold
    # the JSON directly or as a JSON string literal. Handle both.
    try:
        tokenizer = tokenizer_from_json(raw)
    except Exception:
        tokenizer = tokenizer_from_json(json.loads(raw))

    return model, tokenizer

def get_available_models():
    """Only offer models whose files actually exist, so a missing artifact
    doesn't crash the whole app on startup."""
    available = {}
    for name, cfg in MODEL_CONFIGS.items():
        if cfg['type'] == 'sklearn':
            if os.path.exists(MODEL_DIR / cfg['path']):
                available[name] = cfg
        elif cfg['type'] == 'keras':
            if os.path.exists(MODEL_DIR / cfg['model_path']) and os.path.exists(MODEL_DIR / cfg['tokenizer_path']):
                available[name] = cfg
    return available

mlb = load_mlb()
available_models = get_available_models()

# ── Predict ───────────────────────────────────────────────────────────────────
def predict_sklearn(review, path):
    model = load_sklearn_model(path)
    clean = preprocess_text(review)
    y_pred = model.predict([clean])  # shape (1, n_labels); label decision = same as in evaluation

    if hasattr(model, 'predict_proba'):
        scores = np.asarray(model.predict_proba([clean]))[0]
    elif hasattr(model, 'decision_function'):
        raw = model.decision_function([clean])[0]
        scores = 1 / (1 + np.exp(-raw))  # sigmoid
    else:
        scores = y_pred[0].astype(float)

    return np.asarray(y_pred)[0], scores

def predict_keras(review, cfg):
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    model, tokenizer = load_keras_model(cfg['model_path'], cfg['tokenizer_path'])
    clean = preprocess_text(review)
    seq = tokenizer.texts_to_sequences([clean])
    padded = pad_sequences(seq, maxlen=cfg['max_len'], padding='post', truncating='post')

    scores = model.predict(padded, verbose=0)[0]  # sigmoid outputs, shape (n_labels,)
    y_pred = (scores >= 0.5).astype(int)          # same 0.5 threshold as in evaluation

    return y_pred, scores

def predict(review, model_name):
    cfg = available_models[model_name]

    if cfg['type'] == 'sklearn':
        y_pred, scores = predict_sklearn(review, cfg['path'])
    else:
        y_pred, scores = predict_keras(review, cfg)

    results = []
    for label, predicted, score in zip(mlb.classes_, y_pred, scores):
        if predicted == 1:
            results.append({'label': label, 'confidence': round(float(score), 2)})

    results.sort(key=lambda x: x['confidence'], reverse=True)
    return results

# ── UI ────────────────────────────────────────────────────────────────────────
st.title("Indonesian Product Review Classification")
st.caption("Multi-label Aspect-Sentiment Pair Classification — SVM (6 konfigurasi) dan BiLSTM")

if not available_models:
    st.error(
        f"No model artifacts found in {MODEL_DIR}. Copy the server folder "
        "models_final/all_experiments_final/ next to app.py."
    )
    st.stop()

missing = set(MODEL_CONFIGS) - set(available_models)
if missing:
    st.warning(f"Skipped {len(missing)} model(s) with missing files: {', '.join(sorted(missing))}")

review = st.text_area(
    "Input review:",
    placeholder="Contoh: Barang bagus, pengiriman cepat, pengemasan aman!"
)

# Opens on the best model from 5.2.1 (first entry in MODEL_CONFIGS)
selected_model = st.selectbox("Select model:", list(available_models.keys()), index=0)

if st.button("Predict"):
    if not review.strip():
        st.warning("Masukkan review terlebih dahulu.")
    else:
        try:
            with st.spinner("Predicting..."):
                results = predict(review, selected_model)
        except Exception as e:  # e.g. TensorFlow/Keras version problem when loading the BiLSTM
            st.error(f"Model '{selected_model}' could not run on this machine: {e}")
            st.stop()

        st.subheader(f"Predicted Labels — {selected_model}")

        if not results:
            st.info("No labels predicted for this review.")
        else:
            for r in results:
                col1, col2 = st.columns([2, 3])
                with col1:
                    st.write(f"**{r['label']}**")
                with col2:
                    st.progress(min(max(r['confidence'], 0.0), 1.0))
                    st.caption(f"{r['confidence']}")