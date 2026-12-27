"""Utilitas pemuatan model, prapemrosesan citra, dan inferensi untuk UAP SylFishBD."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

CNN_MODEL_PATH = MODELS_DIR / "custom_cnn_sylfishbd.keras"
MOBILENET_MODEL_PATH = MODELS_DIR / "mobilenetv2_sylfishbd.keras"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"
METRICS_PATH = MODELS_DIR / "evaluation_metrics.json"

DEFAULT_IMG_SIZE = (224, 224)


def get_available_artifacts() -> dict[str, bool]:
    """Periksa ketersediaan file model dan metadata hasil training Colab."""
    return {
        "cnn_model": CNN_MODEL_PATH.exists(),
        "mobilenet_model": MOBILENET_MODEL_PATH.exists(),
        "class_names": CLASS_NAMES_PATH.exists(),
        "metrics": METRICS_PATH.exists(),
    }


@st.cache_data(show_spinner=False)
def load_class_names() -> list[str]:
    """Muat daftar nama kelas hasil training dari JSON."""
    if CLASS_NAMES_PATH.exists():
        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


@st.cache_data(show_spinner=False)
def load_evaluation_metrics() -> dict[str, Any] | None:
    """Muat ringkasan metrik evaluasi dari JSON."""
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


@st.cache_resource(show_spinner="Memuat model Deep Learning...")
def load_keras_model(model_path_str: str):
    """Muat model Keras (.keras) secara ter-cache agar tidak dimuat berulang (Modul 6).

    Menyertakan fallback kompatibilitas initializer (input_axes/output_axes) agar model
    yang disimpan di Keras versi lebih baru (Google Colab) tetap mulus dimuat di
    Keras 3.x lokal maupun Streamlit Community Cloud.
    """
    import tensorflow as tf

    def _compat_initializer(base_cls):
        class _CompatInit(base_cls):
            def __init__(self, *args, **kwargs):
                kwargs.pop("input_axes", None)
                kwargs.pop("output_axes", None)
                super().__init__(*args, **kwargs)

        _CompatInit.__name__ = base_cls.__name__
        return _CompatInit

    custom_objects = {
        "GlorotUniform": _compat_initializer(tf.keras.initializers.GlorotUniform),
        "GlorotNormal": _compat_initializer(tf.keras.initializers.GlorotNormal),
        "HeUniform": _compat_initializer(tf.keras.initializers.HeUniform),
        "HeNormal": _compat_initializer(tf.keras.initializers.HeNormal),
        "LecunUniform": _compat_initializer(tf.keras.initializers.LecunUniform),
        "LecunNormal": _compat_initializer(tf.keras.initializers.LecunNormal),
        "VarianceScaling": _compat_initializer(tf.keras.initializers.VarianceScaling),
    }

    try:
        return tf.keras.models.load_model(model_path_str, compile=False)
    except TypeError:
        return tf.keras.models.load_model(
            model_path_str, compile=False, custom_objects=custom_objects
        )


def preprocess_image(pil_image: Image.Image, target_size: tuple[int, int] = DEFAULT_IMG_SIZE) -> np.ndarray:
    """Konversi gambar PIL ke RGB, resize ke ukuran input model, dan tambah dimensi batch.

    Catatan: Rescaling (1./255 untuk Custom CNN dan [-1, 1] untuk MobileNetV2)
    sudah terintegrasi di dalam masing-masing model Keras sehingga konsisten
    antara tahap training dan deployment (Modul 6).
    """
    img_rgb = pil_image.convert("RGB")
    img_resized = img_rgb.resize(target_size, Image.Resampling.BILINEAR)
    img_array = np.asarray(img_resized, dtype=np.float32)
    return np.expand_dims(img_array, axis=0)


def predict_single_model(
    model,
    pil_image: Image.Image,
    class_names: list[str],
    target_size: tuple[int, int] = DEFAULT_IMG_SIZE,
) -> dict[str, Any]:
    """Jalankan prediksi pada satu model Keras dan kembalikan hasil terstruktur."""
    img_batch = preprocess_image(pil_image, target_size=target_size)
    t0 = time.perf_counter()
    probs = model.predict(img_batch, verbose=0)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Pastikan probabilitas ternormalisasi
    probs = np.asarray(probs, dtype=np.float64)
    if probs.sum() > 0:
        probs = probs / probs.sum()

    top_idx = int(np.argmax(probs))
    prob_map = {
        class_names[i]: float(probs[i]) for i in range(min(len(class_names), len(probs)))
    }
    sorted_probs = sorted(prob_map.items(), key=lambda x: x[1], reverse=True)

    return {
        "predicted_class": class_names[top_idx],
        "confidence": float(probs[top_idx]) * 100.0,
        "probabilities": prob_map,
        "top_k": sorted_probs,
        "inference_ms": elapsed_ms,
    }


def predict_ensemble(
    cnn_model,
    mobilenet_model,
    pil_image: Image.Image,
    class_names: list[str],
    weights: tuple[float, float] = (0.35, 0.65),
    target_size: tuple[int, int] = DEFAULT_IMG_SIZE,
) -> dict[str, Any]:
    """Gabungkan probabilitas Custom CNN dan MobileNetV2 menggunakan Weighted Soft Voting."""
    img_batch = preprocess_image(pil_image, target_size=target_size)
    t0 = time.perf_counter()
    probs_cnn = np.asarray(cnn_model.predict(img_batch, verbose=0)[0], dtype=np.float64)
    probs_mob = np.asarray(mobilenet_model.predict(img_batch, verbose=0)[0], dtype=np.float64)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    w_cnn, w_mob = weights
    probs = (w_cnn * probs_cnn) + (w_mob * probs_mob)
    if probs.sum() > 0:
        probs = probs / probs.sum()

    top_idx = int(np.argmax(probs))
    prob_map = {
        class_names[i]: float(probs[i]) for i in range(min(len(class_names), len(probs)))
    }
    sorted_probs = sorted(prob_map.items(), key=lambda x: x[1], reverse=True)

    return {
        "predicted_class": class_names[top_idx],
        "confidence": float(probs[top_idx]) * 100.0,
        "probabilities": prob_map,
        "top_k": sorted_probs,
        "inference_ms": elapsed_ms,
    }
