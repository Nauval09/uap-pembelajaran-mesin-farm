"""Aplikasi Web Streamlit — Klasifikasi Citra Spesies Ikan Air Tawar (SylFishBD).

Proyek UAP Pembelajaran Mesin 2026 (Laboratorium Informatika UMM)
Menerapkan Modul 1–6: Custom CNN, MobileNetV2 Transfer Learning + Fine-Tuning,
Ensemble Soft-Voting, Evaluasi Model, dan Deployment Web Streamlit.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from utils import (
    ASSETS_DIR,
    CNN_MODEL_PATH,
    MOBILENET_MODEL_PATH,
    get_available_artifacts,
    load_class_names,
    load_evaluation_metrics,
    load_keras_model,
    predict_ensemble,
    predict_single_model,
)

# ---------------------------------------------------------------------------
# Konfigurasi Halaman (Modul 6)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SylFishBD — Klasifikasi Spesies Ikan Air Tawar",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS untuk Tampilan UI/UX Modern & Responsif
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #0F172A 0%, #0C4A6E 55%, #065F46 100%);
        padding: 1.6rem 2rem;
        border-radius: 16px;
        border: 1px solid rgba(56, 189, 248, 0.25);
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        color: #F8FAFC;
        margin: 0 0 0.4rem 0;
    }
    .hero-subtitle {
        font-size: 1rem;
        color: #CBD5E1;
        margin: 0;
    }
    .pred-card {
        background: #1E293B;
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
    }
    .pred-label {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94A3B8;
        margin-bottom: 0.25rem;
    }
    .pred-species {
        font-size: 1.75rem;
        font-weight: 800;
        color: #38BDF8;
        margin: 0;
    }
    .badge-ok {
        display: inline-block;
        background: rgba(16, 185, 129, 0.18);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.45);
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-warn {
        display: inline-block;
        background: rgba(245, 158, 11, 0.18);
        color: #FBBF24;
        border: 1px solid rgba(245, 158, 11, 0.45);
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_probability_chart(prob_map: dict[str, float], title: str) -> None:
    """Tampilkan grafik batang horizontal probabilitas prediksi menggunakan Plotly."""
    df_prob = pd.DataFrame(
        {
            "Spesies": list(prob_map.keys()),
            "Probabilitas (%)": [v * 100.0 for v in prob_map.values()],
        }
    ).sort_values("Probabilitas (%)", ascending=True)

    fig = px.bar(
        df_prob,
        x="Probabilitas (%)",
        y="Spesies",
        orientation="h",
        text=df_prob["Probabilitas (%)"].map(lambda x: f"{x:.2f}%"),
        color="Probabilitas (%)",
        color_continuous_scale="Tealgrn",
        title=title,
    )
    fig.update_layout(
        xaxis_range=[0, 108],
        height=360,
        margin=dict(l=10, r=20, t=42, b=10),
        coloraxis_showscale=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#F8FAFC"),
    )
    fig.update_traces(textposition="outside")
    st.plotly_chart(fig, use_container_width=True)


def render_prediction_card(title: str, result: dict) -> None:
    """Tampilkan kartu ringkasan hasil prediksi satu model."""
    st.markdown(
        f"""
        <div class="pred-card">
            <div class="pred-label">{title}</div>
            <div class="pred-species">{result['predicted_class']}</div>
            <p style="margin:0.4rem 0 0 0; color:#CBD5E1;">
                Confidence: <strong style="color:#34D399;">{result['confidence']:.2f}%</strong>
                &nbsp;|&nbsp; Inferensi: <strong>{result['inference_ms']:.1f} ms</strong>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Sidebar — Navigasi & Status Artefak
# ---------------------------------------------------------------------------
artifacts = get_available_artifacts()
class_names = load_class_names()
eval_metrics = load_evaluation_metrics()

with st.sidebar:
    st.markdown("## 🐟 SylFishBD Classifier")
    st.caption("UAP Pembelajaran Mesin 2026 — Tema Farm / Perikanan")
    st.divider()

    page = st.radio(
        "Navigasi Halaman",
        options=[
            "🔍 Klasifikasi Citra",
            "📊 Perbandingan & Evaluasi Model",
            "🗂️ Eksplorasi Dataset",
            "🧠 Arsitektur & Metodologi",
        ],
    )

    st.divider()
    st.markdown("### Status Artefak Model")
    st.markdown(
        f"- Custom CNN: {'<span class=\"badge-ok\">Siap</span>' if artifacts['cnn_model'] else '<span class=\"badge-warn\">Belum ada</span>'}",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"- MobileNetV2: {'<span class=\"badge-ok\">Siap</span>' if artifacts['mobilenet_model'] else '<span class=\"badge-warn\">Belum ada</span>'}",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"- Metrik Evaluasi: {'<span class=\"badge-ok\">Siap</span>' if artifacts['metrics'] else '<span class=\"badge-warn\">Belum ada</span>'}",
        unsafe_allow_html=True,
    )

    st.divider()
    st.caption(
        "Dataset: [SylFishBD (Kaggle)](https://www.kaggle.com/datasets/shakibabsar42/sylfishbd)\n\n"
        "Repo: [uap-pembelajaran-mesin-farm](https://github.com/Nauval09/uap-pembelajaran-mesin-farm)"
    )

# ---------------------------------------------------------------------------
# Header Hero
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">🐟 Klasifikasi Citra Spesies Ikan Air Tawar (SylFishBD)</div>
        <div class="hero-subtitle">
            Aplikasi Web AI Deep Learning menggunakan <strong>Custom CNN (Modul 3–4)</strong>,
            <strong>MobileNetV2 Transfer Learning + Fine-Tuning (Modul 5)</strong>, dan
            <strong>Ensemble Soft-Voting</strong> — Deployed with <strong>Streamlit &amp; PDM (Modul 6)</strong>.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ===========================================================================
# HALAMAN 1: KLASIFIKASI CITRA (LIVE PREDICTION)
# ===========================================================================
if page == "🔍 Klasifikasi Citra":
    st.subheader("Prediksi Spesies Ikan Secara Real-Time")

    if not (artifacts["cnn_model"] or artifacts["mobilenet_model"]) or not class_names:
        st.warning(
            "**File model hasil training belum ditemukan di folder `models/`.**\n\n"
            "Untuk mengaktifkan fitur prediksi live:\n"
            "1. Buka `notebooks/train_sylfishbd.ipynb` di **Google Colab** (aktifkan GPU T4).\n"
            "2. Jalankan seluruh sel hingga `uap_artifacts.zip` terunduh otomatis.\n"
            "3. Ekstrak isi `uap_artifacts.zip` (`models/` dan `assets/`) ke folder root proyek ini.\n"
            "4. Muat ulang halaman ini (`R` atau refresh browser)."
        )
    else:
        available_modes = []
        if artifacts["mobilenet_model"]:
            available_modes.append("MobileNetV2 (Transfer Learning + Fine-Tuning)")
        if artifacts["cnn_model"]:
            available_modes.append("Custom CNN (From Scratch)")
        if artifacts["cnn_model"] and artifacts["mobilenet_model"]:
            available_modes.append("Ensemble (Soft Voting: 35% CNN + 65% MobileNetV2)")
            available_modes.append("Bandingkan Kedua Model (Side-by-Side)")

        col_opt1, col_opt2 = st.columns([2, 1])
        with col_opt1:
            selected_mode = st.selectbox("Pilih Mode Prediksi Model:", available_modes)
        with col_opt2:
            input_source = st.radio("Sumber Gambar:", ["Upload File", "Kamera"], horizontal=True)

        uploaded_image = None
        if input_source == "Upload File":
            uploaded_file = st.file_uploader(
                "Unggah foto ikan air tawar (JPG / JPEG / PNG / WEBP)",
                type=["jpg", "jpeg", "png", "webp"],
            )
            if uploaded_file is not None:
                uploaded_image = Image.open(uploaded_file)
        else:
            cam_photo = st.camera_input("Ambil foto ikan menggunakan kamera")
            if cam_photo is not None:
                uploaded_image = Image.open(cam_photo)

        if uploaded_image is not None:
            img_size = (224, 224)
            if eval_metrics and "dataset" in eval_metrics:
                img_size = tuple(eval_metrics["dataset"].get("image_size", [224, 224]))

            col_img, col_res = st.columns([1, 1.4], gap="large")
            with col_img:
                st.image(uploaded_image, caption="Citra Input yang Diunggah", use_container_width=True)
                st.caption(
                    f"Resolusi asli: {uploaded_image.size[0]} × {uploaded_image.size[1]} px "
                    f"→ Diubah ke {img_size[0]} × {img_size[1]} px untuk inferensi."
                )

            with col_res:
                if selected_mode.startswith("MobileNetV2"):
                    mob_model = load_keras_model(str(MOBILENET_MODEL_PATH))
                    res = predict_single_model(mob_model, uploaded_image, class_names, img_size)
                    render_prediction_card("MobileNetV2 (Transfer Learning + Fine-Tuning)", res)
                    render_probability_chart(res["probabilities"], "Distribusi Probabilitas — MobileNetV2")

                elif selected_mode.startswith("Custom CNN"):
                    cnn_model = load_keras_model(str(CNN_MODEL_PATH))
                    res = predict_single_model(cnn_model, uploaded_image, class_names, img_size)
                    render_prediction_card("Custom CNN (From Scratch)", res)
                    render_probability_chart(res["probabilities"], "Distribusi Probabilitas — Custom CNN")

                elif selected_mode.startswith("Ensemble"):
                    cnn_model = load_keras_model(str(CNN_MODEL_PATH))
                    mob_model = load_keras_model(str(MOBILENET_MODEL_PATH))
                    res = predict_ensemble(
                        cnn_model, mob_model, uploaded_image, class_names, weights=(0.35, 0.65), target_size=img_size
                    )
                    render_prediction_card("Ensemble Soft Voting (CNN + MobileNetV2)", res)
                    render_probability_chart(res["probabilities"], "Distribusi Probabilitas — Ensemble")

                else:
                    cnn_model = load_keras_model(str(CNN_MODEL_PATH))
                    mob_model = load_keras_model(str(MOBILENET_MODEL_PATH))
                    res_cnn = predict_single_model(cnn_model, uploaded_image, class_names, img_size)
                    res_mob = predict_single_model(mob_model, uploaded_image, class_names, img_size)

                    c1, c2 = st.columns(2)
                    with c1:
                        render_prediction_card("Model 1: Custom CNN", res_cnn)
                    with c2:
                        render_prediction_card("Model 2: MobileNetV2", res_mob)

                    if res_cnn["predicted_class"] == res_mob["predicted_class"]:
                        st.success(
                            f"Kedua model **sepakat** memprediksi spesies **{res_mob['predicted_class']}**!"
                        )
                    else:
                        st.info(
                            f"Prediksi berbeda: Custom CNN → **{res_cnn['predicted_class']}** "
                            f"({res_cnn['confidence']:.1f}%), sedangkan MobileNetV2 → "
                            f"**{res_mob['predicted_class']}** ({res_mob['confidence']:.1f}%)."
                        )

                    # Grafik perbandingan probabilitas kedua model
                    df_cmp = pd.DataFrame(
                        {
                            "Spesies": class_names,
                            "Custom CNN (%)": [res_cnn["probabilities"][c] * 100 for c in class_names],
                            "MobileNetV2 (%)": [res_mob["probabilities"][c] * 100 for c in class_names],
                        }
                    )
                    df_melt = df_cmp.melt(id_vars="Spesies", var_name="Model", value_name="Probabilitas (%)")
                    fig_cmp = px.bar(
                        df_melt,
                        x="Spesies",
                        y="Probabilitas (%)",
                        color="Model",
                        barmode="group",
                        title="Perbandingan Probabilitas Prediksi: Custom CNN vs MobileNetV2",
                        color_discrete_map={"Custom CNN (%)": "#38BDF8", "MobileNetV2 (%)": "#10B981"},
                    )
                    fig_cmp.update_layout(
                        height=380,
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#F8FAFC"),
                    )
                    st.plotly_chart(fig_cmp, use_container_width=True)
        else:
            st.info("Silakan unggah foto ikan air tawar untuk mulai melakukan klasifikasi.")


# ===========================================================================
# HALAMAN 2: PERBANDINGAN & EVALUASI MODEL
# ===========================================================================
elif page == "📊 Perbandingan & Evaluasi Model":
    st.subheader("Evaluasi & Analisis Perbandingan Model pada Test Set")

    if not eval_metrics:
        st.warning(
            "File `models/evaluation_metrics.json` belum tersedia. Jalankan notebook training di Google Colab "
            "dan ekstrak `uap_artifacts.zip` ke direktori proyek untuk melihat hasil evaluasi lengkap."
        )
    else:
        m_cnn = eval_metrics["models"]["custom_cnn"]
        m_mob = eval_metrics["models"]["mobilenetv2"]

        # KPI Cards
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "MobileNetV2 Test Accuracy",
            f"{m_mob['test_accuracy'] * 100:.2f}%",
            delta=f"{(m_mob['test_accuracy'] - m_cnn['test_accuracy']) * 100:+.2f}% vs CNN",
        )
        k2.metric(
            "MobileNetV2 Macro F1-Score",
            f"{m_mob['f1_macro'] * 100:.2f}%",
            delta=f"{(m_mob['f1_macro'] - m_cnn['f1_macro']) * 100:+.2f}% vs CNN",
        )
        k3.metric("Custom CNN Test Accuracy", f"{m_cnn['test_accuracy'] * 100:.2f}%")
        k4.metric("Custom CNN Macro F1-Score", f"{m_cnn['f1_macro'] * 100:.2f}%")

        st.divider()

        # Tabel Perbandingan
        df_summary = pd.DataFrame(
            [
                {
                    "Model": m_cnn["display_name"],
                    "Test Accuracy": f"{m_cnn['test_accuracy'] * 100:.2f}%",
                    "Precision (Macro)": f"{m_cnn['precision_macro'] * 100:.2f}%",
                    "Recall (Macro)": f"{m_cnn['recall_macro'] * 100:.2f}%",
                    "F1-Score (Macro)": f"{m_cnn['f1_macro'] * 100:.2f}%",
                    "Test Loss": f"{m_cnn['test_loss']:.4f}",
                    "Total Params": f"{m_cnn['total_params']:,}",
                    "Ukuran (MB)": m_cnn["size_mb"],
                },
                {
                    "Model": m_mob["display_name"],
                    "Test Accuracy": f"{m_mob['test_accuracy'] * 100:.2f}%",
                    "Precision (Macro)": f"{m_mob['precision_macro'] * 100:.2f}%",
                    "Recall (Macro)": f"{m_mob['recall_macro'] * 100:.2f}%",
                    "F1-Score (Macro)": f"{m_mob['f1_macro'] * 100:.2f}%",
                    "Test Loss": f"{m_mob['test_loss']:.4f}",
                    "Total Params": f"{m_mob['total_params']:,}",
                    "Ukuran (MB)": m_mob["size_mb"],
                },
            ]
        )
        st.dataframe(df_summary, use_container_width=True, hide_index=True)

        # Grafik Interaktif Perbandingan Metrik
        metric_names = ["Test Accuracy", "Precision (Macro)", "Recall (Macro)", "F1-Score (Macro)"]
        cnn_vals = [
            m_cnn["test_accuracy"] * 100,
            m_cnn["precision_macro"] * 100,
            m_cnn["recall_macro"] * 100,
            m_cnn["f1_macro"] * 100,
        ]
        mob_vals = [
            m_mob["test_accuracy"] * 100,
            m_mob["precision_macro"] * 100,
            m_mob["recall_macro"] * 100,
            m_mob["f1_macro"] * 100,
        ]

        fig_bar = go.Figure(
            data=[
                go.Bar(name="Custom CNN", x=metric_names, y=cnn_vals, marker_color="#38BDF8", text=[f"{v:.2f}%" for v in cnn_vals], textposition="outside"),
                go.Bar(name="MobileNetV2 (TL + FT)", x=metric_names, y=mob_vals, marker_color="#10B981", text=[f"{v:.2f}%" for v in mob_vals], textposition="outside"),
            ]
        )
        fig_bar.update_layout(
            barmode="group",
            yaxis_range=[0, 112],
            yaxis_title="Persentase (%)",
            title="Perbandingan Metrik Evaluasi Utama (%)",
            height=400,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#F8FAFC"),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        # Sub-tab Detail Evaluasi
        tab_hist, tab_cm, tab_rep, tab_pred = st.tabs(
            ["📈 Kurva Training", "🟦 Confusion Matrix", "📋 Classification Report", "🖼️ Sampel Prediksi Test"]
        )

        with tab_hist:
            c1, c2 = st.columns(2)
            cnn_hist_img = ASSETS_DIR / "cnn_history.png"
            mob_hist_img = ASSETS_DIR / "mobilenetv2_history.png"
            with c1:
                st.markdown("#### Custom CNN")
                if cnn_hist_img.exists():
                    st.image(str(cnn_hist_img), use_container_width=True)
                else:
                    st.info("Grafik `assets/cnn_history.png` belum tersedia.")
            with c2:
                st.markdown("#### MobileNetV2 (Transfer Learning + Fine-Tuning)")
                if mob_hist_img.exists():
                    st.image(str(mob_hist_img), use_container_width=True)
                else:
                    st.info("Grafik `assets/mobilenetv2_history.png` belum tersedia.")

        with tab_cm:
            c1, c2 = st.columns(2)
            cnn_cm_img = ASSETS_DIR / "cnn_confusion_matrix.png"
            mob_cm_img = ASSETS_DIR / "mobilenetv2_confusion_matrix.png"
            with c1:
                st.markdown("#### Confusion Matrix — Custom CNN")
                if cnn_cm_img.exists():
                    st.image(str(cnn_cm_img), use_container_width=True)
                else:
                    st.info("Grafik `assets/cnn_confusion_matrix.png` belum tersedia.")
            with c2:
                st.markdown("#### Confusion Matrix — MobileNetV2")
                if mob_cm_img.exists():
                    st.image(str(mob_cm_img), use_container_width=True)
                else:
                    st.info("Grafik `assets/mobilenetv2_confusion_matrix.png` belum tersedia.")

        with tab_rep:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("#### Classification Report — Custom CNN")
                df_rep_cnn = pd.DataFrame(m_cnn["classification_report"]).T.round(4)
                st.dataframe(df_rep_cnn, use_container_width=True)
            with c2:
                st.markdown("#### Classification Report — MobileNetV2")
                df_rep_mob = pd.DataFrame(m_mob["classification_report"]).T.round(4)
                st.dataframe(df_rep_mob, use_container_width=True)

        with tab_pred:
            sample_pred_img = ASSETS_DIR / "sample_predictions.png"
            if sample_pred_img.exists():
                st.image(str(sample_pred_img), caption="Prediksi 10 Sampel Acak dari Test Set", use_container_width=True)
            else:
                st.info("Grafik `assets/sample_predictions.png` belum tersedia.")


# ===========================================================================
# HALAMAN 3: EKSPLORASI DATASET (SYLFISHBD)
# ===========================================================================
elif page == "🗂️ Eksplorasi Dataset":
    st.subheader("Exploratory Data Analysis (EDA) — Dataset SylFishBD")

    st.markdown(
        """
        **SylFishBD** adalah dataset citra ikan air tawar berskala besar yang dikumpulkan langsung dari pasar ikan
        tradisional di Sylhet, Bangladesh dalam kondisi lingkungan nyata (*uncontrolled real-world market*):
        pencahayaan beragam, nampan es, tetesan air, pantulan cahaya, dan latar belakang yang ramai.

        - **Sumber**: [Kaggle — shakibabsar42/sylfishbd](https://www.kaggle.com/datasets/shakibabsar42/sylfishbd)
        - **Jumlah Citra**: 9.075 citra berwarna (RGB), resolusi standar 500 × 500 piksel (memenuhi syarat UAP minimal 5.000 data)
        - **Jumlah Kelas**: 9 spesies ikan air tawar (memenuhi syarat UAP minimal 3 kelas target)
        - **Skema Pembagian Data**: Stratified Split **70% Train / 15% Validation / 15% Test** untuk mencegah *data leakage*.
        """
    )

    if eval_metrics and "dataset" in eval_metrics:
        ds_info = eval_metrics["dataset"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Citra Valid", f"{ds_info['total_images']:,}")
        m2.metric("Data Training (70%)", f"{ds_info['train_images']:,}")
        m3.metric("Data Validasi (15%)", f"{ds_info['val_images']:,}")
        m4.metric("Data Uji / Test (15%)", f"{ds_info['test_images']:,}")

        per_cls = ds_info.get("per_class_counts", {})
        if per_cls:
            df_dist = pd.DataFrame(
                {"Spesies": list(per_cls.keys()), "Jumlah Citra": list(per_cls.values())}
            ).sort_values("Jumlah Citra", ascending=False)
            fig_dist = px.bar(
                df_dist,
                x="Spesies",
                y="Jumlah Citra",
                text="Jumlah Citra",
                color="Jumlah Citra",
                color_continuous_scale="Blues",
                title="Distribusi Jumlah Citra per Spesies Ikan",
            )
            fig_dist.update_layout(
                height=380,
                coloraxis_showscale=False,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#F8FAFC"),
            )
            fig_dist.update_traces(textposition="outside")
            st.plotly_chart(fig_dist, use_container_width=True)

    c1, c2 = st.columns(2)
    dist_img = ASSETS_DIR / "class_distribution.png"
    samp_img = ASSETS_DIR / "sample_images.png"
    with c1:
        if dist_img.exists():
            st.image(str(dist_img), caption="Distribusi Train / Val / Test per Kelas", use_container_width=True)
    with c2:
        if samp_img.exists():
            st.image(str(samp_img), caption="Contoh Citra Setiap Spesies Ikan", use_container_width=True)


# ===========================================================================
# HALAMAN 4: ARSITEKTUR & METODOLOGI (MODUL 1–6)
# ===========================================================================
else:
    st.subheader("Metodologi Pengembangan Berdasarkan Modul 1–6")

    st.markdown(
        """
        Proyek ini mengintegrasikan seluruh konsep yang dipelajari pada praktikum **Pembelajaran Mesin (Modul 1–6)**:

        1. **Modul 1 — Dasar Artificial Neural Network & Evaluasi**:
           Penerapan propagasi maju/mundur, optimizer `Adam`, loss `sparse_categorical_crossentropy`, serta metrik akurasi, presisi, recall, dan F1-score.
        2. **Modul 3 — Klasifikasi Citra dengan CNN**:
           Membangun **Model 1 (Custom CNN)** dari nol dengan 4 blok ekstraksi fitur (`Conv2D 32→64→128→256`, `MaxPooling2D`), normalisasi piksel (`1./255`), dan `softmax` output 9 kelas.
        3. **Modul 4 — Penanganan Overfitting & Underfitting**:
           Menerapkan `BatchNormalization`, `L2 Regularization (1e-4)`, `Dropout (0.4 / 0.3)`, `Data Augmentation` (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomContrast`) khusus pada data latih, serta callbacks `EarlyStopping` dan `ReduceLROnPlateau`.
        4. **Modul 5 — Transfer Learning & Fine-Tuning**:
           Membangun **Model 2 (MobileNetV2)** berbobots `ImageNet` melalui dua tahap:
           - *Tahap 1 (Network Surgery)*: Membekukan `base_model` dan melatih classifier head (`lr=1e-3`).
           - *Tahap 2 (Fine-Tuning)*: Membuka (`unfreeze`) 30 layer terakhir sambil menjaga seluruh layer `BatchNormalization` tetap beku, lalu kompilasi ulang dengan `lr=1e-5`.
        5. **Modul 6 — Deployment Web dengan PDM & Streamlit**:
           Menyimpan model dalam format `.keras` (preprocessing built-in agar 100% konsisten saat serving), menggunakan `@st.cache_resource`, manajemen dependensi dengan `PDM`, serta fitur kreatif **Ensemble Soft-Voting** dan perbandingan side-by-side.
        """
    )

    st.markdown("### Log Eksperimen & Strategi Penyesuaian Model (Format Modul 4)")
    log_df = pd.DataFrame(
        [
            {
                "Tahap": 1,
                "Model / Eksperimen": "Custom CNN Baseline (From Scratch)",
                "Konfigurasi Utama": "4 Blok Conv2D (32-64-128-256) + BatchNorm + GAP + Dense(256)",
                "Regularisasi & Augmentasi": "Augmentasi + L2(1e-4) + Dropout(0.4) + EarlyStopping",
                "Tujuan": "Baseline klasifikasi citra dari nol (Modul 3 & 4)",
            },
            {
                "Tahap": 2,
                "Model / Eksperimen": "MobileNetV2 Stage 1 (Feature Extraction)",
                "Konfigurasi Utama": "Base ImageNet Frozen + GAP + Dense(256) + Adam(1e-3)",
                "Regularisasi & Augmentasi": "Augmentasi + L2(1e-4) + Dropout(0.3) + EarlyStopping",
                "Tujuan": "Memanfaatkan fitur visual ImageNet (Modul 5)",
            },
            {
                "Tahap": 3,
                "Model / Eksperimen": "MobileNetV2 Stage 2 (Fine-Tuning)",
                "Konfigurasi Utama": "Unfreeze 30 layer terakhir (BN tetap beku) + Adam(1e-5)",
                "Regularisasi & Augmentasi": "EarlyStopping + ReduceLROnPlateau",
                "Tujuan": "Menyesuaikan fitur tingkat tinggi ke spesies ikan SylFishBD",
            },
            {
                "Tahap": 4,
                "Model / Eksperimen": "Ensemble Soft-Voting (Deployment)",
                "Konfigurasi Utama": "Weighted Average Probabilitas (0.35 CNN + 0.65 MobileNetV2)",
                "Regularisasi & Augmentasi": "Mengurangi varians prediksi tunggal",
                "Tujuan": "Peningkatan stabilitas & kreativitas aplikasi web (UAP)",
            },
        ]
    )
    st.dataframe(log_df, use_container_width=True, hide_index=True)
