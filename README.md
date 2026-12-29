# 🐟 Klasifikasi Citra Spesies Ikan Air Tawar (SylFishBD) — UAP Pembelajaran Mesin 2026

Repositori proyek **Ujian Akhir Praktikum (UAP) Pembelajaran Mesin 2026** Laboratorium Informatika, Universitas Muhammadiyah Malang (Tema: **Farm / Perikanan — CLASS J**).

Aplikasi ini mengklasifikasikan **9 spesies ikan air tawar** dari citra pasar nyata menggunakan dua pendekatan Deep Learning berbeda (**Custom CNN** dan **MobileNetV2 Transfer Learning + Fine-Tuning**), dilengkapi fitur **Ensemble Soft-Voting**, dashboard evaluasi interaktif, serta deployment berbasis **Streamlit & PDM** sesuai seluruh materi **Modul 1–6**.

---

## a. Deskripsi Proyek

### Latar Belakang
Identifikasi spesies ikan air tawar secara manual di lingkungan pasar atau budidaya perikanan (*aquaculture*) sering kali memakan waktu dan rentan kesalahan karena kemiripan morfologi antarspesies serta kondisi pencahayaan dan latar belakang yang tidak terkontrol (nampan es, pantulan air, tangan penjual). Teknologi *Computer Vision* berbasis *Deep Learning* dapat membantu mengotomatisasi identifikasi spesies ikan secara cepat dan akurat untuk mendukung manajemen stok, sortir hasil panen, maupun edukasi perikanan.

### Tujuan Pengembangan
1. Menerapkan alur kerja *Deep Learning* end-to-end sesuai **Modul 1–6**: EDA, pembersihan citra korup, *stratified split*, *data augmentation*, regularisasi, *transfer learning*, *fine-tuning*, hingga *web deployment*.
2. Membangun dan membandingkan kinerja minimal **2 model Deep Learning berbeda**:
   - **Model 1**: Custom CNN dibangun dari nol (*from scratch*).
   - **Model 2**: MobileNetV2 menggunakan *Transfer Learning (Network Surgery)* dan *Fine-Tuning*.
3. Menyediakan aplikasi web interaktif berbasis **Streamlit** yang memungkinkan prediksi real-time (termasuk mode *Ensemble Soft-Voting* dan perbandingan *side-by-side*) serta visualisasi evaluasi model.

### Dataset
- **Nama Dataset**: SylFishBD — *Freshwater Fish Dataset from Sylhet, Bangladesh*
- **Sumber**: [Kaggle — shakibabsar42/sylfishbd](https://www.kaggle.com/datasets/shakibabsar42/sylfishbd)
- **Jumlah Data**: **9.075 citra RGB** berukuran standar 500 × 500 piksel (memenuhi syarat UAP minimal 5.000 citra).
- **Jumlah Kelas**: **9 spesies ikan air tawar** (memenuhi syarat UAP minimal 3 kelas target).
- **Pembagian Data**: *Stratified Split* **70% Training / 15% Validation / 15% Test** (mencegah *data leakage*).

---

## b. Langkah-langkah Instalasi & Penggunaan

### 1. Clone Repositori
```bash
git clone https://github.com/Nauval09/uap-pembelajaran-mesin-farm.git
cd uap-pembelajaran-mesin-farm
```

### 2. Instalasi Dependensi (Menggunakan PDM — Modul 6)
Pastikan Python `>=3.10,<3.13` dan PDM sudah terinstal:
```bash
pdm install
```

Atau menggunakan `pip` di dalam *virtual environment*:
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Training Model di Google Colab (GPU T4)
1. Unggah atau buka `notebooks/train_sylfishbd.ipynb` di **Google Colab**.
2. Aktifkan GPU melalui menu **Runtime → Change runtime type → T4 GPU**.
3. Jalankan seluruh sel (*Run all*). Notebook akan mengunduh dataset SylFishBD otomatis via `kagglehub`, melatih Custom CNN dan MobileNetV2, mengevaluasi kedua model, lalu mengunduh file `uap_artifacts.zip`.
4. Ekstrak isi `uap_artifacts.zip` (berisi folder `models/` dan `assets/`) ke folder root proyek ini.
5. *(Opsional)* Perbarui angka metrik pada `README.md` secara otomatis:
   ```bash
   python scripts/update_readme_metrics.py
   ```

### 4. Menjalankan Aplikasi Web Streamlit
Menggunakan PDM:
```bash
pdm run app
```
Atau langsung via Streamlit:
```bash
streamlit run src/app.py
```
Aplikasi akan terbuka di browser pada `http://localhost:8501`.

---

## c. Deskripsi Model

### Model 1 — Custom CNN (*From Scratch*) [Modul 3 & Modul 4]
Dibangun dari awal dengan input `224 × 224 × 3`:
- **Built-in Preprocessing & Augmentasi**: `RandomFlip("horizontal")`, `RandomRotation(0.10)`, `RandomZoom(0.15)`, `RandomContrast(0.10)` (hanya aktif saat training) diikuti `Rescaling(1./255)`.
- **Feature Extractor**: 4 blok konvolusi (`Conv2D` 32 → 64 → 128 → 256 dengan kernel `3×3`, `padding="same"`, `ReLU`) + `BatchNormalization` + `MaxPooling2D(2×2)`.
- **Classifier Head**: `GlobalAveragePooling2D` → `Dense(256, ReLU, L2=1e-4)` → `Dropout(0.4)` → `Dense(9, softmax)`.
- **Training Setup**: Optimizer `Adam(lr=1e-3)`, loss `sparse_categorical_crossentropy`, callbacks `EarlyStopping(patience=5, restore_best_weights=True)` dan `ReduceLROnPlateau(factor=0.5, patience=3)`.

### Model 2 — MobileNetV2 (*Transfer Learning + Fine-Tuning*) [Modul 5]
Memanfaatkan bobot *pre-trained* **ImageNet** melalui dua tahap:
- **Tahap 1 — Feature Extraction (Network Surgery)**:
  - `MobileNetV2(weights="imagenet", include_top=False)` dibekukan (`trainable = False`).
  - Normalisasi piksel `[-1, 1]` menggunakan `Rescaling(1./127.5, offset=-1.0)` (built-in di dalam model agar aman dan konsisten saat deployment).
  - Classifier head: `GlobalAveragePooling2D` → `Dense(256, ReLU, L2=1e-4)` → `Dropout(0.3)` → `Dense(9, softmax)`.
  - Dilatih dengan `Adam(lr=1e-3)` + `EarlyStopping` + `ReduceLROnPlateau`.
- **Tahap 2 — Fine-Tuning**:
  - Membuka (*unfreeze*) **30 layer terakhir** `MobileNetV2`, sementara seluruh layer `BatchNormalization` tetap dibekukan agar statistik batch tidak rusak (Modul 5).
  - Dikompilasi ulang dengan *learning rate* kecil `Adam(lr=1e-5)` untuk adaptasi fitur spesifik spesies ikan.

### Fitur Peningkatan Akurasi — Ensemble Soft-Voting (UAP)
Pada aplikasi web Streamlit, pengguna juga dapat memilih mode **Ensemble Soft-Voting** yang menggabungkan distribusi probabilitas kedua model (`0.35 × P_CNN + 0.65 × P_MobileNetV2`) untuk meningkatkan stabilitas prediksi.

---

## d. Hasil dan Analisis

<!-- METRICS_TABLE_START -->
| Model | Test Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | Test Loss | Total Params | Ukuran (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Custom CNN (From Scratch) | **80.69%** | 89.22% | 77.80% | 81.03% | 0.6953 | 458,441 | 5.33 |
| MobileNetV2 (Transfer Learning + Fine-Tuning) | **98.46%** | 98.56% | 98.38% | 98.47% | 0.0975 | 2,588,233 | 24.51 |

![Perbandingan Model](assets/model_comparison.png)
<!-- METRICS_TABLE_END -->

### Visualisasi Evaluasi

#### 1. Distribusi Dataset & Contoh Citra
| Distribusi Kelas (Train / Val / Test) | Contoh 9 Spesies Ikan SylFishBD |
| :---: | :---: |
| ![Distribusi Kelas](assets/class_distribution.png) | ![Contoh Citra](assets/sample_images.png) |

#### 2. Kurva Training & Validasi (Accuracy & Loss)
| Custom CNN (From Scratch) | MobileNetV2 (Transfer Learning + Fine-Tuning) |
| :---: | :---: |
| ![CNN History](assets/cnn_history.png) | ![MobileNetV2 History](assets/mobilenetv2_history.png) |

#### 3. Confusion Matrix (Test Set — 1.362 Citra)
| Custom CNN | MobileNetV2 |
| :---: | :---: |
| ![CNN Confusion Matrix](assets/cnn_confusion_matrix.png) | ![MobileNetV2 Confusion Matrix](assets/mobilenetv2_confusion_matrix.png) |

#### 4. Prediksi 10 Sampel Acak Test Set
![Sampel Prediksi](assets/sample_predictions.png)

### Analisis Singkat
1. **Transfer Learning vs From Scratch**: MobileNetV2 (*pre-trained* ImageNet) telah memiliki representasi ekstraksi fitur tepi, sisik, warna, dan tekstur yang kaya sehingga konvergen jauh lebih cepat dan umumnya menghasilkan akurasi & F1-score lebih tinggi dibandingkan Custom CNN yang belajar dari bobot acak.
2. **Dampak Fine-Tuning & Anti-Overfitting**: Membuka 30 layer terakhir MobileNetV2 dengan `lr=1e-5` (sambil membekukan `BatchNormalization`) meningkatkan daya diskriminasi antarspesies ikan yang mirip tanpa menyebabkan *overfitting*, didukung oleh *Data Augmentation*, *Dropout*, *L2 Regularization*, dan *EarlyStopping*.
3. **Efisiensi Deployment**: Kedua model memiliki ukuran file ringan (Custom CNN ~5 MB, MobileNetV2 ~14 MB) sehingga sangat ideal untuk di-deploy secara publik ke **Streamlit Community Cloud**.

---

## e. Tautan Demo Langsung

- **Streamlit Community Cloud**: [https://sylfishbd-fish-classifier.streamlit.app](https://sylfishbd-fish-classifier.streamlit.app)
- **Repositori GitHub**: [https://github.com/Nauval09/uap-pembelajaran-mesin-farm](https://github.com/Nauval09/uap-pembelajaran-mesin-farm)

---

## Struktur Direktori Proyek

```text
uap-pembelajaran-mesin-farm/
├── .streamlit/
│   └── config.toml                 # Tema UI/UX Streamlit
├── assets/                         # Grafik EDA, kurva training, confusion matrix (.png)
├── models/                         # Model (.keras), class_names.json, evaluation_metrics.json
├── notebooks/
│   └── train_sylfishbd.ipynb       # Notebook training Google Colab (Modul 1–5)
├── scripts/
│   └── update_readme_metrics.py    # Script otomatis update tabel metrik README.md
├── src/
│   ├── app.py                      # Aplikasi web utama Streamlit (Modul 6)
│   └── utils.py                    # Utilitas pemuatan model, preprocessing & ensemble
├── pyproject.toml                  # Konfigurasi proyek & dependensi PDM (Modul 6)
├── requirements.txt                # Dependensi untuk Streamlit Community Cloud
└── README.md                       # Dokumentasi lengkap proyek UAP
```
