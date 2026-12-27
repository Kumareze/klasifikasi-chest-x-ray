# 🫁 Chest X-Ray Lung Disease Classification

### Klasifikasi Penyakit Paru dengan Deep Learning dan Grad-CAM

![Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg) ![Python](https://img.shields.io/badge/python-3.11-blue.svg) ![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21+-orange.svg)

<p align="center">
  <img src="https://img.shields.io/badge/Accuracy-86.7%25-brightgreen" alt="Accuracy">
  <img src="https://img.shields.io/badge/Models-2-blue" alt="Models">
  <img src="https://img.shields.io/badge/Classes-4-purple" alt="Classes">
</p>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Models Architecture](#️-models-architecture)
- [Performance Comparison](#-performance-comparison)
- [Error Analysis](#-error-analysis)
- [Key Features](#-key-features)
- [Installation](#-installation)
- [Usage](#-usage)
- [Live Demo](#-live-demo)
- [Project Structure](#-project-structure)
- [Technologies Used](#️-technologies-used)
- [Contributors](#-contributors)

---

## 🎯 Overview

Proyek ini mengklasifikasikan citra chest X-ray ke 4 kelas: **COVID**, **Lung Opacity**, **Normal**, dan **Viral Pneumonia**. Dua model transfer learning dibandingkan, lalu prediksinya dijelaskan dengan Grad-CAM.

### 🎓 Academic Context

- **Course**: Machine Learning, Semester 7
- **Institution**: Universitas Muhammadiyah Malang
- **Project Type**: Final Exam

### 🌟 Project Highlights

- ✅ MobileNetV2 dan DenseNet121
- ✅ Explainable AI dengan Grad-CAM
- ✅ Web interaktif yang ramah orang awam
- ✅ Perbandingan dua model pada satu gambar

> Proyek edukasi, bukan alat diagnosis medis.

---

## 📊 Dataset

- **Source**: [Kaggle - COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database)
- **Original images**: 21.165
- **Used images**: 5.845 (maksimal 1.500 per kelas)
- **Input size**: 224x224 RGB
- Hanya folder `images` yang dipakai, folder `masks` tidak.

### Class Distribution

| Class | Train | Validation | Test | Total |
|---|---|---|---|---|
| **COVID** | 1.050 | 225 | 225 | 1.500 |
| **Lung Opacity** | 1.050 | 225 | 225 | 1.500 |
| **Normal** | 1.050 | 225 | 225 | 1.500 |
| **Viral Pneumonia** | 941 | 202 | 202 | 1.345 |
| **Total** | 4.091 | 877 | 877 | **5.845** |

### ⚖️ Class Imbalance Handling

Augmentasi hanya pada train: 109 gambar Viral Pneumonia (rotasi, zoom, geser, brightness, contrast, tanpa flip). Train akhir 4.200 gambar.

---

## 🏗️ Models Architecture

Kedua model memakai bobot ImageNet dengan base di-freeze. Hanya head yang dilatih.

### 1️⃣ MobileNetV2

```
Input (224x224x3)
    ↓
MobileNetV2 base (ImageNet, frozen)
    ↓
GlobalAveragePooling2D → Dropout(0.3)
    ↓
Dense(4, softmax)
```

- Total parameters: 2.263.108 (dilatih 5.124)
- Depthwise separable convolution, ringan dan cepat

### 2️⃣ DenseNet121

```
Input (224x224x3)
    ↓
DenseNet121 base (ImageNet, frozen)
    ↓
GlobalAveragePooling2D → Dropout(0.3)
    ↓
Dense(4, softmax)
```

- Total parameters: 7.041.604 (dilatih 4.100)
- Dense connectivity, fitur dipakai ulang antar-layer

**Training:** Adam (lr 0.001), batch 32, 20 epoch, EarlyStopping, ReduceLROnPlateau, seed 42.

---

## 📊 Performance Comparison

### 🏆 Overall

| Model | Accuracy | Precision | Recall | F1-Score | Size | Training Time |
|---|---|---|---|---|---|---|
| **MobileNetV2** | **86,66%** | **86,93%** | **86,99%** | **86,92%** | 9,68 MB | 348 s |
| DenseNet121 | 86,09% | 86,52% | 86,41% | 86,36% | 29,71 MB | 569 s |

Precision, recall, dan F1 adalah macro average pada 877 gambar uji.

```
MobileNetV2  ███████████████████████████████████  86.7%
DenseNet121  ██████████████████████████████████▊  86.1%
```

Selisihnya hanya 5 gambar. Interval kepercayaan 95% keduanya tumpang tindih, sehingga belum bermakna secara statistik.

### 🎯 Per-Class Performance

| Class | MobileNetV2 (P / R / F1) | DenseNet121 (P / R / F1) |
|---|---|---|
| COVID | 0,87 / 0,84 / 0,85 | 0,84 / 0,84 / 0,84 |
| Lung Opacity | 0,84 / 0,80 / 0,82 | 0,85 / 0,76 / 0,80 |
| Normal | 0,80 / 0,85 / 0,83 | 0,79 / 0,87 / 0,83 |
| Viral Pneumonia | 0,97 / 1,00 / 0,98 | 0,98 / 0,99 / 0,98 |

![Recall per kelas](assets/evaluation/per_class_recall_comparison.png)

### 💻 Accuracy and Loss

#### MobileNetV2
![Kurva MobileNetV2](assets/evaluation/mobilenetv2_curves.png)

#### DenseNet121
![Kurva DenseNet121](assets/evaluation/densenet121_curves.png)

---

## 🔍 Error Analysis

### Confusion Patterns

| Sebenarnya → Prediksi | MobileNetV2 | DenseNet121 |
|---|---|---|
| Lung Opacity → Normal | 27 | 28 |
| Lung Opacity → COVID | 19 | 24 |
| COVID → Normal | 19 | 21 |
| Normal → Lung Opacity | 18 | 16 |
| COVID → Lung Opacity | 17 | 15 |
| **Total salah** | **117** | **122** |

### Confusion Matrix

![Confusion matrix MobileNetV2](assets/evaluation/mobilenetv2_confusion_matrix.png)
![Confusion matrix DenseNet121](assets/evaluation/densenet121_confusion_matrix.png)

### Grad-CAM

| MobileNetV2 (benar) | MobileNetV2 (salah) |
|---|---|
| ![benar](assets/evaluation/gradcam_mobilenetv2_correct.png) | ![salah](assets/evaluation/gradcam_mobilenetv2_wrong.png) |

| DenseNet121 (benar) | DenseNet121 (salah) |
|---|---|
| ![benar](assets/evaluation/gradcam_densenet121_correct.png) | ![salah](assets/evaluation/gradcam_densenet121_wrong.png) |

**Key insights**

1. Lung Opacity adalah kelas tersulit.
2. COVID terlewat 16,4% (MobileNetV2) dan 16,0% (DenseNet121).
3. Pada beberapa contoh, model memperhatikan penanda huruf, tepi, atau bingkai gambar, bukan paru.
4. Contoh salah prediksi berkeyakinan 95-99%, jadi probabilitas model tidak boleh dibaca sebagai kepastian.

### Strengths & Weaknesses

| Model | ✅ Strengths | ⚠️ Weaknesses |
|---|---|---|
| **MobileNetV2** | F1 tertinggi, ringan, 12 ms per gambar | Tanpa fine-tuning |
| **DenseNet121** | Recall Normal dan COVID sedikit lebih tinggi | Lebih besar, 30,5 ms per gambar |

**Keterbatasan:** tidak ada ID pasien, prevalensi data uji tidak realistis, dataset gabungan banyak sumber, satu seed, tanpa validasi eksternal.

---

## 🎨 Key Features

- 🖼️ **Coba Deteksi**: unggah gambar atau pakai contoh, lengkap dengan probabilitas dan Grad-CAM
- 📊 **Bandingkan Model**: satu gambar, dua model berdampingan
- 📈 **Hasil Evaluasi**: metrik, confusion matrix, dan kurva training dengan penjelasan awam

---

## 🚀 Installation

**Prerequisites:** Python 3.11 atau 3.12, RAM 4 GB+, GPU hanya untuk training.

```bash
git clone https://github.com/Kumareze/klasifikasi-chest-x-ray.git
cd klasifikasi-chest-x-ray
pip install -r requirements.txt
```

Model sudah tersedia di folder `model/`.

---

## 💻 Usage

```bash
streamlit run app.py
```

Aplikasi terbuka di `http://localhost:8501`. Untuk training ulang, jalankan `source_code/Final_Exam_of_Machine_Learning.ipynb` di Google Colab dengan GPU. Tes: `pip install pytest && pytest`.

### Example Code

```python
from PIL import Image
from tensorflow.keras.models import load_model
from src.cxr_app.config import CLASS_NAMES
from src.cxr_app.preprocessing import get_preprocess_fn, prepare_image

model = load_model("model/mobilenetv2.keras", compile=False)
_, batch = prepare_image(Image.open("assets/samples/Normal.png"), get_preprocess_fn("mobilenet_v2"))
probs = model.predict(batch)[0]
print(CLASS_NAMES[probs.argmax()], f"{probs.max():.2%}")
```

---

## 🌐 Live Demo

Link demo: `TBD - isi setelah deploy di Streamlit Community Cloud`

---

## 📁 Project Structure

```
klasifikasi-chest-x-ray/
├── app.py                  # Aplikasi Streamlit
├── src/cxr_app/            # config, preprocessing, gradcam, model_loader, ui
├── source_code/            # Notebook training
├── model/                  # mobilenetv2.keras, densenet121.keras
├── assets/evaluation/      # Metrik dan grafik
├── assets/samples/         # Gambar contoh
├── tests/
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

## 🛠️ Technologies Used

![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-orange?logo=tensorflow) ![Keras](https://img.shields.io/badge/Keras-3-red?logo=keras) ![Streamlit](https://img.shields.io/badge/Streamlit-1.50+-red?logo=streamlit) ![NumPy](https://img.shields.io/badge/NumPy-blue?logo=numpy) ![Pandas](https://img.shields.io/badge/Pandas-darkblue?logo=pandas) ![scikit-learn](https://img.shields.io/badge/scikit--learn-orange?logo=scikitlearn)

---

## 📈 Future Improvements

1. Fine-tuning lapisan atas base model
2. Kalibrasi probabilitas dan ensemble
3. Validasi pada dataset eksternal

---

## 📚 References

- M. E. H. Chowdhury et al. (2020). *Can AI help in screening Viral and COVID-19 pneumonia?* IEEE Access.
- M. Sandler et al. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* CVPR.
- G. Huang et al. (2017). *Densely Connected Convolutional Networks.* CVPR.
- R. R. Selvaraju et al. (2017). *Grad-CAM.* ICCV.

---

## 👥 Contributors

- **Widya Kusuma** ([@Kumareze](https://github.com/Kumareze)): training model, aplikasi web, dokumentasi

---

## 📊 Quick Stats

| Metric | Value |
|---|---|
| 🎯 Best Accuracy | 86,7% (MobileNetV2) |
| 🏆 Best Macro F1 | 0,869 (MobileNetV2) |
| 📦 Models Trained | 2 |
| 🫁 Classes | 4 |
| 📸 Images Used | 5.845 |
