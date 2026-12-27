# Klasifikasi Penyakit Paru pada Citra Chest X-Ray

Klasifikasi citra chest X-ray ke 4 kelas (COVID, Lung_Opacity, Normal, Viral Pneumonia) dengan **MobileNetV2** dan **DenseNet121** (transfer learning), dijelaskan dengan **Grad-CAM**, dan disajikan lewat aplikasi web **Streamlit**.

> Proyek edukasi (Final Exam Machine Learning, Lab Informatika UMM). Bukan alat diagnosis medis.

**Live demo:** `TBD - isi link Streamlit Community Cloud setelah deploy`

## 1. Project Description
**Latar belakang.** Citra chest X-ray adalah pemeriksaan pencitraan yang umum untuk melihat kondisi paru, tetapi membedakan COVID-19, kekeruhan paru (lung opacity), pneumonia virus, dan paru normal secara visual membutuhkan keahlian dan waktu. Proyek ini mengkaji seberapa jauh dua model CNN yang ringan dapat mengklasifikasikan keempat kondisi tersebut, serta memeriksa bagian citra yang memengaruhi prediksi model.

**Tujuan.**
1. Membangun klasifikasi 4 kelas citra chest X-ray dengan dua model transfer learning.
2. Membandingkan MobileNetV2 dan DenseNet121 pada test set yang sama dengan accuracy dan macro-F1.
3. Menjelaskan prediksi dengan Grad-CAM, lalu menyajikan semuanya dalam aplikasi web.

**Dataset.** [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) (Kaggle). Hanya folder `images` yang dipakai; folder `masks` tidak digunakan.

| Tahap | COVID | Lung_Opacity | Normal | Viral Pneumonia | Total |
|---|---|---|---|---|---|
| Dataset asli | 3.616 | 6.012 | 10.192 | 1.345 | 21.165 |
| Dipakai (maks. 1.500 per kelas) | 1.500 | 1.500 | 1.500 | 1.345 | 5.845 |

Split stratified 70/15/15: train 4.091, validation 877, test 877 gambar asli. Augmentasi hanya pada train, yaitu 109 gambar untuk kelas Viral Pneumonia (rasio asli:augmentasi 1:0,12, di bawah batas 1:4), sehingga train akhir 4.200 gambar dengan kelas seimbang. Augmentasi dilakukan setelah split dan tanpa flip horizontal.

## 2. Installation Steps
**Menjalankan web (lokal)**
```bash
git clone <URL-REPO-ANDA>
cd chest-xray-final-exam
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Atau dengan PDM: `pdm install` lalu `pdm run streamlit run app.py`. Model dilatih dengan TensorFlow 2.21 / Keras 3.15, jadi gunakan TensorFlow 2.21 atau lebih baru agar file `.keras` terbaca.

**Menjalankan training (Google Colab)**
1. Buka `source_code/Final_Exam_of_Machine_Learning.ipynb` di Colab dan pilih runtime GPU.
2. Jalankan semua sel. Dataset diunduh otomatis lewat `kagglehub`.
3. Unduh arsip hasil dari sel 12, lalu salin `model/` dan `assets/` ke repo.

**Tes:** `pip install pytest && pytest`

## 3. Model Description
| | MobileNetV2 | DenseNet121 |
|---|---|---|
| Bobot awal | ImageNet | ImageNet |
| Strategi | base di-freeze, hanya head dilatih | base di-freeze, hanya head dilatih |
| Head | GAP -> Dropout(0,3) -> Dense(4, softmax) | GAP -> Dropout(0,3) -> Dense(4, softmax) |
| Parameter total | 2.263.108 | 7.041.604 |
| Parameter dilatih | 5.124 | 4.100 |
| Ukuran file | 9,68 MB | 29,71 MB |
| Layer Grad-CAM | `out_relu` | `relu` |

Konfigurasi training identik: Adam (lr 1e-3), batch 32, maksimal 20 epoch, EarlyStopping (val_loss, patience 5), ReduceLROnPlateau, seed 42, input 224x224 RGB, `preprocess_input` masing-masing model.

- **MobileNetV2** memakai depthwise separable convolution dan blok inverted residual dengan linear bottleneck, sehingga ringan.
- **DenseNet121** memakai dense block: tiap layer menerima gabungan fitur dari semua layer sebelumnya, sehingga fitur dapat dipakai ulang tetapi model lebih besar.

## 4. Results and Analysis
Seluruh angka dihitung pada test set yang sama (877 gambar: 225 COVID, 225 Lung_Opacity, 225 Normal, 202 Viral Pneumonia).

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Waktu training | Prediksi/gambar |
|---|---|---|---|---|---|---|
| **MobileNetV2** | 0,8666 | 0,8693 | 0,8699 | **0,8692** | 348 dtk | 12,0 ms |
| DenseNet121 | 0,8609 | 0,8652 | 0,8641 | 0,8636 | 569 dtk | 30,5 ms |

Waktu prediksi sudah termasuk pemuatan data, dan training dilakukan pada GPU Colab.

**Per kelas (F1 / recall)**

| Kelas | MobileNetV2 | DenseNet121 |
|---|---|---|
| COVID | 0,851 / 0,836 | 0,842 / 0,840 |
| Lung_Opacity | 0,815 / 0,796 | 0,804 / 0,764 |
| Normal | 0,828 / 0,853 | 0,826 / 0,867 |
| Viral Pneumonia | 0,983 / 0,995 | 0,983 / 0,985 |

**Grafik** (`assets/evaluation/`): `mobilenetv2_curves.png`, `densenet121_curves.png`, `mobilenetv2_confusion_matrix.png`, `densenet121_confusion_matrix.png`, `per_class_recall_comparison.png`, dan contoh Grad-CAM `gradcam_*_correct.png` serta `gradcam_*_wrong.png`.

### Analisis
1. **Perbandingan model.** MobileNetV2 unggul tipis (macro-F1 0,8692 vs 0,8636). Selisih accuracy hanya 5 dari 877 gambar (760 vs 755 benar), dan interval kepercayaan 95% (Wilson) saling tumpang tindih: [0,843; 0,888] dan [0,836; 0,882]. Jadi perbedaannya belum dapat dianggap bermakna secara statistik. MobileNetV2 lebih ringan (sekitar sepertiga parameter), lebih cepat, dan file-nya lebih kecil.
2. **Kelas termudah dan tersulit.** Viral Pneumonia hampir sempurna pada kedua model (F1 0,983). Lung_Opacity paling sulit (F1 0,815 dan 0,804). Kesalahan terbanyak terjadi di antara COVID, Lung_Opacity, dan Normal. Contohnya Lung_Opacity yang diprediksi Normal (27 pada MobileNetV2, 28 pada DenseNet121).
3. **False negative COVID.** MobileNetV2 melewatkan 37 dari 225 gambar COVID (16,4%) dan DenseNet121 melewatkan 36 (16,0%). Gambar tersebut terutama diprediksi sebagai Normal atau Lung_Opacity.
4. **Kurva training.** Kedua model belum overfit berat, tetapi masih ada celah. Pada MobileNetV2 accuracy train sekitar 0,90 dan validasi sekitar 0,86, dengan val loss mendatar sejak sekitar epoch 11. Pada DenseNet121 akurasi validasi malah sedikit di atas train; ini wajar karena dropout aktif saat training, dan base yang di-freeze membatasi kapasitas. Kedua model berhenti di batas 20 epoch dengan epoch terbaik ke-18, jadi early stopping tidak terpicu.
5. **Grad-CAM.** Pada beberapa contoh, heatmap berada di area paru yang masuk akal. Namun pada contoh lain heatmap condong ke bagian non-paru, misalnya penanda sisi "L" di sudut gambar (DenseNet121, Lung_Opacity benar dengan keyakinan 69%), tepi gambar (DenseNet121, Viral Pneumonia), atau bingkai hitam di sekitar film (DenseNet121, salah prediksi). Ini mengindikasikan model sebagian mengandalkan penanda atau artefak, bukan hanya struktur paru. Hasil ini berdasarkan beberapa contoh saja dan Grad-CAM beresolusi kasar (7x7), jadi perlu dibaca sebagai indikasi, bukan bukti.
6. **Overconfidence.** Contoh salah prediksi yang ditampilkan memiliki keyakinan 95-99%. Contoh ini dipilih dari yang berkeyakinan tertinggi, tetapi tetap menunjukkan probabilitas softmax tidak boleh dibaca sebagai peluang yang terkalibrasi.

### Keterbatasan
- Tidak ada ID pasien, sehingga kebocoran antar-split (gambar pasien yang sama di train dan test) tidak bisa diperiksa dan skor test berpotensi terlalu optimistis.
- Jumlah per kelas dibatasi, sehingga prevalensi test tidak mencerminkan kondisi klinis.
- Dataset gabungan beberapa sumber; kesempurnaan pada Viral Pneumonia bisa berasal dari perbedaan sumber gambar, bukan hanya ciri penyakit (hipotesis, belum diuji).
- Hanya head yang dilatih (tanpa fine-tuning), satu kali training dengan satu seed, dan hanya evaluasi internal tanpa validasi eksternal.

**Pengembangan lanjut:** fine-tuning lapisan atas base, class weight atau focal loss, split per pasien bila ID tersedia, kalibrasi probabilitas, ensemble, dan validasi pada dataset eksternal.

## 5. Live Demo Link
`TBD`

## Fitur Web
Pilih model, unggah gambar atau pakai gambar contoh, prediksi dengan probabilitas 4 kelas, Grad-CAM berdampingan dengan citra asli, dan tab perbandingan model. Hanya satu model dimuat ke memori pada satu waktu.

## Struktur Project
```
.
├── app.py                      # titik masuk Streamlit
├── src/cxr_app/                # config, preprocessing, gradcam, model_loader, ui
├── source_code/                # notebook training (Final_Exam_of_Machine_Learning.ipynb)
├── model/                      # mobilenetv2.keras, densenet121.keras, class_names.json
├── assets/evaluation/          # metrics.json, grafik, manifest.csv, test_predictions.csv
├── assets/samples/             # gambar contoh untuk web
├── tests/
├── .streamlit/config.toml
├── .devcontainer/
├── requirements.txt
└── pyproject.toml
```

## Teknologi
Python, TensorFlow/Keras, scikit-learn, Streamlit, Altair, Matplotlib, Pandas.

## Referensi
- M. E. H. Chowdhury et al., "Can AI help in screening Viral and COVID-19 pneumonia?", *IEEE Access*, vol. 8, 2020.
- T. Rahman et al., "Exploring the effect of image enhancement techniques on COVID-19 detection using chest X-ray images", *Computers in Biology and Medicine*, vol. 132, 2021.
- M. Sandler et al., "MobileNetV2: Inverted Residuals and Linear Bottlenecks", *CVPR*, 2018.
- G. Huang et al., "Densely Connected Convolutional Networks", *CVPR*, 2017.
- R. R. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization", *ICCV*, 2017.

## Kontributor
Widya Kusuma
#   c h e s t - x r a y - l u n g - d i s e a s e - c l a s s i f i c a t i o n  
 