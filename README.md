# Klasifikasi Citra Ikan Patin, Gabus, dan Lele Menggunakan SVM

Tugas Proyek Mata Kuliah **Pengenalan Pola**  
**Nama:** Excel Tri Dermawan  
**NIM:** 12450111812  
**Kelas:** TIF 5E  
**Dosen Pengampu:** FITRI INSANI, S.T., M.Kom.

---

## Ringkasan Proyek

Proyek ini membangun sistem klasifikasi citra tiga jenis ikan air tawar (**Patin**, **Gabus**, dan **Lele**) menggunakan algoritma **Support Vector Machine (SVM)** dengan strategi multi-kelas *One-vs-One*.

Setiap citra ikan dipisahkan terlebih dahulu dari latar belakangnya (segmentasi), diselaraskan orientasinya, lalu diekstrak menjadi **16 fitur** yang terdiri dari:
- **4 Fitur Warna HSV:** `mean_h`, `mean_s`, `mean_v`, `std_v`
- **4 Fitur Tekstur GLCM (8-level, rata-rata 4 arah 0°, 45°, 90°, 135°):** `glcm_contrast`, `glcm_dissimilarity`, `glcm_homogeneity`, `glcm_correlation`
- **8 Fitur Bentuk / Gradien HOG (8 bin orientasi 0°–180°):** `hog_0` s.d. `hog_7`

Implementasi solver SVM (SMO + Platt Scaling) dibuat langsung menggunakan NumPy agar tetap berjalan stabil di Windows 11 tanpa kendala pemblokiran library biner pihak ketiga. Selain skrip pelatihan dan evaluasi, proyek ini juga dilengkapi aplikasi desktop sederhana berbasis Tkinter + OpenCV untuk menguji foto maupun tangkapan kamera secara langsung.

---

## Ringkasan Dataset & Hasil Evaluasi

- **Total Dataset:** 201 citra (`patin`: 57, `gabus`: 60, `lele`: 84) yang terdiri dari 184 foto primer (kamera Redmi C67) dan 17 foto tambahan dari internet.
- **Dataset Unik (setelah cek duplikat):** 169 citra unik (`patin`: 53, `gabus`: 32, `lele`: 84).
- **Model Terbaik:** SVM Kernel RBF (`C = 10.0`, `gamma = 0.015625`, 50 Support Vectors).

| Skema Pengujian | Jumlah Data Uji | Akurasi | Macro F1-Score |
| :--- | :---: | :---: | :---: |
| Stratified 5-Fold CV (Dataset Unik) | 169 | **98,82%** | **98,35%** |
| Stratified 5-Fold CV (Dataset Total) | 201 | **100,00%** | **100,00%** |
| Out-of-Fold 17 Foto Internet (8 vs 16 Fitur) | 17 | 76,47% → **100,00%** | - |
| Stratified Hold-Out 80/20 (Dataset Total) | 40 | **100,00%** | **100,00%** |
| Stratified Hold-Out 80/20 (Dataset Unik) | 34 | **97,06%** | **97,54%** |

---

## Struktur Folder

```text
Klasifikasi Ikan SVM/
├── dataset/                             # Citra mentah (patin, gabus, lele)
├── dataset_sam_compressed/              # Citra tersegmentasi PNG transparan (<= 1200 px)
├── models/
│   └── svm_fish_model.json              # Bobot model SVM RBF 16 fitur terlatih
├── hasil/
│   ├── baseline_hsv_glcm_8fitur.xlsx    # Hasil ekstraksi 8 fitur baseline (rumus Excel)
│   ├── fitur_16_hsv_glcm_hog.xlsx       # Hasil ekstraksi 16 fitur (HSV + GLCM + HOG)
│   └── evaluasi_svm/                    # Grafik evaluasi, JSON metrik, & Excel laporan
├── laporan/
│   ├── Laporan_Proyek_Klasifikasi_Ikan_SVM.md
│   ├── Laporan_Proyek_Klasifikasi_Ikan_SVM.html
│   └── bukti_log_eksekusi.txt           # Log hasil eksekusi program
├── check_dataset.py                     # Cek jumlah sampel per kelas
├── check_image_quality.py               # Cek apakah seluruh citra terbaca normal
├── prepare_dataset_formats.py           # Konversi format gambar (.avif/.jfif) ke .jpg
├── sam_segment_fish_full_dataset.py     # Segmentasi background ikan (SAM / GrabCut)
├── compress_sam_dataset.py              # Kompresi ukuran citra tersegmentasi
├── fish_features.py                     # Modul ekstraksi fitur HSV, GLCM, HOG & segmentasi
├── extract_hsv_glcm_8fitur.py           # Ekstraksi 8 fitur baseline ke Excel & CSV
├── svm_core.py                          # Implementasi inti Multi-class SVM (SMO)
├── train_svm_model.py                   # Training, Grid Search, K-Fold, grafik & Excel
├── app_deteksi_ikan.py                  # Aplikasi desktop deteksi ikan (upload & kamera)
├── run_semua.bat                        # Shortcut jalankan pipeline dari awal sampai akhir
├── run_app.bat                          # Shortcut membuka aplikasi desktop
└── requirements.txt                     # Daftar library Python yang dibutuhkan
```

> Catatan: Folder `dataset_sam_v2/`, file model `sam2.1_b.pt`, dan `.venv/` tidak diunggah ke repositori karena ukurannya melebihi batas file GitHub.

---

## Cara Menjalankan Proyek

1. **Siapkan environment Python dan install library:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Jalankan pengecekan dataset dan pelatihan SVM:**
   ```bash
   python check_dataset.py
   python check_image_quality.py
   python extract_hsv_glcm_8fitur.py
   python train_svm_model.py
   ```
   Atau jalankan `run_semua.bat` untuk mengeksekusi seluruh tahapan secara berurutan.

3. **Buka aplikasi deteksi ikan (upload foto / kamera):**
   ```bash
   python app_deteksi_ikan.py
   ```
   Atau klik dua kali `run_app.bat`.
