# Dokumentasi Perubahan, Pengembangan Excel Manual, dan Hasil Validasi

**Proyek:** Penerapan Support Vector Machine (SVM) untuk Klasifikasi Citra Ikan Patin, Gabus, dan Lele  
**Tanggal Pembaruan:** 4 Desember 2026  

---

## 1. Ringkasan Prinsip Pengembangan

1. **Seluruh 16 Fitur Asli Project Dipertahankan 100% (Tidak Diubah atau Dikurangi):**
   - **4 Fitur Warna HSV** (`mean_h`, `mean_s`, `mean_v`, `std_v`) pada piksel *foreground* (`canvas_mask = True`) setelah *alignment* sumbu utama dan normalisasi kanvas $256 \times 128$.
   - **4 Fitur Tekstur GLCM Multi-Arah** (`glcm_contrast`, `glcm_dissimilarity`, `glcm_homogeneity`, `glcm_correlation`) dengan 8 level keabuan ($0\text{–}7$) rata-rata 6 offset (4 arah: $0^\circ, 45^\circ, 90^\circ, 135^\circ$ pada jarak $d=1$ dan $d=2$).
   - **8 Fitur Bentuk HOG** (`hog_0` s.d. `hog_7`) berbasis CLAHE, *resize* $128 \times 64$, gradien Sobel $3\times 3$, 8 bin orientasi $0^\circ\text{–}180^\circ$ zona depan & belakang, dan normalisasi $L_2$.
2. **Keempat File Excel Asli Tetap Utuh Tanpa Ditimpa atau Dihapus:**
   - `hasil/baseline_hsv_glcm.xlsx`
   - `hasil/baseline_hsv_glcm_8fitur.xlsx`
   - `hasil/fitur_16_hsv_glcm_hog.xlsx`
   - `hasil/evaluasi_svm/laporan_evaluasi_svm.xlsx`
3. **Adaptasi Metode Referensi:** Pola pembuktian bertahap dan validasi `Excel vs CSV = COCOK 100% PERSIS` dari referensi diterapkan secara penuh pada domain 3 kelas ikan (Patin, Gabus, Lele) hingga ke tahap **Standardisasi Z-Score** dan **Multi-Class SVM Kernel RBF One-vs-One** (3 pasangan biner, 50 Support Vectors, Voting OvO, dan Platt Scaling).

---

## 2. Daftar File Excel Baru yang Dihasilkan

| File Baru | Jumlah Sheet | Ringkasan Isi |
| :--- | :---: | :--- |
| `hasil/Perhitungan_Manual_Klasifikasi_Ikan_SVM.xlsx` | **8 Sheet** | Workbook presentasi perhitungan manual lengkap (100% formula Excel aktif) untuk sampel uji `patin/Patin (1).png`: (1) Rekap 16 Fitur & Validasi CSV + SVM, (2) Perhitungan Fitur HSV + Dekomposisi Populasi + Simulasi 30 Piksel RGB→HSV & Gray 8-Level, (3) Perhitungan GLCM 6 Offset 8×8 + Matriks Rata-Rata + 4 Matriks Kontribusi, (4) Perhitungan HOG 8-Bin Normalisasi $L_2$ + Simulasi 30 Piksel Sobel, (5) Data Histogram HSV Foreground $256\times 128$, (6) Standardisasi Z-Score 201 Data, (7) Perhitungan Penuh SVM RBF One-vs-One 3 Pasangan + Voting + Platt Scaling, (8) Nilai Asli CSV & Python. |
| `hasil/fitur_16_hsv_glcm_hog_v2.xlsx` | **3 Sheet** | Dataset 201 citra × 16 fitur dengan konsistensi label kolom `sumber` (`Primer`/`Variasi` sejajar dengan CSV), `Ringkasan per Kelas` (`COUNTIF`/`AVERAGEIF` + 4 grafik Excel), dan `Kamus 16 Fitur`. |
| `hasil/evaluasi_svm/laporan_evaluasi_svm_v2.xlsx` | **7 Sheet** | Laporan evaluasi SVM lengkap dengan **perbaikan bug pergeseran kolom `S/T/U/V`** pada `Simulasi Kernel RBF SVM`, perluasan simulasi ke **ketiga pasangan OvO** (`patin vs gabus`, `patin vs lele`, `gabus vs lele`) + tabel Voting OvO + Platt Scaling, serta penggantian `STDEV.P` → `STDEVP` demi kompatibilitas lintas versi Excel. |

---

## 3. Daftar Perubahan pada Codingan Python

| File Python | Jenis Perubahan | Penjelasan |
| :--- | :--- | :--- |
| `fish_features.py` | Penambahan fungsi non-destruktif | Menambahkan `_glcm_stats_detailed()`, `_calculate_multidir_glcm_detailed()`, `_calculate_hog_8bins_detailed()`, dan `extract_16_features_detailed()` untuk mengekspor data perantara (histogram HSV foreground, 30 sampel piksel, 6 matriks GLCM per offset, bin mentah HOG & 30 sampel gradien Sobel) dengan hasil vektor 16 fitur **identik bit-for-bit (`selisih = 0.00`)** terhadap `extract_16_features_from_bgr_mask()`. |
| `svm_core.py` | Penambahan metode non-destruktif | Menambahkan `MultiClassSVM.decision_details(x_vec)` untuk mengembalikan skor $f_{ab}$, jarak kuadrat, nilai kernel RBF, kontribusi SV, probabilitas Platt, suara voting, *margin tie-breaker*, dan probabilitas akhir Wu–Lin–Weng. |
| `build_manual_calculation_excel.py` | File modul baru | Generator mandiri (juga dipanggil otomatis oleh `train_svm_model.py`) yang membangun `hasil/Perhitungan_Manual_Klasifikasi_Ikan_SVM.xlsx` (8 sheet formula Excel live). |
| `train_svm_model.py` | Perbaikan bug & integrasi | (1) Memperbaiki bug pergeseran kolom `S/T/U/V` pada `Simulasi Kernel RBF SVM` dan melengkapinya ke ketiga pasangan OvO + Voting + Platt; (2) Mengganti `STDEV.P` → `STDEVP`; (3) Merapikan referensi kolom `$V$`/`$W$` pada `Ringkasan Evaluasi`; (4) Mengarahkan output ke `fitur_16_hsv_glcm_hog_v2.xlsx`, `laporan_evaluasi_svm_v2.xlsx`, dan `Perhitungan_Manual_Klasifikasi_Ikan_SVM.xlsx` agar file Excel asli tidak tertimpa. |
| `check_library.py` | Perbaikan bug | Mengganti impor `pandas`/`sklearn` (yang tidak dipakai di `requirements.txt` dan sempat macet di Windows) menjadi pengecekan 5 library inti (`numpy`, `cv2`, `openpyxl`, `PIL`, `matplotlib`) + `tkinter`. |
| `check_dataset.py`, `check_image_quality.py`, `compress_sam_dataset.py` | Perbaikan portabilitas path | Menggunakan `Path(__file__).resolve().parent` menggantikan path relatif/hardcoded agar skrip berjalan dari direktori kerja mana pun. |
| `validate_project.py` | File pengujian baru | Skrip pengujian & validasi otomatis untuk memeriksa keutuhan file asli, konsistensi fitur & inferensi 3 kelas, validasi numerik manual Excel vs Python, dan integritas struktur workbook baru. |

---

## 4. Hasil Pengujian dan Validasi (Tahap 5)

### A. Pengujian Pipeline & Evaluasi Model SVM 3 Kelas (`train_svm_model.py`)
- **Dataset:** 201 citra total (`patin=57`, `gabus=60`, `lele=84`), 169 citra unik (`Redmi=152`, `Internet=17`).
- **Model Terbaik:** SVM One-vs-One Kernel RBF (`C = 10.0`, `gamma = 0.015625`, total **50 Support Vectors**: `16` Patin vs Gabus, `12` Patin vs Lele, `22` Gabus vs Lele).
- **Stratified 5-Fold CV (Dataset Unik, 169 citra):** Akurasi **98,82%**, Macro F1 **98,35%**.
- **Stratified 5-Fold CV (Dataset Total, 201 citra):** Akurasi **100,00%**, Macro F1 **100,00%**.
- **Out-of-Fold 17 Foto Internet (8 Fitur vs 16 Fitur):** **76,47% → 100,00%**.
- **Stratified Hold-Out 80/20:** Full (40 uji) **100,00%** (Macro F1 **100,00%**); Unik (34 uji) **97,06%** (Macro F1 **97,54%**).

### B. Pengujian Validasi Manual Excel vs Python (`validate_project.py`)
Sampel uji: **`patin/Patin (1).png`** (Kelas Aktual: `patin`)

| Komponen Validasi | Hasil Perhitungan Excel | Hasil Python / CSV | Selisih Absolut | Status |
| :--- | :---: | :---: | :---: | :---: |
| `mean_h` (HSV) | 29,27212082 | 29,27212082 | `3,55e-15` | COCOK 100% PERSIS |
| `mean_s` (HSV) | 52,34800334 | 52,34800334 | `0,00e+00` | COCOK 100% PERSIS |
| `mean_v` (HSV) | 122,64903178 | 122,64903178 | `1,42e-14` | COCOK 100% PERSIS |
| `std_v` (HSV) | 74,09637271 | 74,09637271 | `2,84e-14` | COCOK 100% PERSIS |
| `glcm_contrast` (GLCM 4-Arah) | 0,46502279 | 0,46502279 | `0,00e+00` | COCOK 100% PERSIS |
| `glcm_dissimilarity` (GLCM 4-Arah) | 0,38314394 | 0,38314394 | `5,55e-17` | COCOK 100% PERSIS |
| `glcm_homogeneity` (GLCM 4-Arah) | 0,81656259 | 0,81656259 | `0,00e+00` | COCOK 100% PERSIS |
| `glcm_correlation` (GLCM 4-Arah) | 0,95578709 | 0,95578709 | `0,00e+00` | COCOK 100% PERSIS |
| `hog_0` s.d. `hog_7` (HOG 8-Bin) | 0,095128 … 0,065782 | 0,095128 … 0,065782 | `6,26e-10` s.d. `2,24e-08` | COCOK 100% PERSIS *(float32 vs float64)* |
| `f(patin vs gabus)` (16 SV) | +1,24315566 | +1,24315566 | `6,66e-16` | COCOK 100% PERSIS (Platt = 0,974215) |
| `f(patin vs lele)` (12 SV) | +1,29159182 | +1,29159182 | `8,88e-16` | COCOK 100% PERSIS (Platt = 0,979314) |
| `f(gabus vs lele)` (22 SV) | +0,60336233 | +0,60336233 | `4,00e-15` | COCOK 100% PERSIS (Platt = 0,891238) |
| **Keputusan Akhir OvO** | **`patin`** (`votes: 2, 1, 0`) | **`patin`** | **Identik** | **BENAR (COCOK 100%)** |

### C. Pengujian Tambahan
- **Kompilasi sintaks Python:** 14/14 file `.py` lolos `py_compile` tanpa error.
- **Uji inferensi 3 kelas (`validate_project.py`):** 15/15 sampel (`5 patin`, `5 gabus`, `5 lele`) terklasifikasi benar **100,0%** dengan selisih fitur `extract_16_features_from_bgr_mask` vs `extract_16_features_detailed` = **`0,00e+00`**.
- **Utilitas dataset:** `check_library.py`, `check_dataset.py` (201 citra), dan `check_image_quality.py` (201 terbaca, 0 rusak) seluruhnya berjalan normal dengan exit code `0`.
