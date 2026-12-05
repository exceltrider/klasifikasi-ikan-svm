<div align="center">

**LAPORAN TUGAS PROYEK**  
**MATA KULIAH PENGENALAN POLA**

<br>

# PENERAPAN SUPPORT VECTOR MACHINE (SVM) UNTUK KLASIFIKASI CITRA IKAN PATIN, GABUS, DAN LELE

<br>

**Disusun Oleh:**

| Keterangan | Data Mahasiswa |
| :--- | :--- |
| **Nama Mahasiswa** | Excel Tri Dermawan |
| **NIM** | 12450111812 |
| **Kelas** | TIF 5E |
| **Mata Kuliah** | Pengenalan Pola |
| **Dosen Pengampu** | FITRI INSANI, S.T., M.Kom. |

<br>

**PROGRAM STUDI TEKNIK INFORMATIKA**  
**[NAMA FAKULTAS / NAMA UNIVERSITAS]**  
**2026**

</div>

---

## ABSTRAK

Identifikasi jenis ikan air tawar seperti patin, gabus, dan lele secara visual sering mengalami kesalahan apabila hanya mengandalkan pengamatan manual, terutama ketika pencahayaan dan latar belakang foto tidak seragam. Proyek ini membangun sistem klasifikasi citra ikan patin, gabus, dan lele berbasis metode *Support Vector Machine* (SVM) menggunakan 201 citra yang terdiri atas 184 foto primer dari kamera *smartphone* Redmi C67 dan 17 sampel uji tambahan dengan variasi pencahayaan serta sudut pengambilan berbeda, dengan 169 citra unik setelah pemeriksaan duplikat. Pada tahap pra-pemrosesan, setiap citra distandardisasi formatnya, disegmentasi untuk memisahkan objek ikan dari latar belakang (SAM 2.1 dengan cadangan OpenCV GrabCut), dikompresi resolusinya ($\le 1200$ piksel), lalu dinormalisasi orientasinya ke ukuran kanonik 256×128 piksel beserta peningkatan kontras lokal CLAHE. Representasi citra ditingkatkan dari 8 fitur awal (tahap UTS) menjadi 16 fitur yang menggabungkan 4 fitur warna HSV, 4 fitur tekstur GLCM empat arah, dan 8 fitur orientasi gradien HOG. Pelatihan dilakukan menggunakan SVM multi-kelas *One-vs-One* dengan pencarian parameter (*grid search* 22 kombinasi) pada kernel Linear, Polynomial, dan RBF, lalu dievaluasi memakai *Stratified Hold-Out* 80/20 serta *Stratified K-Fold Cross Validation* ($K = 3, 4, 5$). Hasil pengujian menunjukkan bahwa SVM kernel RBF ($C = 10{,}0$, $\gamma = 0{,}015625$, 50 *Support Vectors*) memberikan performa terbaik dengan akurasi 5-Fold CV sebesar 98,82% (Macro F1 98,35%) pada dataset unik dan 100,00% pada dataset penuh. Penambahan 8 fitur HOG berhasil meningkatkan akurasi prediksi *out-of-fold* pada 17 sampel variasi dari 76,47% menjadi 100,00%, serta terintegrasi pada aplikasi desktop Tkinter + OpenCV dengan hasil uji *end-to-end* 201/201 (100%) pada citra tersegmentasi dan 17/17 (100%) pada sampel uji variasi.

**Kata Kunci:** Klasifikasi Citra Ikan, Support Vector Machine, HSV, GLCM, HOG, Pengenalan Pola.

---

## BAB 1: PENDAHULUAN

### 1.1 Latar Belakang

Ikan patin (*Pangasius hypophthalmus*), ikan gabus (*Channa striata*), dan ikan lele (*Clarias* sp.) merupakan tiga komoditas ikan air tawar yang banyak dibudidayakan dan diperdagangkan di pasar lokal. Ketiganya memiliki ciri fisik dasar yang berbeda: patin umumnya berwarna keperakan dengan bagian perut putih terang, gabus memiliki pola bercak gelap menyerupai sisik kasar pada punggungnya, sedangkan lele berkulit licin berwarna kelabu hingga kehitaman dengan bentuk tubuh memanjang. Namun dalam praktiknya, pengenalan jenis ikan berdasarkan citra digital tidak selalu mudah. Perbedaan sudut pengambilan gambar, refleksi cahaya pada permukaan kulit yang basah, kondisi foto yang terlalu gelap atau terlalu terang, serta latar belakang yang bervariasi dapat membuat ciri visual antarspesies tampak tumpang tindih.

Proses penyortiran atau identifikasi manual pada jumlah sampel yang banyak juga membutuhkan waktu dan rentan terhadap penilaian subjektif. Oleh karena itu, pendekatan pengenalan pola berbasis pengolahan citra digital diperlukan agar klasifikasi dapat dilakukan secara konsisten dan terukur. Penelitian sebelumnya menunjukkan bahwa algoritma *Support Vector Machine* (SVM) cukup efektif untuk kasus klasifikasi citra ikan dengan jumlah dataset skala kecil hingga menengah. Rachmat dkk. [1] mengombinasikan fitur *Histogram of Oriented Gradients* (HOG) dan *Hue Saturation Value* (HSV) dengan SVM untuk mengklasifikasikan ikan laut, sementara Rizki dkk. [2] menerapkan SVM untuk klasifikasi ikan hias Channa. Selain itu, Carolina dkk. [3] menggunakan SVM kernel RBF untuk deteksi kesegaran ikan dan menyarankan penambahan fitur bentuk serta tekstur guna memperkuat kemampuan pembedaan model.

Pada pengerjaan tahap awal proyek ini (evaluasi UTS), sistem telah mencoba menggunakan 8 fitur dasar berupa 4 fitur warna HSV dan 4 fitur tekstur *Gray-Level Co-occurrence Matrix* (GLCM) pada citra hasil segmentasi. Saat diuji menggunakan foto dari kamera yang sama, performa 8 fitur sudah cukup tinggi. Akan tetapi, ketika diuji pada 17 sampel variasi yang memiliki kondisi pencahayaan terang/gelap serta sudut pengambilan berbeda, akurasi model 8 fitur turun ke 76,47%—salah satu contohnya adalah sampel ikan lele yang terlalu terang sempat terdeteksi sebagai patin karena pergeseran nilai warna dan kecerahan. Berangkat dari temuan tersebut, proyek ini mengembangkan ekstraksi fitur menjadi 16 fitur (4 HSV, 4 GLCM 4-arah, dan 8 HOG) disertai penyelarasan kanonik objek, melakukan perbandingan kernel dan penyetelan hyperparameter SVM secara sistematis, menyusun pembuktian perhitungan manual pada Excel, serta mengimplementasikan model terlatih ke dalam aplikasi desktop untuk pengujian foto dan kamera *real-time*.

### 1.2 Rumusan Masalah

Berdasarkan latar belakang di atas, rumusan masalah pada proyek ini adalah sebagai berikut:
1. Bagaimana merancang tahapan pra-pemrosesan dan ekstraksi 16 fitur (warna HSV, tekstur GLCM 4-arah, dan gradien bentuk HOG) agar mampu membedakan citra ikan patin, gabus, dan lele secara stabil termasuk pada sampel variasi dengan kondisi pencahayaan berbeda?
2. Bagaimana memilih kernel dan konfigurasi hyperparameter *Support Vector Machine* (SVM) yang optimal antara kernel Linear, Polynomial, dan RBF untuk klasifikasi tiga kelas ikan tersebut?
3. Bagaimana performa model SVM berdasarkan metrik evaluasi *Accuracy*, *Precision*, *Recall*, *F1-Score*, serta *Confusion Matrix* pada skema *Hold-Out* 80/20, *K-Fold Cross Validation*, dan uji *end-to-end* aplikasi desktop?

### 1.3 Tujuan Proyek

Tujuan yang ingin dicapai dari pengerjaan proyek ini adalah:
1. Membangun alur pra-pemrosesan citra (standardisasi format, segmentasi latar belakang, kompresi resolusi, penyelarasan kanonik 256×128 + CLAHE, serta standardisasi fitur Z-Score) dan ekstraksi 16 fitur gabungan HSV, GLCM 4-arah, dan HOG.
2. Menentukan kernel dan hyperparameter SVM terbaik melalui proses *grid search* (22 kombinasi) serta membandingkan kinerjanya terhadap model baseline 8 fitur (UTS).
3. Mengevaluasi hasil klasifikasi secara menyeluruh pada dataset penuh maupun dataset unik (bebas duplikat), menganalisis kasus misklasifikasi, memvalidasi perhitungan manual pada Excel, dan mengintegrasikan model ke dalam aplikasi desktop pengujian foto serta kamera *real-time*.

### 1.4 Alur Proyek dan Perangkat yang Digunakan

Secara keseluruhan, pengembangan proyek dijalankan melalui enam tahapan terstruktur yang mencakup tahap dasar (UTS) hingga pengembangan lanjutan (UAS: 16 fitur, pemodelan SVM, evaluasi Excel, dan aplikasi desktop). Perangkat (*tools*) utama yang digunakan meliputi **Python, OpenCV, NumPy, Pillow, Matplotlib, Ultralytics SAM, OpenPyXL, dan Tkinter**.

```text
[1. Dataset Ikan]          dataset/ — 201 citra ikan (patin, gabus, lele) · 169 citra unik bebas duplikat
        │
        ▼
[2. Pemeriksaan & Format]  check_dataset.py, check_image_quality.py, prepare_dataset_formats.py
        │
        ▼
[3. Segmentasi & Kompresi] sam_segment_fish_full_dataset.py (SAM 2.1 / GrabCut) & compress_sam_dataset.py
        │
        ▼
[4. Ekstraksi 16 Fitur]    fish_features.py & extract_hsv_glcm_8fitur.py — 4 HSV + 4 GLCM + 8 HOG
        │
        ▼
[5. Training & Tuning SVM] svm_core.py & train_svm_model.py — Z-Score, Grid Search 22 kombinasi, K-Fold CV
        │
        ▼
[6. Evaluasi & Aplikasi]   laporan_evaluasi_svm_v2.xlsx, Perhitungan_Manual_Klasifikasi_Ikan_SVM.xlsx,
                           grafik evaluasi, & app_deteksi_ikan.py (Upload Foto / Kamera Real-Time)
```

**Gambar 1.1** Diagram Alur Proyek Klasifikasi Citra Ikan Patin, Gabus, dan Lele Menggunakan SVM.

---

## BAB 2: DATASET DAN PRA-PEMROSESAN DATA

### 2.1 Sumber & Karakteristik Data

Dataset yang digunakan dalam proyek ini terdiri atas **201 citra ikan air tawar** yang terbagi ke dalam tiga kelas, yaitu `patin`, `gabus`, dan `lele`. Data dikumpulkan dari dua kelompok sumber:
1. **Data Primer (184 citra):** Diambil langsung menggunakan kamera HP Redmi C67 dengan posisi ikan diletakkan di atas alas/nampan dalam beberapa sudut pengambilan gambar.
2. **Sampel Uji Tambahan / Sampel Variasi (17 citra):** Kumpulan sampel uji tambahan dengan variasi pencahayaan, resolusi, latar belakang, serta sudut pengambilan yang berbeda. Penambahan ini dilakukan khusus untuk menguji dan memperkuat kemampuan generalisasi model di luar kondisi kamera primer.

Saat dilakukan pemeriksaan fitur numerik secara menyeluruh sebelum pelatihan, terdeteksi adanya **32 duplikat eksak** pada bagian dataset primer (4 citra pada kelas Patin dan 28 citra pada kelas Gabus). Keberadaan duplikat dapat menimbulkan *data leakage* dan bias optimistik pada saat evaluasi apabila salinan foto yang identik terbagi ke data latih dan data uji secara bersamaan. Oleh karena itu, selain menyimpan metrik pada dataset penuh (201 citra), seluruh tahap pemilihan model dan evaluasi utama dijalankan pada **169 citra unik** agar bebas *data leakage*. Seluruh 201 citra terverifikasi terbaca (0 error) oleh `check_dataset.py` dan `check_image_quality.py`. Ringkasan komposisi data disajikan pada Tabel 2.1.

**Tabel 2.1 Ringkasan Komposisi Sampel Dataset Citra Ikan**

| Kelas | Data Primer (Redmi C67) | Sampel Uji Tambahan (Variasi) | Total Dataset | Duplikat Eksak | Dataset Unik | Proporsi (Unik) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Patin | 52 | 5 | 57 | 4 | 53 | 31,36% |
| Gabus | 53 | 7 | 60 | 28 | 32 | 18,93% |
| Lele | 79 | 5 | 84 | 0 | 84 | 49,70% |
| **Total** | **184** | **17** | **201** | **32** | **169** | **100,00%** |

Untuk memastikan setiap kelas tetap terwakili secara proporsional pada data latih maupun data uji, pembagian data dilakukan menggunakan metode *Stratified Split* dengan `seed = 42`. Rincian pembagian data latih dan data uji untuk skema *Hold-Out* 80/20 serta *Stratified 5-Fold Cross Validation* ditunjukkan pada Tabel 2.2.

**Tabel 2.2 Pembagian Data Latih dan Data Uji (Stratified 80/20 & 5-Fold CV)**

| Skema Dataset | Kelas | Jumlah Total | Data Latih (80%) | Data Uji (20%) | Per Lipatan (5-Fold CV) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Dataset Penuh (201)** | Patin | 57 | 46 | 11 | ±11–12 uji / ±45–46 latih |
| | Gabus | 60 | 48 | 12 | 12 uji / 48 latih |
| | Lele | 84 | 67 | 17 | ±16–17 uji / ±67–68 latih |
| | **Subtotal** | **201** | **161** | **40** | **±40 uji / ±161 latih** |
| **Dataset Unik (169)** | Patin | 53 | 42 | 11 | ±10–11 uji / ±42–43 latih |
| | Gabus | 32 | 26 | 6 | ±6–7 uji / ±25–26 latih |
| | Lele | 84 | 67 | 17 | ±16–17 uji / ±67–68 latih |
| | **Subtotal** | **169** | **135** | **34** | **±34 uji / ±135 latih** |

### 2.2 Pra-pemrosesan Data

Sebelum masuk ke tahap ekstraksi fitur, seluruh citra mentah melewati rangkaian pra-pemrosesan berikut agar fitur yang dihasilkan bersih dari gangguan latar belakang dan konsisten skalanya:

1. **Standardisasi Format dan Pemeriksaan Kualitas Citra:** Skrip `prepare_dataset_formats.py` mengonversi berkas non-standar (`.avif` dan `.jfif`) menjadi `.jpg` menggunakan Pillow agar terbaca penuh oleh OpenCV. Setelah konversi, `check_image_quality.py` memverifikasi bahwa seluruh 201 citra terbaca dengan baik tanpa berkas rusak (`201/201`, `Unreadable images: 0`).
2. **Segmentasi Objek (SAM 2.1 + Cadangan GrabCut):** Latar belakang seperti nampan, meja, atau alas pemotretan dapat merusak nilai rata-rata warna HSV dan tekstur GLCM. Oleh sebab itu, tubuh ikan dipisahkan dari latar belakang menjadi citra PNG RGBA berlatar transparan (`mask alpha > 0`). Pada proses seleksi kandidat mask *Segment Anything Model* (`sam2.1_b.pt`), kualitas mask dievaluasi menggunakan skor berikut:
   $$\text{Score SAM} = \text{Coverage} - 0{,}65 \times \text{Outside Ratio}$$
   Untuk mengantisipasi pemblokiran DLL PyTorch oleh kebijakan *Smart App Control* Windows 11 (`WinError 4551`), skrip `sam_segment_fish_full_dataset.py` dilengkapi mekanisme cadangan otomatis berbasis **OpenCV GrabCut** [9] yang berjalan lokal tanpa ketergantungan PyTorch.
3. **Kompresi Resolusi (LANCZOS $\le 1200$ px):** Citra hasil segmentasi dikompresi oleh `compress_sam_dataset.py` (`PNG optimize`, `compress_level = 9`) sehingga ukuran direktori turun menjadi sekitar $\pm 42$ MB tanpa mengurangi detail tekstur kulit ikan. Skala kompresi dihitung terhadap sisi terpanjang citra:
   $$s = \min\!\left(1,\; \frac{1200}{\max(W, H)}\right), \qquad W' = \text{round}(sW), \qquad H' = \text{round}(sH)$$
4. **Penyelarasan Kanonik 256×128 + CLAHE:** Karena arah hadap ikan pada tiap foto tidak seragam, objek ikan diputar horizontal mengikuti sumbu utama (*Principal Component Analysis* / kovarians koordinat mask), dipotong ketat mengikuti *bounding box* objek, dan diseragamkan ukurannya ke kanvas kanonik `256 × 128` piksel. Pada jalur ekstraksi HOG, tepi kontur sirip dan tubuh diperjelas menggunakan *Contrast Limited Adaptive Histogram Equalization* (CLAHE) agar profil bentuk tetap terbaca meskipun foto agak gelap atau terlalu terang.
5. **Penanganan Duplikat, Keseimbangan Kelas, dan Uji Augmentasi:** Seperti terlihat pada Tabel 2.1, distribusi kelas pada dataset unik tidak sepenuhnya seimbang (Lele 84, Patin 53, Gabus 32). Evaluasi menggunakan *Stratified Sampling* dan metrik *Macro F1-Score* agar ketiga kelas diberi bobot seimbang. Eksperimen augmentasi pencahayaan sintetis sempat diuji, tetapi justru menurunkan akurasi *out-of-fold* sampel variasi dari 94,1% menjadi 88,2% karena mengubah kontras asli antara patin dan lele. Oleh karena itu, model final dilatih menggunakan citra asli tanpa augmentasi sintetis.
6. **Normalisasi Fitur (Standardisasi Z-Score):** Ke-16 fitur memiliki rentang nilai yang sangat berbeda (misalnya `mean_v` pada rentang 0–255 sedangkan fitur HOG pada rentang 0–1). Seluruh fitur distandardisasi menggunakan Z-Score:
   $$z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}$$
   dengan $\mu_j$ adalah rata-rata dan $\sigma_j$ adalah simpangan baku fitur ke-$j$. Parameter $\mu_j$ dan $\sigma_j$ selalu dihitung **hanya pada data latih** di setiap lipatan validasi, lalu diterapkan pada data uji agar bebas *data leakage*.

---

## BAB 3: EKSTRAKSI FITUR DAN METODOLOGI

### 3.1 Ekstraksi Fitur

Setiap citra ikan tersegmentasi diekstrak oleh modul `fish_features.py` menjadi vektor berdimensi **16 fitur** (`4 HSV + 4 GLCM + 8 HOG`) yang menggabungkan informasi warna, tekstur permukaan, dan orientasi bentuk. Pengembangan dari 8 fitur baseline (UTS) menjadi 16 fitur ini mengacu pada penelitian Rachmat dkk. [1] serta saran Carolina dkk. [3], agar representasi tetap ringkas dan bebas *overfitting* pada dataset 201 citra.

1. **Fitur Warna HSV (4 Fitur):** Citra BGR dikonversi ke ruang warna HSV (*Hue, Saturation, Value*) pada skala OpenCV (`H`: 0–179, `S` & `V`: 0–255). Perhitungan dibatasi khusus pada piksel mask tubuh ikan (`alpha > 0`) memakai statistik populasi:
   $$\mu = \frac{1}{N}\sum_{k=1}^{N} x_k, \qquad \sigma = \sqrt{\frac{1}{N}\sum_{k=1}^{N}(x_k - \mu)^2}$$
   Empat fitur warna yang diambil beserta ciri pembeda utamanya adalah:
   - `mean_h` (Hue): rata-rata rona warna — **Lele tertinggi** ($\approx 95{,}9$).
   - `mean_s` (Saturation): rata-rata kejenuhan warna — **Gabus paling pekat** ($\approx 52{,}5$).
   - `mean_v` dan `std_v` (Value): rata-rata dan simpangan baku kecerahan — **Patin tercerah** ($121{,}2$ / $71{,}7$) akibat warna kulit perak dan perut putih terang.

2. **Fitur Tekstur GLCM 4-Arah (4 Fitur):** Citra *grayscale* ($I \in [0, 255]$) dikuantisasi ke $N_g = 8$ level keabuan ($0\text{–}7$) agar matriks berukuran ringkas ($8 \times 8$) dan tahan noise halus [5]:
   $$Q = \left\lfloor \frac{8I}{256} \right\rfloor \in \{0, \dots, 7\}$$
   Matriks *co-occurrence* simetris ($P = M + M^T$) dihitung pada piksel di dalam mask tubuh ikan, dinormalisasi menjadi probabilitas $p(i,j)$, dan dirata-ratakan pada 4 arah ($0^\circ, 45^\circ, 90^\circ, 135^\circ$) agar invarian terhadap rotasi ikan:
   - **Contrast:** $\sum_{i,j} (i - j)^2 p(i,j)$ — mengukur besarnya perbedaan intensitas lokal.
   - **Dissimilarity:** $\sum_{i,j} |i - j| \, p(i,j)$ — mengukur ketidaksamaan intensitas antarpiksel bertetangga.
   - **Homogeneity:** $\sum_{i,j} \frac{p(i,j)}{1 + (i - j)^2}$ — mengukur kehalusan/keseragaman tekstur kulit.
   - **Correlation:** $\sum_{i,j} \frac{(i - \mu_i)(j - \mu_j) p(i,j)}{\sigma_i \sigma_j}$ — mengukur keterkaitan linear keabuan antar piksel bertetangga.

3. **Pengembangan 8 Fitur Bentuk HOG (`hog_0` s.d. `hog_7`):** Berdasarkan Dalal dan Triggs [6], *Histogram of Oriented Gradients* (HOG) menangkap struktur siluet tubuh, sirip, dan ekor secara tahan terhadap perubahan pencahayaan. Tahapan ekstraksi 8 bin HOG pada `fish_features.py` meliputi:
   1. Rotasi ikan horizontal mengikuti sumbu utama (PCA mask) & *resize* kanonik `256 × 128` piksel.
   2. Pemerataan kontras tepi memakai CLAHE pada piksel mask.
   3. Perhitungan gradien Sobel $G_x, G_y$ → magnitudo $M = \sqrt{G_x^2 + G_y^2}$ dan sudut tak-bertanda $\phi = \text{atan2}(G_y, G_x) \bmod 180^\circ$ yang dikelompokkan ke dalam **8 bin orientasi** (masing-masing lebar $22{,}5^\circ$: `hog_0` pada $0^\circ$ hingga `hog_7` pada $157{,}5^\circ$).
   4. Normalisasi norma $L_2$ sehingga menghasilkan vektor 8 fitur bentuk (`hog_0` s.d. `hog_7`).

Ringkasan 16 fitur beserta nilai rata-rata dan simpangan baku pada masing-masing kelas dari keseluruhan 201 citra ditampilkan pada Tabel 3.1.

**Tabel 3.1 Ringkasan 16 Fitur Ekstraksi dan Rata-Rata per Kelas ($n = 201$)**

| Kelompok | Nama Fitur | Patin ($\mu \pm \sigma$) | Gabus ($\mu \pm \sigma$) | Lele ($\mu \pm \sigma$) |
| :--- | :--- | :---: | :---: | :---: |
| **Warna HSV** | `mean_h` | 33,83 ± 10,01 | 26,69 ± 8,07 | 95,91 ± 15,46 |
| | `mean_s` | 49,16 ± 7,76 | 52,45 ± 10,89 | 38,42 ± 8,53 |
| | `mean_v` | 121,15 ± 20,40 | 80,88 ± 25,27 | 74,99 ± 20,71 |
| | `std_v` | 71,74 ± 8,72 | 35,24 ± 8,27 | 40,06 ± 8,38 |
| **Tekstur GLCM** | `glcm_contrast` | 0,4504 ± 0,0864 | 0,5718 ± 0,1260 | 0,6085 ± 0,0842 |
| *(4-arah, 8-level)* | `glcm_dissimilarity` | 0,3601 ± 0,0332 | 0,4163 ± 0,0647 | 0,4297 ± 0,0288 |
| | `glcm_homogeneity` | 0,8287 ± 0,0150 | 0,8071 ± 0,0270 | 0,8022 ± 0,0132 |
| | `glcm_correlation` | 0,9492 ± 0,0326 | 0,7416 ± 0,0506 | 0,7770 ± 0,0510 |
| **Bentuk HOG** | `hog_0` ($0^\circ$) | 0,0895 ± 0,0179 | 0,0849 ± 0,0280 | 0,0788 ± 0,0563 |
| *(8 bin, L2-norm)* | `hog_1` ($22{,}5^\circ$) | 0,1258 ± 0,0220 | 0,1026 ± 0,0314 | 0,0773 ± 0,0493 |
| | `hog_2` ($45^\circ$) | 0,2909 ± 0,0392 | 0,1908 ± 0,0425 | 0,1600 ± 0,0390 |
| | `hog_3` ($67{,}5^\circ$) | 0,6986 ± 0,0445 | 0,6750 ± 0,0482 | 0,6717 ± 0,0813 |
| | `hog_4` ($90^\circ$) | 0,5512 ± 0,0590 | 0,6426 ± 0,0590 | 0,6740 ± 0,0398 |
| | `hog_5` ($112{,}5^\circ$) | 0,2593 ± 0,0330 | 0,2008 ± 0,0518 | 0,1542 ± 0,0497 |
| | `hog_6` ($135^\circ$) | 0,1297 ± 0,0140 | 0,1207 ± 0,0388 | 0,0791 ± 0,0505 |
| | `hog_7` ($157{,}5^\circ$) | 0,0782 ± 0,0192 | 0,0905 ± 0,0265 | 0,0659 ± 0,0450 |

Dari Tabel 3.1 terlihat pemisahan karakter yang saling melengkapi antar kelompok fitur. Patin menonjol pada `mean_v` (121,15), `std_v` (71,74), `glcm_correlation` tertinggi (0,9492 — kulit mulus), serta proporsi gradien diagonal `hog_2` (0,2909) dan `hog_5` (0,2593) karena profil tubuhnya yang lebih lebar dan melengkung. Lele memiliki `mean_h` tertinggi (95,91) dan gradien vertikal tepi tubuh memanjang (`hog_4` = 0,6740). Sementara itu, gabus memiliki saturasi paling pekat (`mean_s` = 52,45) dan korelasi tekstur terendah (`glcm_correlation` = 0,7416) akibat pola bercak kasar pada kulitnya.

### 3.2 Pemilihan & Tuning Algoritma

Algoritma klasifikasi yang digunakan adalah **Support Vector Machine (SVM)** [4]. SVM dipilih karena bekerja mencari *hyperplane* dengan margin pemisah maksimum antar kelas, sehingga stabil dan tidak mudah *overfitting* pada dataset berukuran ratusan sampel dengan dimensi fitur menengah (16 fitur).

Karena klasifikasi mencakup 3 kelas (`patin`, `gabus`, `lele`), digunakan strategi multi-kelas **One-vs-One (OvO)** yang melatih $\frac{K(K-1)}{2} = 3$ pengklasifikasi biner:
1. Patin melawan Gabus
2. Patin melawan Lele
3. Gabus melawan Lele

Pada sisi implementasi (`svm_core.py`), optimisasi masalah dual SVM diselesaikan menggunakan solver **Sequential Minimal Optimization (SMO)** [7] berbasis NumPy yang dibangun mandiri agar berjalan stabil tanpa kendala blokir DLL *Smart App Control* Windows 11, disertai voting OvO dan kalibrasi probabilitas **Platt Scaling** [8] untuk menghasilkan persentase keyakinan prediksi.

Tiga fungsi kernel diuji untuk melihat karakteristik batas keputusan yang paling sesuai:
- **Linear:** $K(x, x') = x^T x'$
- **Polynomial:** $K(x, x') = (\gamma \, x^T x' + 1)^d$
- **Radial Basis Function (RBF):** $K(x, x') = \exp(-\gamma \|x - x'\|^2)$

Proses penyetelan hyperparameter dilakukan menggunakan **Grid Search 22 kombinasi** (5-Fold CV) dengan kriteria seleksi utama akurasi 5-Fold CV pada dataset unik, diikuti akurasi *out-of-fold* sampel variasi dan *Macro F1-Score*. Rincian ruang pencarian dan parameter terpilih disajikan pada Tabel 3.2.

**Tabel 3.2 Ruang Pencarian Hyperparameter (Grid Search 22 Kombinasi, 5-Fold CV) dan Konfigurasi Terbaik**

| Kernel | Parameter yang Diuji | Ruang Uji | Konfigurasi Terbaik | CV Unik | Sampel Variasi | CV Penuh |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| **Linear** | $C \in \{0{,}5,\; 1{,}0,\; 5{,}0,\; 10{,}0\}$ | 4 kombi ($C$) | $C = 10{,}0$ | 98,22% | 94,12% | 99,50% |
| **Polynomial** | $C \in \{1{,}0,\; 5{,}0,\; 10{,}0\}$; $d \in \{2,\; 3\}$; $\gamma = 0{,}05$ | 6 kombi ($C, d$) | $C = 10{,}0,\; d = 3,\; \gamma = 0{,}05$ | 98,22% | 94,12% | 99,50% |
| **RBF (Terbaik)** | $C \in \{5{,}0,\; 10{,}0,\; 20{,}0\}$; $\gamma \in \{0{,}015625,\; 0{,}03125,\; 0{,}05,\; 0{,}0625\}$ | 12 kombi ($C, \gamma$) | **$C = 10{,}0,\; \gamma = 0{,}015625$ ($1/64$)** | **98,82%** | **100,00%** | **100,00%** |

Hasil *grid search* menetapkan **SVM Kernel RBF dengan $C = 10{,}0$ dan $\gamma = 0{,}015625$ ($1/64$)** sebagai model final terbaik. Parameter $C = 10$ menyeimbangkan penalti kesalahan latih, sedangkan nilai $\gamma = 0{,}015625$ menjaga batas keputusan non-linear tetap halus dan tidak menghafal noise. Saat dilatih final pada seluruh 201 data, model menghasilkan **50 Support Vectors** (16 SV Patin vs Gabus, 12 SV Patin vs Lele, dan 22 SV Gabus vs Lele) yang disimpan dalam format JSON (`models/svm_fish_model.json`).

### 3.3 Skema Evaluasi

Untuk memperoleh gambaran performa yang objektif dan menghindari bias dari satu pemisahan data saja, pengujian dilakukan melalui tiga skema evaluasi:
1. **Stratified Hold-Out Split 80/20 (`seed = 42`):** Menguji performa pada 40 data uji (dataset penuh) dan 34 data uji (dataset unik).
2. **Stratified K-Fold Cross Validation ($K = 3, 4, 5$):** Memastikan kestabilan akurasi setiap kernel ketika seluruh data bergantian menjadi data validasi.
3. **Evaluasi Out-of-Fold (OOF) Sampel Variasi ($n = 17$) dan Uji Aplikasi End-to-End:** Mengukur secara khusus kemampuan generalisasi model menghadapi 17 sampel uji variasi dengan pencahayaan dan sudut pengambilan berbeda, baik pada citra tersegmentasi (Alpha) maupun pengujian langsung dengan segmentasi GrabCut pada aplikasi desktop.

Metrik utama yang dihitung dari *Confusion Matrix* meliputi:
- $\text{Accuracy} = \frac{\sum TP_c}{N}$
- $\text{Precision}_c = \frac{TP_c}{TP_c + FP_c}$
- $\text{Recall}_c = \frac{TP_c}{TP_c + FN_c}$
- $\text{F1-Score}_c = \frac{2 \times \text{Precision}_c \times \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}$

Selain per kelas, dilaporkan pula *Macro Average* (rata-rata tidak berbobot antar kelas) dan *Weighted Average* (rata-rata berbobot sesuai jumlah sampel tiap kelas).

---

## BAB 4: HASIL DAN PEMBAHASAN

### 4.1 Metrik Evaluasi

Pengujian pertama dilakukan untuk membandingkan kinerja representasi **8 fitur baseline (UTS: HSV + GLCM)** terhadap **16 fitur (+8 HOG)**. Hasil perbandingan pada Tabel 4.1 memperlihatkan lonjakan akurasi yang sangat signifikan pada 17 sampel variasi.

**Tabel 4.1 Perbandingan Performa Model 8 Fitur (Baseline UTS) vs 16 Fitur (+8 HOG)**

| Skenario Pengujian | 8 Fitur (HSV + GLCM) | 16 Fitur (HSV + GLCM + HOG) | Peningkatan |
| :--- | :---: | :---: | :---: |
| Stratified 5-Fold CV — Dataset Unik ($n = 169$) | 96,45% | **98,82%** | +2,37% |
| Out-of-Fold 5-Fold CV — Sampel Variasi ($n = 17$) | 76,47% (13/17) | **100,00% (17/17)** | **+23,53%** |
| Stratified Hold-Out 80/20 — Dataset Penuh ($n = 40$) | 97,50% | **100,00%** | +2,50% |

Selanjutnya, stabilitas tiga kernel SVM dengan konfigurasi terbaik masing-masing diuji pada variasi jumlah lipatan $K = 3$, $K = 4$, dan $K = 5$. Hasil pengujian *K-Fold Cross Validation* disajikan pada Tabel 4.2.

**Tabel 4.2 Perbandingan Kernel SVM pada 3-Fold, 4-Fold, dan 5-Fold Cross Validation (16 Fitur)**

| Kernel SVM | 3-Fold (Unik / Penuh) | 4-Fold (Unik / Penuh) | 5-Fold (Unik / Penuh) | Macro F1 5-Fold (Unik) |
| :--- | :---: | :---: | :---: | :---: |
| Linear ($C = 10{,}0$) | 98,22% / 96,52% | 98,82% / 99,00% | 98,22% / 99,50% | 97,95% |
| Polynomial ($C = 10{,}0,\; d = 3,\; \gamma = 0{,}05$) | 98,22% / 96,52% | 97,63% / 99,00% | 98,22% / 99,50% | 97,67% |
| **RBF ($C = 10{,}0,\; \gamma = 0{,}015625$)** | **98,82%** / 95,52% | **98,82%** / 98,51% | **98,82% / 100,00%** | **98,35%** |

Pada dataset unik ($n = 169$), SVM RBF menjaga akurasi secara konsisten di angka **98,82%** (167/169 benar) baik pada 3-Fold, 4-Fold, maupun 5-Fold. Pada 5-Fold CV Unik, rincian akurasi per lipatan adalah **Fold 1–2: 100%**, **Fold 3: 94,12%**, dan **Fold 4–5: 100%** dengan rata-rata lipatan 98,82%. Rincian metrik *Precision*, *Recall*, dan *F1-Score* per kelas disajikan pada Tabel 4.3.

**Tabel 4.3 Metrik Evaluasi Detail Model Terbaik SVM RBF ($C = 10{,}0,\; \gamma = 0{,}015625$, 16 Fitur)**

| Skema Evaluasi | Kelas / Rata-Rata | Support | Precision | Recall | F1-Score | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **5-Fold CV — Dataset Unik** | Patin | 53 | 100,00% | 96,23% | 98,08% | — |
| *(Evaluasi Utama, $n = 169$)* | Gabus | 32 | 94,12% | 100,00% | 96,97% | — |
| | Lele | 84 | 100,00% | 100,00% | 100,00% | — |
| | **Macro Average** | **169** | **98,04%** | **98,74%** | **98,35%** | **98,82%** |
| | **Weighted Average** | **169** | **98,89%** | **98,82%** | **98,82%** | **98,82%** |
| **Hold-Out 80/20 — Unik** | Patin | 11 | 91,67% | 100,00% | 95,65% | — |
| *($n_{\text{uji}} = 34$)* | Gabus | 6 | 100,00% | 100,00% | 100,00% | — |
| | Lele | 17 | 100,00% | 94,12% | 96,97% | — |
| | **Macro Average** | **34** | **97,22%** | **98,04%** | **97,54%** | **97,06%** |
| **Hold-Out 80/20 — Penuh** | Patin | 11 | 100,00% | 100,00% | 100,00% | — |
| *($n_{\text{uji}} = 40$)* | Gabus | 12 | 100,00% | 100,00% | 100,00% | — |
| | Lele | 17 | 100,00% | 100,00% | 100,00% | — |
| | **Macro Average** | **40** | **100,00%** | **100,00%** | **100,00%** | **100,00%** |

### 4.2 Analisis Performa & Confusion Matrix

Berdasarkan Tabel 4.3 dan hasil *Confusion Matrix*, performa klasifikasi dapat dianalisis pada dua sisi:

**1. Analisis Kasus Berhasil**
- Pada skema utama **5-Fold CV Dataset Unik** ($n = 169$), model mengklasifikasikan **167 dari 169 citra** secara tepat (**98,82%**). Kelas **Lele** mencapai *Precision* dan *Recall* 100,00% (84/84), sedangkan kelas **Gabus** mencapai *Recall* 100,00% (32/32).
- Pemisahan yang kuat terjadi karena ketiga kelompok fitur saling melengkapi. Pada pengujian awal 8 fitur (tanpa HOG), sampel variasi lele dengan pencahayaan terang sempat terdeteksi keliru sebagai patin dengan keyakinan rendah (50,7%). Setelah ditambahkan 8 fitur bentuk HOG pasca-CLAHE dan penyelarasan orientasi, sampel tersebut terklasifikasi tepat sebagai **Ikan Lele** dengan keyakinan 92,4%, dan keseluruhan 17 sampel variasi mencapai akurasi *out-of-fold* **100,00%** (naik +23,53% dari 76,47%).

**2. Analisis Penyebab Misklasifikasi**
Meskipun akurasi tinggi, masih terdapat kasus misklasifikasi pada kondisi pencahayaan ekstrem:
- **2 Salah pada 5-Fold CV Unik (`Patin 10` & `Patin 11` → Gabus):** Kedua sampel dari kamera primer ini terlalu gelap (*underexposed*) dengan `mean_v` hanya 37–44 (`Patin (10)` = 44,54; `Patin (11)` = 37,06) dibandingkan rata-rata normal Patin sebesar 121,15 (`std_v` 31,76–34,34 vs normal 71,74). Warna perak khas Patin menghilang sehingga nilai fiturnya mendekati wilayah sebaran kelas Gabus (`mean_v` = 80,88, `std_v` = 35,24), menurunkan *Precision* Gabus menjadi 94,12% dan *Recall* Patin menjadi 96,23%.
- **1 Salah pada Hold-Out 80/20 Unik (33/34 = 97,06%, Lele → Patin):** Sampel variasi `lele/ikan_lele.png` mengalami kondisi terlalu terang (*overexposed*) dengan `mean_v = 176,62` (`std_v = 79,79`, `mean_h = 12,14`), jauh menyimpang dari rata-rata Lele (`mean_v = 74,99`, `mean_h = 95,91`), sehingga sempat tertarik ke wilayah Patin saat latih hanya menggunakan 135 foto unik, namun kembali terklasifikasi benar pada 5-Fold CV.

Dari kedua kasus tersebut, faktor penyebab misklasifikasi utama bukan kebingungan bentuk antarspesies, melainkan **kondisi pencahayaan ekstrem** (*underexposed* / *overexposed*) yang menggeser distribusi warna HSV secara drastis.

### 4.3 Visualisasi Hasil

Tiga grafik evaluasi dihasilkan otomatis oleh skrip `train_svm_model.py` dan disimpan pada direktori `hasil/evaluasi_svm/`.

![Confusion Matrix Model SVM RBF 16 Fitur](../hasil/evaluasi_svm/confusion_matrix.png)

**Gambar 4.1** *Confusion Matrix* Model SVM RBF 16 Fitur pada Skema Hold-Out 80/20 Dataset Penuh (kiri, 40/40 benar) dan 5-Fold CV Dataset Unik (kanan, 167/169 benar). Pada panel kiri seluruh 40 data uji tepat pada diagonal utama (`11 Patin, 12 Gabus, 17 Lele`), sedangkan pada panel kanan hanya terdapat 2 sampel patin gelap yang terprediksi sebagai gabus tanpa satu pun kesalahan pada kelas gabus maupun lele.

![Perbandingan Kernel SVM dan 8 vs 16 Fitur](../hasil/evaluasi_svm/perbandingan_kernel_kfold.png)

**Gambar 4.2** Perbandingan Akurasi Kernel Linear, Polynomial, dan RBF pada 3-Fold, 4-Fold, dan 5-Fold CV Dataset Unik (kiri) serta Peningkatan Performa 8 Fitur Baseline (UTS) vs 16 Fitur + HOG (kanan). Kernel RBF paling stabil (98,8% di seluruh variasi $K$), sementara penambahan 8 fitur HOG menaikkan akurasi sampel variasi dari 76,5% menjadi 100,0%.

![Sebaran Fitur Warna HSV dan Gradien Bentuk HOG](../hasil/evaluasi_svm/distribusi_fitur_ikan.png)

**Gambar 4.3** Plot Sebaran 201 Sampel pada Ruang Warna HSV (`Mean H` vs `Std V`, kiri) dan Bentuk HOG (`HOG Bin 0` vs `HOG Bin 4`, kanan). Saat sampel ekstrem (patin gelap atau lele terlalu terang) bergeser di ruang warna HSV, fitur gradien vertikal `HOG Bin 4` tetap memisahkan profil tubuh Patin (0,50–0,60) dari Lele dan Gabus (> 0,62).

### 4.4 Implementasi Aplikasi Desktop

Sebagai prototipe pengujian langsung, model terlatih (`models/svm_fish_model.json`) diintegrasikan ke dalam aplikasi desktop berbasis **Tkinter + OpenCV** (`app_deteksi_ikan.py`).

**Fitur Utama Aplikasi:**
1. Dapat dijalankan langsung melalui berkas pintasan `run_app.bat` tanpa menampilkan jendela terminal.
2. Mendukung pengujian **Upload Foto** maupun deteksi **Kamera Real-Time**.
3. Menyediakan **4 mode segmentasi**: *Auto* (deteksi otomatis cepat), *BG Diff* (selisih latar belakang), *GrabCut* (mendukung *drag mouse* ROI manual), dan *Alpha* (untuk citra PNG transparan).
4. Menampilkan **16 fitur secara real-time** (4 HSV, 4 GLCM, dan grafik batang 8 bin HOG), probabilitas 3 kelas, riwayat deteksi, serta fitur ekspor riwayat ke CSV.

**Hasil Uji End-to-End Aplikasi:**
- **201 / 201 (100,0%)** citra tersegmentasi (mode Alpha).
- **17 / 17 (100,0%)** sampel uji variasi (mode GrabCut otomatis).
- Keluaran workbook Excel berformula aktif (*live*) dan bobot model JSON tersimpan otomatis.

---

## BAB 5: KESIMPULAN DAN SARAN

### 5.1 Kesimpulan

Berdasarkan seluruh tahapan perancangan, pengujian, dan analisis yang telah dilakukan, dapat ditarik tiga kesimpulan utama:
1. Pra-pemrosesan (SAM 2.1 / GrabCut, kompresi resolusi, penyelarasan kanonik 256×128 + CLAHE, standardisasi Z-Score) dan ekstraksi **16 fitur (4 HSV + 4 GLCM 4-arah + 8 HOG)** berhasil meningkatkan akurasi pada 17 sampel variasi dari **76,47% (76,5%) menjadi 100,00%**.
2. **SVM Multi-kelas One-vs-One dengan kernel RBF ($C = 10{,}0$, $\gamma = 0{,}015625$, 50 Support Vectors)** menjadi model terbaik dan paling stabil dibandingkan kernel Linear maupun Polynomial di seluruh variasi 3-Fold, 4-Fold, dan 5-Fold Cross Validation.
3. Model mencapai akurasi **98,82%** (Macro F1 **98,35%**) pada 5-Fold CV dataset unik ($n = 169$), **100,00%** pada Hold-Out 80/20 dataset penuh (97,06% pada Hold-Out unik), tervalidasi konsisten antara rumus manual Excel dan implementasi Python, serta terintegrasi penuh pada aplikasi desktop uji foto dan kamera *real-time*.

### 5.2 Saran Pengembangan

Untuk pengembangan sistem pada tahap selanjutnya, beberapa saran yang dapat diterapkan adalah:
1. **Penambahan Sampel Citra Unik:** Menambah sampel citra unik (khususnya kelas Gabus yang menyusut menjadi 32 citra unik pasca-deduplikasi) dengan variasi kamera serta kondisi pencahayaan redup maupun terang yang lebih merata.
2. **Normalisasi Pencahayaan Adaptif:** Menerapkan *white balance* / *color constancy* sebelum ekstraksi fitur HSV guna menekan kesalahan prediksi pada foto ekstrem gelap (*underexposed*) maupun terlalu terang (*overexposed*).
3. **Deteksi Multi-Objek & Pengembangan Platform:** Mengembangkan deteksi multi-objek agar aplikasi mampu mengenali beberapa ekor ikan sekaligus dalam satu frame, serta memperluas implementasi ke platform web atau *mobile*.

---

## DAFTAR PUSTAKA

[1] N. Rachmat, Yohannes, and A. Mahendra, "Klasifikasi Jenis Ikan Laut Menggunakan Metode SVM Dengan Fitur HOG Dan HSV," *Jurnal Teknik Informatika dan Sistem Informasi (Jatisi)*, vol. 8, no. 4, pp. 2235–2247, Dec. 2021.

[2] F. P. Rizki, A. A. Sunarto, and W. Apriandari, "Penerapan Algoritma Support Vector Machine (SVM) untuk Klasifikasi Ikan Hias Channa," *JATI (Jurnal Mahasiswa Teknik Informatika)*, vol. 8, no. 5, pp. 10980–10986, Oct. 2024.

[3] M. Carolina, S. Tendean, and Krisyesika, "Penerapan Metode Support Vector Machine pada Aplikasi Deteksi Tingkat Kesegaran Ikan," *Jurnal InTekSis*, vol. 11, no. 2, pp. 35–45.

[4] C. Cortes and V. Vapnik, "Support-vector networks," *Machine Learning*, vol. 20, no. 3, pp. 273–297, Sep. 1995.

[5] R. M. Haralick, K. Shanmugam, and I. Dinstein, "Textural features for image classification," *IEEE Transactions on Systems, Man, and Cybernetics*, vol. SMC-3, no. 6, pp. 610–621, Nov. 1973.

[6] N. Dalal and B. Triggs, "Histograms of oriented gradients for human detection," in *Proc. IEEE Computer Society Conference on Computer Vision and Pattern Recognition (CVPR)*, San Diego, CA, USA, 2005, vol. 1, pp. 886–893.

[7] J. C. Platt, "Sequential minimal optimization: A fast algorithm for training support vector machines," Microsoft Research, Tech. Rep. MSR-TR-98-14, Apr. 1998.

[8] J. C. Platt, "Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods," in *Advances in Large Margin Classifiers*, A. J. Smola, P. L. Bartlett, B. Schölkopf, and D. Schuurmans, Eds. Cambridge, MA, USA: MIT Press, 1999, pp. 61–74.

[9] C. Rother, V. Kolmogorov, and A. Blake, "'GrabCut': Interactive foreground extraction using iterated graph cuts," *ACM Transactions on Graphics (TOG)*, vol. 23, no. 3, pp. 309–314, Aug. 2004.

---

## LAMPIRAN (BUKTI PENGERJAAN MANDIRI)

### Lampiran A: Tautan Repositori dan Daftar Skrip Program

- **Tautan Repositori GitHub:** https://github.com/exceltrider/klasifikasi-ikan-svm
- **Ringkasan Berkas Kode Utama:**
  - `check_library.py`, `check_dataset.py`, & `check_image_quality.py`: Pemeriksaan pustaka inti, jumlah sampel, dan validitas keterbacaan citra.
  - `prepare_dataset_formats.py`: Konversi format gambar non-standar (`.avif`/`.jfif`) ke `.jpg`.
  - `sam_segment_fish_full_dataset.py` & `compress_sam_dataset.py`: Segmentasi latar belakang (SAM 2.1 / GrabCut) dan kompresi PNG ($\le 1200$ px).
  - `fish_features.py`: Modul ekstraksi 8 fitur baseline, 16 fitur (HSV + GLCM 4-arah + HOG), ekspor detail perantara perhitungan manual, serta utilitas segmentasi otomatis.
  - `extract_hsv_glcm_8fitur.py`: Ekspor ekstraksi 8 fitur baseline dengan rumus perhitungan manual Excel.
  - `svm_core.py`: Implementasi inti *Multi-class SVM* (SMO, kernel Linear/Polynomial/RBF, Z-Score, Platt Scaling, Wu–Lin–Weng, Stratified Split & K-Fold).
  - `train_svm_model.py`: Pelatihan model 16 fitur, *grid search* 22 kombinasi, evaluasi K-Fold & Hold-Out, ekspor grafik evaluasi dan workbook Excel.
  - `build_manual_calculation_excel.py`: Pembuat workbook perhitungan manual lengkap 8 sheet (HSV, GLCM 6-offset, HOG 8-bin, Z-Score, & 3 pasangan SVM RBF OvO) berformula Excel aktif.
  - `validate_project.py`: Pengujian otomatis konsistensi fitur, klasifikasi 3 kelas, dan kecocokan numerik (selisih = 0) antara rumus Excel manual dan Python.
  - `app_deteksi_ikan.py` & `run_app.bat`: Aplikasi desktop Tkinter + OpenCV untuk pengujian foto dan kamera *real-time*.

### Lampiran B: Bukti Log Eksekusi Program (Execution Log)

```text
--- [1] Cek Jumlah Dataset & Keterbacaan Citra (check_dataset.py & check_image_quality.py) ---
Patin: 57 readable images | Gabus: 60 readable images | Lele: 84 readable images
Total images checked: 201 | Readable images: 201 | Unreadable images: 0

--- [2] Pelatihan, Grid Search 22 Kombinasi, K-Fold CV & Evaluasi SVM (train_svm_model.py) ---
======================================================================
PELATIHAN & EVALUASI SVM OPTIMAL 16 FITUR (4 HSV + 4 GLCM + 8 HOG)
======================================================================
Ekstraksi 16 fitur (HSV+GLCM+HOG): 201 foto...
Dataset total : 201 foto patin=57, gabus=60, lele=84
Dataset unik  : 169 foto (Redmi=152, Variasi=17)

[1/5] Grid Search 16 Fitur (Linear, Polynomial, RBF)...
  Best LINEAR (C=10.0, gamma=0.0625, deg=1): 5-Fold Unik=98.22% | Variasi OOF=94.1%  | Full=99.50%
  Best POLY   (C=10.0, gamma=0.05, deg=3)  : 5-Fold Unik=98.22% | Variasi OOF=94.1%  | Full=99.50%
  Best RBF    (C=10.0, gamma=0.015625)     : 5-Fold Unik=98.82% | Variasi OOF=100.0% | Full=100.00%

  >>> MODEL TERBAIK (16 FITUR): SVM RBF (C=10.0, gamma=0.015625)

[2/5] Evaluasi K-Fold Cross Validation (3-Fold, 4-Fold, 5-Fold)...
  LINEAR 3-Fold | Full:  96.52% | Unik:  98.22%
  LINEAR 4-Fold | Full:  99.00% | Unik:  98.82%
  LINEAR 5-Fold | Full:  99.50% | Unik:  98.22%
  POLY   3-Fold | Full:  96.52% | Unik:  98.22%
  POLY   4-Fold | Full:  99.00% | Unik:  97.63%
  POLY   5-Fold | Full:  99.50% | Unik:  98.22%
  RBF    3-Fold | Full:  95.52% | Unik:  98.82%
  RBF    4-Fold | Full:  98.51% | Unik:  98.82%
  RBF    5-Fold | Full: 100.00% | Unik:  98.82%

[3/5] Evaluasi Hold-Out 80/20 (Stratified)...
  Hold-Out 80/20 (Full 201 -> 40 uji): Akurasi = 100.00%, Macro F1 = 100.00%
  Hold-Out 80/20 (Unik 169 -> 34 uji): Akurasi = 97.06%,  Macro F1 = 97.54%
  PERBANDINGAN 8 vs 16 FITUR (Sampel Variasi OOF): 76.5% -> 100.0%

[4/5] Model Final Tersimpan: models/svm_fish_model.json (16 fitur, SV=50)

[5/5] Keluaran Excel & Validasi Otomatis (validate_project.py)...
  Uji inferensi 3 kelas (15 sampel)        : 15/15 (100.0%)
  Validasi 16 fitur Excel Manual vs CSV    : 16/16 COCOK 100% PERSIS (selisih maks 2.24e-08)
  Validasi 3 pasangan SVM RBF OvO vs Python: 3/3 COCOK 100% PERSIS (selisih maks 4.00e-15)
  Prediksi sampel patin/Patin (1).png      : votes={'patin': 2, 'gabus': 1, 'lele': 0} -> patin [COCOK 100%]

--- [3] Uji Prediksi End-to-End Aplikasi Desktop ---
  Citra tersegmentasi (Alpha)  : 201/201 (100.0%)
  Sampel uji variasi (GrabCut) :  17/17  (100.0%)
```

### Lampiran C: Daftar Keluaran Eksperimen dan Model

1. `hasil/baseline_hsv_glcm_8fitur.xlsx` — Tabel ekstraksi 8 fitur baseline (1 foto per baris) dilengkapi rumus perhitungan manual Excel.
2. `hasil/fitur_16_hsv_glcm_hog.xlsx` & `hasil/fitur_16_hsv_glcm_hog_v2.xlsx` — Dataset 16 fitur (HSV + GLCM 4-arah + HOG), ringkasan statistik per kelas, grafik Excel, dan kamus fitur.
3. `hasil/Perhitungan_Manual_Klasifikasi_Ikan_SVM.xlsx` — Workbook perhitungan manual lengkap 8 sheet (RGB→HSV, GLCM 6-offset, HOG 8-bin, Z-Score 201 data, dan 3 pasangan SVM RBF One-vs-One + Platt Scaling + validasi 100% persis terhadap CSV & Python).
4. `hasil/evaluasi_svm/laporan_evaluasi_svm.xlsx` & `hasil/evaluasi_svm/laporan_evaluasi_svm_v2.xlsx` — Rekap metrik evaluasi, perbandingan kernel K-Fold, standardisasi Z-Score, daftar prediksi data uji, dan simulasi lengkap 3 pasangan Kernel RBF SVM.
5. `hasil/evaluasi_svm/ringkasan_evaluasi.json` — Ringkasan metrik numerik terstruktur.
6. `models/svm_fish_model.json` — Bobot model SVM RBF 16 fitur terlatih (50 Support Vectors) yang dipakai aplikasi desktop.
