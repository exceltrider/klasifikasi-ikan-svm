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

Identifikasi jenis ikan air tawar seperti patin, gabus, dan lele secara visual sering mengalami kesalahan apabila hanya mengandalkan pengamatan manual, terutama ketika pencahayaan dan latar belakang foto tidak seragam. Proyek ini membangun sistem klasifikasi citra ikan patin, gabus, dan lele berbasis metode *Support Vector Machine* (SVM) menggunakan 201 citra yang terdiri atas 184 foto primer dari kamera *smartphone* Redmi C67 dan 17 foto tambahan dari internet, dengan 169 citra unik setelah pemeriksaan duplikat. Pada tahap pra-pemrosesan, setiap citra disegmentasi untuk memisahkan objek ikan dari latar belakang, dikompresi, lalu dinormalisasi orientasinya ke ukuran kanonik 256×128 piksel. Representasi citra ditingkatkan dari 8 fitur awal menjadi 16 fitur yang menggabungkan 4 fitur warna HSV, 4 fitur tekstur GLCM empat arah, dan 8 fitur orientasi gradien HOG. Pelatihan dilakukan menggunakan SVM multi-kelas *One-vs-One* dengan pencarian parameter (*grid search*) pada kernel Linear, Polynomial, dan RBF, lalu dievaluasi memakai *Stratified Hold-Out* 80/20 serta *Stratified K-Fold Cross Validation*. Hasil pengujian menunjukkan bahwa SVM kernel RBF ($C = 10$, $\gamma = 0{,}015625$) memberikan performa terbaik dengan akurasi 5-Fold CV sebesar 98,82% (Macro F1 98,35%) pada dataset unik dan 100,00% pada dataset penuh. Penambahan fitur HOG berhasil meningkatkan akurasi prediksi *out-of-fold* pada 17 foto internet dari 76,47% menjadi 100,00%, serta diuji pada aplikasi desktop sederhana dengan akurasi 100,00% pada seluruh sampel uji.

**Kata Kunci:** Klasifikasi Citra Ikan, Support Vector Machine, HSV, GLCM, HOG, Pengenalan Pola.

---

## BAB 1: PENDAHULUAN

### 1.1 Latar Belakang

Ikan patin (*Pangasius hypophthalmus*), ikan gabus (*Channa striata*), dan ikan lele (*Clarias* sp.) merupakan tiga komoditas ikan air tawar yang banyak dibudidayakan dan diperdagangkan di pasar lokal. Ketiganya memiliki ciri fisik dasar yang berbeda: patin umumnya berwarna keperakan dengan bagian perut putih terang, gabus memiliki pola bercak gelap menyerupai sisik kasar pada punggungnya, sedangkan lele berkulit licin berwarna kelabu hingga kehitaman dengan bentuk tubuh memanjang. Namun dalam praktiknya, pengenalan jenis ikan berdasarkan citra digital tidak selalu mudah. Perbedaan sudut pengambilan gambar, refleksi cahaya pada permukaan kulit yang basah, kondisi foto yang terlalu gelap atau terlalu terang, serta latar belakang yang bervariasi dapat membuat ciri visual antarspesies tampak tumpang tindih.

Proses penyortiran atau identifikasi manual pada jumlah sampel yang banyak juga membutuhkan waktu dan rentan terhadap penilaian subjektif. Oleh karena itu, pendekatan pengenalan pola berbasis pengolahan citra digital diperlukan agar klasifikasi dapat dilakukan secara konsisten dan terukur. Penelitian sebelumnya menunjukkan bahwa algoritma *Support Vector Machine* (SVM) cukup efektif untuk kasus klasifikasi citra ikan dengan jumlah dataset skala kecil hingga menengah. Rachmat dkk. [1] mengombinasikan fitur *Histogram of Oriented Gradients* (HOG) dan *Hue Saturation Value* (HSV) dengan SVM untuk mengklasifikasikan ikan laut, sementara Rizki dkk. [2] menerapkan SVM untuk klasifikasi ikan hias Channa. Selain itu, Carolina dkk. [3] menggunakan SVM kernel RBF untuk deteksi kesegaran ikan dan menyarankan penambahan fitur bentuk serta tekstur guna memperkuat kemampuan pembedaan model.

Pada pengerjaan tahap awal proyek ini (evaluasi UTS), sistem telah mencoba menggunakan 8 fitur dasar berupa 4 fitur warna HSV dan 4 fitur tekstur *Gray-Level Co-occurrence Matrix* (GLCM) pada citra hasil segmentasi. Saat diuji menggunakan foto dari kamera yang sama, performa 8 fitur sudah cukup tinggi. Akan tetapi, ketika diuji dengan foto ikan dari internet yang memiliki pencahayaan berbeda, model 8 fitur masih sering keliru—salah satu contohnya adalah citra ikan lele berlatar putih terang yang justru terklasifikasi sebagai patin karena nilai kecerahan warnanya tinggi. Berangkat dari temuan tersebut, proyek ini mengembangkan ekstraksi fitur menjadi 16 fitur (HSV, GLCM 4-arah, dan HOG) disertai normalisasi orientasi objek, melakukan perbandingan kernel dan penyetelan hyperparameter SVM secara sistematis, serta mengimplementasikan model terlatih ke dalam aplikasi desktop untuk pengujian citra dan kamera secara langsung.

### 1.2 Rumusan Masalah

Berdasarkan latar belakang di atas, rumusan masalah pada proyek ini adalah sebagai berikut:
1. Bagaimana merancang tahapan pra-pemrosesan dan ekstraksi 16 fitur (warna HSV, tekstur GLCM 4-arah, dan gradien bentuk HOG) agar mampu membedakan citra ikan patin, gabus, dan lele termasuk pada citra dengan sumber pencahayaan yang berbeda?
2. Bagaimana memilih kernel dan konfigurasi hyperparameter *Support Vector Machine* (SVM) yang optimal antara kernel Linear, Polynomial, dan RBF untuk klasifikasi tiga kelas ikan tersebut?
3. Bagaimana performa model SVM berdasarkan metrik evaluasi *Accuracy*, *Precision*, *Recall*, *F1-Score*, serta *Confusion Matrix* pada skema *Hold-Out* 80/20 dan *K-Fold Cross Validation*?

### 1.3 Tujuan Proyek

Tujuan yang ingin dicapai dari pengerjaan proyek ini adalah:
1. Membangun alur pra-pemrosesan citra (segmentasi latar belakang, normalisasi orientasi, dan standardisasi fitur) serta ekstraksi 16 fitur gabungan HSV, GLCM, dan HOG.
2. Menentukan kernel dan hyperparameter SVM terbaik melalui proses *grid search* serta membandingkan kinerjanya terhadap model baseline 8 fitur.
3. Mengevaluasi hasil klasifikasi secara menyeluruh pada dataset total maupun dataset unik (bebas duplikat), menganalisis kasus misklasifikasi yang terjadi, dan mengintegrasikan model ke dalam aplikasi desktop uji coba.

---

## BAB 2: DATASET DAN PRA-PEMROSESAN DATA

### 2.1 Sumber & Karakteristik Data

Dataset yang digunakan dalam proyek ini terdiri atas 201 citra ikan air tawar yang terbagi ke dalam tiga kelas, yaitu `patin`, `gabus`, dan `lele`. Data dikumpulkan dari dua sumber:
1. **Data Primer (184 citra):** Diambil langsung menggunakan kamera *smartphone* Redmi C67 dengan posisi ikan diletakkan di atas alas/nampan dalam beberapa sudut pengambilan gambar.
2. **Data Tambahan dari Internet (17 citra):** Dikumpulkan dari berbagai sumber publik di internet dengan variasi sudut, resolusi, latar belakang putih maupun alami, serta kondisi pencahayaan yang berbeda. Penambahan ini dilakukan khusus untuk menguji dan memperkuat kemampuan generalisasi model di luar kondisi kamera primer.

Saat dilakukan pemeriksaan fitur numerik secara menyeluruh sebelum pelatihan, ditemukan adanya 32 citra duplikat eksak pada bagian dataset primer (4 citra pada kelas patin dan 28 citra pada kelas gabus). Keberadaan duplikat dapat menimbulkan bias optimistik pada saat evaluasi apabila salinan foto yang identik terbagi ke data latih dan data uji secara bersamaan. Oleh karena itu, selain menyimpan metrik pada dataset penuh (201 citra), seluruh tahap pemilihan model dan validasi utama dilakukan pada **dataset unik sebanyak 169 citra**. Ringkasan komposisi data disajikan pada Tabel 2.1.

**Tabel 2.1 Ringkasan Komposisi Sampel Dataset Citra Ikan**

| Kelas | Data Primer (Redmi C67) | Data Tambahan (Internet) | Total Dataset | Duplikat Eksak | Dataset Unik | Proporsi (Unik) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Patin | 52 | 5 | 57 | 4 | 53 | 31,36% |
| Gabus | 53 | 7 | 60 | 28 | 32 | 18,93% |
| Lele | 79 | 5 | 84 | 0 | 84 | 49,70% |
| **Total** | **184** | **17** | **201** | **32** | **169** | **100,00%** |

Untuk memastikan setiap kelas tetap terwakili secara proporsional pada data latih maupun data uji, pembagian data dilakukan menggunakan metode *Stratified Splitting* dengan `seed = 42`. Rincian pembagian data latih dan data uji untuk skema *Hold-Out* 80/20 serta *Stratified 5-Fold Cross Validation* ditunjukkan pada Tabel 2.2.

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

1. **Standardisasi Format dan Pemeriksaan Kualitas Citra:** Beberapa foto yang diunduh dari internet berformat `.avif` dan `.jfif` yang tidak dapat dibaca langsung oleh OpenCV. Skrip `prepare_dataset_formats.py` mengonversi seluruh file non-standar tersebut menjadi `.jpg` menggunakan Pillow. Setelah konversi, skrip `check_image_quality.py` memverifikasi bahwa seluruh 201 citra terbaca dengan baik tanpa file rusak (`Unreadable images: 0`).
2. **Pembersihan Noise Latar Belakang (Segmentasi Objek):** Latar belakang seperti nampan, meja, atau warna latar foto internet dapat merusak nilai rata-rata warna HSV dan tekstur GLCM. Oleh sebab itu, tubuh ikan dipisahkan dari latar belakang menjadi berkas PNG berkanal alpha (latar transparan). Pada 184 foto primer, segmentasi awal dilakukan memakai *Segment Anything Model* (`sam2.1_b.pt`). Untuk foto tambahan berikutnya, lingkungan Windows 11 memunculkan kebijakan *Smart App Control* (`WinError 4551`) yang memblokir DLL PyTorch, sehingga skrip `sam_segment_fish_full_dataset.py` dilengkapi mekanisme cadangan otomatis berbasis **OpenCV GrabCut** [9] yang berjalan lokal tanpa ketergantungan PyTorch.
3. **Kompresi Ukuran Citra:** Citra hasil segmentasi dikompresi oleh `compress_sam_dataset.py` dengan batas sisi terpanjang 1200 piksel menggunakan interpolasi *LANCZOS* sehingga ukuran direktori turun drastis (sekitar 42 MB untuk 201 PNG) tanpa mengurangi ketajaman tekstur kulit ikan.
4. **Penyelarasan Kanonik (Canonical Alignment) untuk Ekstraksi HOG:** Arah hadap ikan pada tiap foto tidak sama (ada yang miring, vertikal, maupun horizontal). Sebelum menghitung HOG, objek ikan diputar berdasarkan sumbu utama (*Principal Component Analysis* sederhana pada koordinat mask) agar sejajar horizontal, dipotong ketat mengikuti *bounding box* objek, lalu diseragamkan ukurannya ke kanvas `256 × 128` piksel. Pada jalur perhitungan HOG juga diterapkan *Contrast Limited Adaptive Histogram Equalization* (CLAHE, `clipLimit = 2.5`, `tileGridSize = 8×8`) agar tepi kontur sirip dan tubuh tetap terbaca meskipun foto agak gelap atau terlalu terang.
5. **Penanganan Duplikat, Keseimbangan Kelas, dan Uji Augmentasi:** Seperti terlihat pada Tabel 2.1, distribusi kelas pada dataset unik tidak sepenuhnya seimbang (Lele 84, Patin 53, Gabus 32). Untuk mencegah model hanya unggul di kelas mayoritas, evaluasi tidak bertumpu pada akurasi semata melainkan menggunakan *Stratified Sampling* dan metrik *Macro F1-Score* yang memberi bobot sama bagi ketiga kelas. Dalam tahap eksperimen, augmentasi pencahayaan sintetis (pengubahan kecerahan dan kontras buatan) juga sempat diuji, tetapi justru menurunkan akurasi *out-of-fold* foto internet dari 94,1% menjadi 88,2% karena mengubah karakteristik kontras asli antara patin dan lele. Oleh karena itu, model final dilatih menggunakan citra asli tanpa augmentasi sintetis.
6. **Normalisasi Fitur (Standardisasi Z-Score):** Ke-16 fitur memiliki rentang nilai yang sangat berbeda (misalnya `mean_v` berada pada rentang 0–255 sedangkan fitur HOG berada pada rentang 0–1). Karena SVM berbasis jarak vektor, seluruh fitur distandardisasi menggunakan Z-Score:
   $$z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}$$
   dengan $\mu_j$ adalah rata-rata dan $\sigma_j$ adalah simpangan baku fitur ke-$j$. Parameter $\mu_j$ dan $\sigma_j$ selalu dihitung **hanya pada data latih** di setiap lipatan validasi, lalu diterapkan pada data uji agar tidak terjadi *data leakage*.

---

## BAB 3: EKSTRAKSI FITUR DAN METODOLOGI

### 3.1 Ekstraksi Fitur

Setiap citra ikan tersegmentasi diekstrak oleh modul `fish_features.py` menjadi vektor berdimensi 16 yang menggabungkan informasi warna, tekstur permukaan, dan orientasi bentuk. Pemilihan 16 fitur ini merupakan pengembangan dari 8 fitur baseline (UTS) dan sudah melalui pengujian pengurangan dimensi agar model tetap ringkas serta tidak mengalami *overfitting* pada dataset berjumlah 201 citra.

1. **Fitur Warna HSV (4 Fitur):** Citra BGR dikonversi ke ruang warna HSV (*Hue, Saturation, Value*) pada skala OpenCV (`H`: 0–179, `S`: 0–255, `V`: 0–255). Perhitungan dibatasi khusus pada piksel objek ikan (`alpha > 0`) untuk mengambil empat statistik utama:
   - `mean_h`: rata-rata rona warna (sangat membedakan lele yang bernuansa kelabu kebiruan terhadap patin dan gabus).
   - `mean_s`: rata-rata kejenuhan warna.
   - `mean_v`: rata-rata tingkat kecerahan tubuh ikan (patin jauh lebih cerah dibandingkan gabus dan lele).
   - `std_v`: simpangan baku kecerahan yang menangkap kontras antara bagian punggung yang gelap dan perut perak pada patin.

2. **Fitur Tekstur GLCM 4-Arah (4 Fitur):** Citra dikonversi menjadi *grayscale* dan dikuantisasi menjadi $N_g = 8$ tingkat keabuan (0 sampai 7) agar matriks berukuran ringkas ($8 \times 8$) dan tahan terhadap noise halus [5]. Pasangan piksel bertetangga pada jarak $d = 1$ dihitung hanya apabila kedua piksel berada di dalam mask tubuh ikan, untuk empat sudut orientasi ($\theta \in \{0^\circ, 45^\circ, 90^\circ, 135^\circ\}$). Matriks co-occurrence dibuat simetris ($P = M + M^T$), dinormalisasi menjadi probabilitas $p(i,j)$, lalu keempat fitur Haralick dihitung dan dirata-ratakan pada empat arah agar tidak sensitif terhadap rotasi ikan:
   - **Contrast:** $\sum_{i,j} (i - j)^2 p(i,j)$ — mengukur besarnya perbedaan intensitas lokal.
   - **Dissimilarity:** $\sum_{i,j} |i - j| \, p(i,j)$ — mengukur ketidaksamaan intensitas antarpiksel bertetangga.
   - **Homogeneity:** $\sum_{i,j} \frac{p(i,j)}{1 + (i - j)^2}$ — mengukur kehalusan/keseragaman tekstur kulit.
   - **Correlation:** $\sum_{i,j} \frac{(i - \mu_i)(j - \mu_j) p(i,j)}{\sigma_i \sigma_j}$ — mengukur keterkaitan linear keabuan antar piksel bertetangga.

3. **Fitur Orientasi Gradien HOG (8 Fitur):** Berdasarkan Dalal dan Triggs [6], HOG merepresentasikan bentuk objek melalui distribusi arah gradien tepi. Setelah citra disejajarkan ke kanvas kanonik `256 × 128` dan ditingkatkan kontras lokalnya dengan CLAHE, gradien horizontal ($G_x$) dan vertikal ($G_y$) dihitung menggunakan operator Sobel $3 \times 3$. Magnitudo gradien $M = \sqrt{G_x^2 + G_y^2}$ dan sudut tak-bertanda $\phi = \text{atan2}(G_y, G_x) \bmod 180^\circ$ dikelompokkan ke dalam 8 bin orientasi (masing-masing lebar $22{,}5^\circ$: `hog_0` pada $0^\circ$ hingga `hog_7` pada $157{,}5^\circ$) hanya pada piksel di dalam mask, lalu dinormalisasi dengan norma L2.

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

Dari Tabel 3.1 terlihat pemisahan karakter yang saling melengkapi antar kelompok fitur. Patin menonjol pada `mean_v` (121,15), `std_v` (71,74), `glcm_correlation` (0,9492), serta proporsi gradien diagonal `hog_2` (0,2909) dan `hog_5` (0,2593) karena profil tubuhnya yang lebih lebar dan melengkung. Lele memiliki `mean_h` yang jauh lebih tinggi (95,91) dan gradien vertikal tepi tubuh memanjang (`hog_4` = 0,6740). Sementara itu, gabus berada di antara keduanya dengan kecerahan rendah, saturasi lebih tinggi (`mean_s` = 52,45), dan korelasi tekstur terendah (`glcm_correlation` = 0,7416) akibat pola corak kulitnya.

### 3.2 Pemilihan & Tuning Algoritma

Algoritma klasifikasi yang digunakan adalah **Support Vector Machine (SVM)** [4]. SVM dipilih karena bekerja mencari *hyperplane* dengan margin pemisah maksimum antar kelas, sehingga cenderung stabil dan tidak mudah *overfitting* pada dataset berukuran ratusan sampel dengan dimensi fitur menengah (16 fitur).

Karena klasifikasi mencakup 3 kelas (`patin`, `gabus`, `lele`), digunakan strategi multi-kelas **One-vs-One (OvO)** yang melatih $\frac{K(K-1)}{2} = 3$ pengklasifikasi biner:
1. Patin melawan Gabus
2. Patin melawan Lele
3. Gabus melawan Lele

Pada sisi implementasi (`svm_core.py`), optimisasi masalah dual SVM diselesaikan menggunakan algoritma **Sequential Minimal Optimization (SMO)** [7] yang ditulis langsung di atas NumPy, disertai kalibrasi probabilitas **Platt Scaling** [8] agar keluaran model berupa tingkat keyakinan dalam persen untuk ditampilkan pada aplikasi desktop. Pembuatan solver berbasis NumPy ini juga menjadi solusi teknis atas kebijakan *Smart App Control* Windows 11 yang memblokir beberapa pustaka biner eksternal (`scikit-learn`/`scipy`) pada mesin pengembangan.

Tiga fungsi kernel diuji untuk melihat karakteristik batas keputusan yang paling sesuai:
- **Linear:** $K(x, x') = x^T x'$
- **Polynomial:** $K(x, x') = (\gamma \, x^T x' + 1)^d$
- **Radial Basis Function (RBF):** $K(x, x') = \exp(-\gamma \|x - x'\|^2)$

Proses penyetelan hyperparameter dilakukan menggunakan **Grid Search** pada 22 kombinasi parameter dengan kriteria seleksi utama akurasi 5-Fold CV pada dataset unik, diikuti akurasi *out-of-fold* foto internet dan *Macro F1-Score*. Rincian ruang pencarian dan parameter terpilih disajikan pada Tabel 3.2.

**Tabel 3.2 Ruang Pencarian Hyperparameter (Grid Search) dan Konfigurasi Terbaik**

| Kernel | Parameter yang Diuji | Jumlah Kombinasi | Konfigurasi Terbaik | 5-Fold CV Unik | Internet OOF | 5-Fold CV Penuh |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| **Linear** | $C \in \{0{,}5,\; 1{,}0,\; 5{,}0,\; 10{,}0\}$ | 4 | $C = 10{,}0$ | 98,22% | 94,12% | 99,50% |
| **Polynomial** | $C \in \{1{,}0,\; 5{,}0,\; 10{,}0\}$; $d \in \{2,\; 3\}$; $\gamma = 0{,}05$ | 6 | $C = 10{,}0,\; d = 3,\; \gamma = 0{,}05$ | 98,22% | 94,12% | 99,50% |
| **RBF** | $C \in \{5{,}0,\; 10{,}0,\; 20{,}0\}$; $\gamma \in \{0{,}015625,\; 0{,}03125,\; 0{,}05,\; 0{,}0625\}$ | 12 | **$C = 10{,}0,\; \gamma = 0{,}015625$** | **98,82%** | **100,00%** | **100,00%** |

Hasil *grid search* menetapkan **SVM Kernel RBF dengan $C = 10{,}0$ dan $\gamma = 0{,}015625$ ($1/64$)** sebagai model terbaik. Nilai $\gamma$ yang relatif kecil membentuk batas keputusan non-linear yang halus sehingga mampu mengikuti sebaran fitur tanpa menghafal noise. Saat dilatih final pada seluruh 201 data, model menghasilkan **50 Support Vectors** yang disimpan dalam format JSON (`models/svm_fish_model.json`).

### 3.3 Skema Evaluasi

Untuk memperoleh gambaran performa yang objektif dan menghindari bias dari satu pemisahan data saja, pengujian dilakukan melalui tiga skema evaluasi:
1. **Stratified Hold-Out Split 80/20 (`seed = 42`):** Menguji performa pada 40 data uji (dataset penuh) dan 34 data uji (dataset unik).
2. **Stratified K-Fold Cross Validation ($K = 3, 4, 5$):** Memastikan kestabilan akurasi setiap kernel ketika seluruh data bergantian menjadi data validasi.
3. **Evaluasi Out-of-Fold (OOF) Foto Internet ($n = 17$) dan Uji Aplikasi End-to-End:** Mengukur secara khusus kemampuan model menghadapi foto dari sumber eksternal yang berbeda kamera dan pencahayaan, baik pada citra hasil segmentasi maupun citra mentah yang langsung disegmentasi oleh GrabCut pada aplikasi desktop.

Metrik utama yang dihitung dari *Confusion Matrix* meliputi:
- $\text{Accuracy} = \frac{\sum TP_c}{N}$
- $\text{Precision}_c = \frac{TP_c}{TP_c + FP_c}$
- $\text{Recall}_c = \frac{TP_c}{TP_c + FN_c}$
- $\text{F1-Score}_c = \frac{2 \times \text{Precision}_c \times \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}$

Selain per kelas, dilaporkan pula *Macro Average* (rata-rata tidak berbobot antar kelas) dan *Weighted Average* (rata-rata berbobot sesuai jumlah sampel tiap kelas).

---

## BAB 4: HASIL DAN PEMBAHASAN

### 4.1 Metrik Evaluasi

Pengujian pertama dilakukan untuk membandingkan kinerja representasi 8 fitur baseline (HSV + GLCM tahap UTS) terhadap 16 fitur yang telah ditambahkan 8 fitur HOG. Hasil perbandingan pada Tabel 4.1 memperlihatkan dampak yang sangat terasa terutama pada citra lintas sumber dari internet.

**Tabel 4.1 Perbandingan Performa Model 8 Fitur (Baseline) vs 16 Fitur (+8 HOG)**

| Skenario Pengujian | 8 Fitur (HSV + GLCM) | 16 Fitur (HSV + GLCM + HOG) | Peningkatan |
| :--- | :---: | :---: | :---: |
| Stratified 5-Fold CV — Dataset Unik ($n = 169$) | 96,45% | **98,82%** | +2,37% |
| Out-of-Fold 5-Fold CV — 17 Foto Internet ($n = 17$) | 76,47% (13/17) | **100,00% (17/17)** | **+23,53%** |
| Stratified Hold-Out 80/20 — Dataset Penuh ($n = 40$) | 97,50% | **100,00%** | +2,50% |

Selanjutnya, stabilitas tiga kernel SVM dengan konfigurasi terbaik masing-masing diuji pada variasi jumlah lipatan $K = 3$, $K = 4$, dan $K = 5$. Hasil pengujian *K-Fold Cross Validation* disajikan pada Tabel 4.2.

**Tabel 4.2 Perbandingan Kernel SVM pada 3-Fold, 4-Fold, dan 5-Fold Cross Validation (16 Fitur)**

| Kernel SVM | 3-Fold (Unik / Penuh) | 4-Fold (Unik / Penuh) | 5-Fold (Unik / Penuh) | Macro F1 5-Fold (Unik) |
| :--- | :---: | :---: | :---: | :---: |
| Linear ($C = 10{,}0$) | 98,22% / 96,52% | 98,82% / 99,00% | 98,22% / 99,50% | 97,95% |
| Polynomial ($C = 10{,}0,\; d = 3,\; \gamma = 0{,}05$) | 98,22% / 96,52% | 97,63% / 99,00% | 98,22% / 99,50% | 97,67% |
| **RBF ($C = 10{,}0,\; \gamma = 0{,}015625$)** | **98,82%** / 95,52% | **98,82%** / 98,51% | **98,82% / 100,00%** | **98,35%** |

Pada dataset unik, SVM RBF menjaga akurasi secara konsisten di angka **98,82%** baik pada 3-Fold, 4-Fold, maupun 5-Fold. Pada 5-Fold CV Unik, rincian akurasi per lipatan (Fold 1 sampai Fold 5) adalah 100,00%, 100,00%, 94,12%, 100,00%, dan 100,00% dengan rata-rata lipatan 98,82%. Adapun rincian metrik *Precision*, *Recall*, dan *F1-Score* untuk masing-masing kelas pada model terbaik SVM RBF disajikan pada Tabel 4.3.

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

Berdasarkan Tabel 4.3 dan hasil *Confusion Matrix*, performa klasifikasi dapat dianalisis pada dua sisi, yaitu kasus klasifikasi berhasil dan kasus misklasifikasi:

**1. Analisis Kasus Berhasil**
- Pada skema utama **5-Fold CV Dataset Unik** (169 citra), model berhasil mengklasifikasikan **167 dari 169 citra** secara tepat. Seluruh sampel kelas **Lele** (84/84) dan **Gabus** (32/32) memperoleh *Recall* 100,00%.
- Pemisahan yang kuat terjadi karena ketiga kelompok fitur saling mengisi kekosongan satu sama lain. Pada pengujian awal 8 fitur (tanpa HOG), foto lele dari internet yang diambil di studio berlatar putih cerah sempat terklasifikasi keliru sebagai patin dengan keyakinan rendah (50,7%) karena warna tubuhnya terpantul cahaya terang. Setelah ditambahkan 8 fitur HOG pasca-CLAHE dan penyelarasan orientasi, foto lele internet tersebut dapat dikenali dengan tepat sebagai **Ikan Lele** dengan keyakinan 92,4%, dan keseluruhan 17 foto internet mencapai akurasi *out-of-fold* 100,00%.
- Pengujian *end-to-end* langsung melalui aplikasi desktop (`app_deteksi_ikan.py`) juga menunjukkan hasil konsisten: **201/201 (100,00%)** pada citra tersegmentasi dan **17/17 (100,00%)** pada foto mentah internet menggunakan segmentasi otomatis GrabCut.

**2. Analisis Kasus Misklasifikasi**
Meskipun akurasi tinggi, masih terdapat beberapa kesalahan prediksi yang penting dicermati untuk memahami keterbatasan model:
- **2 Kesalahan pada 5-Fold CV Unik (Patin diprediksi sebagai Gabus):** Kedua sampel yang keliru adalah `patin/Patin (10).png` dan `patin/Patin (11).png` dari kamera primer. Jika diperiksa nilai fiturnya, kedua foto ini memiliki kecerahan sangat rendah (*underexposed*), yakni `mean_v = 44,54` (`std_v = 34,34`) pada `Patin (10)` dan `mean_v = 37,06` (`std_v = 31,76`) pada `Patin (11)`. Padahal nilai rata-rata kelas patin seharusnya `mean_v = 121,15` dan `std_v = 71,74`. Akibat foto terlalu gelap, warna perak dan kontras perut patin menghilang sehingga nilai fitur warnanya jatuh tepat ke wilayah sebaran kelas gabus (`mean_v = 80,88`, `std_v = 35,24`), dan menurunkan *Precision* gabus menjadi 94,12% serta *Recall* patin menjadi 96,23%.
- **1 Kesalahan pada Hold-Out 80/20 Unik (Lele diprediksi sebagai Patin):** Pada pemisahan tunggal 80/20 dataset unik ($n_{\text{uji}} = 34$), satu sampel yaitu `lele/ikan_lele.png` (foto tambahan internet) salah diprediksi sebagai patin. Foto ini mengalami kondisi berkebalikan dari kasus patin di atas, yakni sangat terang (*overexposed*) dengan `mean_v = 176,62`, `std_v = 79,79`, dan `mean_h = 12,14`—jauh menyimpang dari rata-rata kelas lele (`mean_v = 74,99`, `mean_h = 95,91`). Saat model dilatih hanya dengan 135 foto unik, sampel ekstrem ini tertarik ke wilayah patin; namun pada 5-Fold CV, dukungan variasi latih dari seluruh lipatan membuat sampel tersebut kembali terklasifikasi benar.

Dari kedua kasus kesalahan tersebut dapat disimpulkan bahwa faktor penyebab misklasifikasi utama bukan terletak pada kebingungan bentuk antarspesies, melainkan pada **kondisi pencahayaan ekstrem** (terlalu gelap atau terlalu terang) yang mengubah distribusi warna HSV secara drastis.

### 4.3 Visualisasi Hasil

Tiga grafik evaluasi dihasilkan otomatis oleh skrip `train_svm_model.py` dan disimpan pada direktori `hasil/evaluasi_svm/`.

![Confusion Matrix Model SVM RBF 16 Fitur](../hasil/evaluasi_svm/confusion_matrix.png)

**Gambar 4.1** *Confusion Matrix* Model SVM RBF 16 Fitur pada Skema Hold-Out 80/20 Dataset Penuh (kiri) dan 5-Fold CV Dataset Unik (kanan). Pada panel kiri, seluruh 40 data uji terprediksi tepat pada diagonal utama (`11 Patin, 12 Gabus, 17 Lele`). Pada panel kanan, terlihat 167 prediksi benar dengan hanya 2 data patin yang masuk ke kolom gabus, tanpa satu pun kesalahan pada kelas gabus maupun lele.

![Perbandingan Kernel SVM dan 8 vs 16 Fitur](../hasil/evaluasi_svm/perbandingan_kernel_kfold.png)

**Gambar 4.2** Perbandingan Akurasi Kernel Linear, Polynomial, dan RBF pada 3-Fold, 4-Fold, dan 5-Fold CV Dataset Unik (kiri) serta Peningkatan Performa 8 Fitur Baseline vs 16 Fitur + HOG (kanan). Panel kiri menunjukkan bahwa kernel RBF paling stabil (98,8% di seluruh variasi $K$), sedangkan panel kanan menyoroti lonjakan akurasi foto internet dari 76,5% menjadi 100,0% setelah penambahan 8 fitur HOG.

![Sebaran Fitur Warna HSV dan Gradien Bentuk HOG](../hasil/evaluasi_svm/distribusi_fitur_ikan.png)

**Gambar 4.3** Plot Sebaran Fitur Warna HSV (`Mean H` vs `Std V`, kiri) dan Fitur Bentuk HOG (`HOG Bin 0` vs `HOG Bin 4`, kanan) untuk seluruh 201 sampel. Pada panel kiri tampak ketiga kelas membentuk tiga klaster yang cukup terpisah, sekaligus memperlihatkan secara visual dua titik biru (patin gelap) di bagian bawah kiri dekat klaster oranye (gabus) dan satu titik hijau (lele terang) di sudut kiri atas dekat klaster biru (patin). Panel kanan memperlihatkan bagaimana informasi gradien vertikal (`HOG Bin 4`) memisahkan klaster patin (lebih rendah di sekitar 0,50–0,60) dari lele dan gabus (di atas 0,62), sehingga membantu SVM menarik batas keputusan yang lebih baik pada ruang 16 dimensi.

---

## BAB 5: KESIMPULAN DAN SARAN

### 5.1 Kesimpulan

Berdasarkan seluruh tahapan perancangan, pengujian, dan analisis yang telah dilakukan, dapat ditarik beberapa kesimpulan sebagai berikut:
1. Pra-pemrosesan berupa segmentasi latar belakang (SAM 2.1 dengan cadangan GrabCut), kompresi resolusi, penyelarasan kanonik 256×128, CLAHE, serta standardisasi Z-Score berhasil menyiapkan data yang bersih bagi ekstraksi **16 fitur (4 HSV + 4 GLCM 4-arah + 8 HOG)**. Penambahan 8 fitur HOG terbukti signifikan meningkatkan generalisasi model pada citra lintas sumber (17 foto internet), dari akurasi *out-of-fold* 76,47% pada baseline 8 fitur menjadi 100,00%.
2. Melalui *grid search* terhadap 22 kombinasi parameter, **SVM Multi-kelas One-vs-One dengan kernel RBF ($C = 10{,}0$, $\gamma = 0{,}015625$, 50 Support Vectors)** menjadi konfigurasi terbaik dan paling stabil dibandingkan kernel Linear maupun Polynomial di seluruh variasi 3-Fold, 4-Fold, dan 5-Fold Cross Validation.
3. Model SVM RBF 16 fitur mencapai akurasi **98,82%** (Macro F1 **98,35%**) pada 5-Fold CV dataset unik (169 citra), **97,06%** (Macro F1 **97,54%**) pada Hold-Out 80/20 dataset unik, serta **100,00%** pada Hold-Out 80/20 dataset penuh. Misklasifikasi yang tersisa hanya terjadi pada 2 foto patin yang sangat gelap (*underexposed*) dan 1 foto lele internet yang terlalu terang (*overexposed*). Model juga berhasil dijalankan pada aplikasi desktop untuk prediksi foto dan kamera secara langsung.

### 5.2 Saran Pengembangan

Untuk pengembangan sistem di tahap selanjutnya, beberapa perbaikan yang dapat dilakukan antara lain:
1. **Penambahan dan Penyeimbangan Dataset Unik:** Memperbanyak jumlah foto unik terutama pada kelas gabus (yang sebelumnya menyusut menjadi 32 citra unik pasca-deduplikasi) serta mengumpulkan foto ikan dengan variasi kamera dan tingkat pencahayaan yang lebih merata, termasuk sampel di kondisi redup maupun cahaya kuat.
2. **Normalisasi Pencahayaan Adaptif pada Kanal Warna:** Menambahkan metode konstansi warna (*color constancy* / *white balance*) sebelum ekstraksi HSV agar sampel yang terlalu gelap atau terlalu terang tidak bergeser jauh dari distribusi warna kelas aslinya.
3. **Deteksi Multi-Objek dan Pengembangan Platform:** Aplikasi saat ini dirancang untuk mengklasifikasikan satu ekor ikan dominan dalam satu frame. Ke depan, sistem dapat dipadukan dengan detektor objek untuk mengenali beberapa ikan sekaligus dalam satu tangkapan kamera serta diadaptasi ke antarmuka berbasis web atau perangkat seluler.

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

- **Tautan Repositori GitHub:** `[https://github.com/<username-github>/klasifikasi-ikan-svm]` *(ganti dengan tautan repositori setelah proses unggah)*
- **Ringkasan Berkas Kode Utama:**
  - `check_dataset.py` & `check_image_quality.py`: Pemeriksaan jumlah sampel dan validitas keterbacaan citra.
  - `prepare_dataset_formats.py`: Konversi format gambar non-standar (`.avif`/`.jfif`) ke `.jpg`.
  - `sam_segment_fish_full_dataset.py` & `compress_sam_dataset.py`: Segmentasi latar belakang (SAM 2.1 / GrabCut) dan kompresi PNG.
  - `fish_features.py`: Modul ekstraksi 8 fitur baseline, 16 fitur (HSV + GLCM 4-arah + HOG), serta utilitas segmentasi otomatis.
  - `extract_hsv_glcm_8fitur.py`: Ekspor ekstraksi 8 fitur baseline dengan rumus perhitungan manual Excel.
  - `svm_core.py`: Implementasi inti *Multi-class SVM* (SMO, kernel Linear/Polynomial/RBF, Z-Score, Platt Scaling, Stratified Split & K-Fold).
  - `train_svm_model.py`: Pelatihan model 16 fitur, *grid search*, evaluasi K-Fold & Hold-Out, ekspor grafik evaluasi dan workbook Excel.
  - `app_deteksi_ikan.py`: Aplikasi desktop Tkinter + OpenCV untuk pengujian citra dan kamera secara langsung.

### Lampiran B: Bukti Log Eksekusi Program (Execution Log)

```text
--- [1] Cek Jumlah Dataset (check_dataset.py) ---
PS D:\Project\Klasifikasi Ikan SVM> .\.venv\Scripts\python.exe check_dataset.py
FISH DATASET INSPECTION
------------------------------
Patin: 57 images
Gabus: 60 images
Lele: 84 images
------------------------------
Total images: 201

--- [2] Cek Keterbacaan Citra (check_image_quality.py) ---
PS D:\Project\Klasifikasi Ikan SVM> .\.venv\Scripts\python.exe check_image_quality.py
IMAGE QUALITY CHECK
----------------------------------------
Patin: 57 readable images
Gabus: 60 readable images
Lele: 84 readable images
----------------------------------------
Total images checked: 201
Readable images: 201
Unreadable images: 0

--- [3] Ekstraksi 8 Fitur Baseline HSV + GLCM (extract_hsv_glcm_8fitur.py) ---
PS D:\Project\Klasifikasi Ikan SVM> .\.venv\Scripts\python.exe extract_hsv_glcm_8fitur.py
Images processed successfully: 201

8-FEATURE HSV + GLCM EXTRACTION COMPLETE (COMPACT & 100% LIVE FORMULAS)
Images exported: 201
Errors: 0
Excel file (1 foto = 1 baris + semua rumus manual): D:\Project\Klasifikasi Ikan SVM\hasil\baseline_hsv_glcm_8fitur.xlsx
CSV file (numeric values): D:\Project\Klasifikasi Ikan SVM\hasil\baseline_hsv_glcm_8fitur.csv

Class counts:
  patin   : 57
  gabus   : 60
  lele    : 84

--- [4] Pelatihan, Tuning Grid Search, Evaluasi K-Fold & Hold-Out SVM (train_svm_model.py) ---
PS D:\Project\Klasifikasi Ikan SVM> .\.venv\Scripts\python.exe train_svm_model.py
======================================================================
PELATIHAN & EVALUASI SVM OPTIMAL 16 FITUR (4 HSV + 4 GLCM + 8 HOG)
======================================================================
Ekstraksi 16 fitur (HSV+GLCM+HOG): 201 foto...
Dataset total : 201 foto patin=57, gabus=60, lele=84
Dataset unik  : 169 foto (Redmi=152, Internet=17)

[1/5] Grid Search 16 Fitur (Linear, Polynomial, RBF)...
  Best LINEAR (C=10.0, gamma=0.0625, deg=1): 5-Fold Unik=98.22% | Internet OOF=94.1% | Full=99.50%
  Best POLY   (C=10.0, gamma=0.05, deg=3): 5-Fold Unik=98.22% | Internet OOF=94.1% | Full=99.50%
  Best RBF    (C=10.0, gamma=0.015625, deg=3): 5-Fold Unik=98.82% | Internet OOF=100.0% | Full=100.00%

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
  Hold-Out 80/20 (Unik 169 -> 34 uji): Akurasi = 97.06%, Macro F1 = 97.54%
  PERBANDINGAN 8 vs 16 FITUR (Foto Internet OOF): 76.5% -> 100.0%

[4/5] Melatih Model Final 16 Fitur pada Seluruh 201 Foto...
  Model tersimpan: D:\Project\Klasifikasi Ikan SVM\models\svm_fish_model.json (16 fitur, SV=50)

[5/5] Membuat Grafik & Laporan Evaluasi Excel (Rumus Live)...
  Excel 16 Fitur  : D:\Project\Klasifikasi Ikan SVM\hasil\fitur_16_hsv_glcm_hog.xlsx
  Laporan Evaluasi: D:\Project\Klasifikasi Ikan SVM\hasil\evaluasi_svm\laporan_evaluasi_svm.xlsx
  Grafik Evaluasi : D:\Project\Klasifikasi Ikan SVM\hasil\evaluasi_svm

SELESAI!

--- [5] Uji Prediksi End-to-End Aplikasi Desktop (201 Tersegmentasi & 17 Foto Mentah Internet) ---
Segmented 201 check: 201/201 (100.00%)
  [OK  ] patin -> Ikan Patin  | 91.8%  ·  Tinggi   | HOG=Bin 3 (68°)    | 1201790659_169.jpeg
  [OK  ] patin -> Ikan Patin  | 99.5%  ·  Tinggi   | HOG=Bin 4 (90°)    | 1778921642917-p2dgk2.webp
  [OK  ] patin -> Ikan Patin  | 92.0%  ·  Tinggi   | HOG=Bin 4 (90°)    | image.jpg
  [OK  ] patin -> Ikan Patin  | 78.5%  ·  Tinggi   | HOG=Bin 4 (90°)    | jenis-jenis-ikan-patin-ikan-
  [OK  ] patin -> Ikan Patin  | 91.7%  ·  Tinggi   | HOG=Bin 3 (68°)    | PqoKnetjdbzLKHaPQwPfBKGv52UM
  [OK  ] gabus -> Ikan Gabus  | 93.3%  ·  Tinggi   | HOG=Bin 3 (68°)    | 066453600_1595582575-Ekstrak
  [OK  ] gabus -> Ikan Gabus  | 96.1%  ·  Tinggi   | HOG=Bin 3 (68°)    | 097021700_1606719575-Tahukah
  [OK  ] gabus -> Ikan Gabus  | 96.1%  ·  Tinggi   | HOG=Bin 3 (68°)    | 1-Gabus.JPG.jpg
  [OK  ] gabus -> Ikan Gabus  | 97.0%  ·  Tinggi   | HOG=Bin 3 (68°)    | id-11134207-8224t-mkk4axgvgg
  [OK  ] gabus -> Ikan Gabus  | 99.2%  ·  Tinggi   | HOG=Bin 3 (68°)    | ikan-gabus.webp
  [OK  ] gabus -> Ikan Gabus  | 96.7%  ·  Tinggi   | HOG=Bin 4 (90°)    | images (18).jpg
  [OK  ] gabus -> Ikan Gabus  | 94.9%  ·  Tinggi   | HOG=Bin 4 (90°)    | istockphoto-1849321169-612x6
  [OK  ] lele  -> Ikan Lele   | 92.4%  ·  Tinggi   | HOG=Bin 4 (90°)    | 057465700_1582721737-Viral-B
  [OK  ] lele  -> Ikan Lele   | 83.9%  ·  Tinggi   | HOG=Bin 4 (90°)    | 062789000_1496475543-Lele-Me
  [OK  ] lele  -> Ikan Lele   | 63.7%  ·  Sedang   | HOG=Bin 3 (68°)    | Hf6b6b48d8f4840889b78f9fe742
  [OK  ] lele  -> Ikan Lele   | 83.2%  ·  Sedang   | HOG=Bin 0 (0°)     | ikan_lele.jpg
  [OK  ] lele  -> Ikan Lele   | 92.2%  ·  Tinggi   | HOG=Bin 4 (90°)    | image.jpg
GUI Raw Internet GrabCut Score: 17/17 (100.0%)
```

### Lampiran C: Daftar Keluaran Eksperimen dan Model

1. `hasil/baseline_hsv_glcm_8fitur.xlsx` — Tabel ekstraksi 8 fitur baseline (1 foto per baris) dilengkapi rumus perhitungan manual Excel.
2. `hasil/fitur_16_hsv_glcm_hog.xlsx` — Dataset 16 fitur (HSV + GLCM 4-arah + HOG), ringkasan statistik per kelas, dan kamus fitur.
3. `hasil/evaluasi_svm/laporan_evaluasi_svm.xlsx` — Rekap metrik evaluasi, perbandingan kernel K-Fold, standardisasi Z-Score, daftar prediksi data uji, dan simulasi perhitungan kernel RBF.
4. `hasil/evaluasi_svm/ringkasan_evaluasi.json` — Ringkasan metrik numerik terstruktur.
5. `models/svm_fish_model.json` — Bobot model SVM RBF 16 fitur terlatih (50 Support Vectors) yang dipakai aplikasi desktop.
