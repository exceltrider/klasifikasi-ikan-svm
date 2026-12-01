@echo off
cd /d "D:\Project\Klasifikasi Ikan SVM"

echo ============================================================
echo   PIPELINE LENGKAP KLASIFIKASI IKAN SVM (OTOMATIS)
echo ============================================================
echo.

echo [1/7] Konversi otomatis format gambar web (.avif/.jfif -^> .jpg)...
"D:\Project\Klasifikasi Ikan SVM\.venv\Scripts\python.exe" "prepare_dataset_formats.py"
if errorlevel 1 goto :error

echo.
echo [2/7] Cek jumlah dataset...
"D:\Project\Klasifikasi Ikan SVM\.venv\Scripts\python.exe" "check_dataset.py"
if errorlevel 1 goto :error

echo.
echo [3/7] Segmentasi foto baru (otomatis melewati foto lama)...
echo       (Gambar kotak ikan -^> tekan ENTER/SPASI -^> tekan Y untuk simpan)
"D:\Project\Klasifikasi Ikan SVM\.venv\Scripts\python.exe" "sam_segment_fish_full_dataset.py"
if errorlevel 1 goto :error

echo.
echo [4/7] Kompresi ^& resize hasil segmentasi SAM...
"D:\Project\Klasifikasi Ikan SVM\.venv\Scripts\python.exe" "compress_sam_dataset.py"
if errorlevel 1 goto :error

echo.
echo [5/7] Ekstraksi 8 fitur HSV + GLCM ke Excel (Rumus Manual) ^& CSV...
"D:\Project\Klasifikasi Ikan SVM\.venv\Scripts\python.exe" "extract_hsv_glcm_8fitur.py"
if errorlevel 1 goto :error

echo.
echo [6/7] Pelatihan ^& evaluasi ulang model SVM...
"D:\Project\Klasifikasi Ikan SVM\.venv\Scripts\python.exe" "train_svm_model.py"
if errorlevel 1 goto :error

echo.
echo [7/7] Membuka Aplikasi Deteksi Ikan (Kamera ^& Foto)...
"D:\Project\Klasifikasi Ikan SVM\.venv\Scripts\python.exe" "app_deteksi_ikan.py"
goto :end

:error
echo.
echo [ERROR] Ada tahap yang gagal. Cek pesan error di atas.
pause

:end
