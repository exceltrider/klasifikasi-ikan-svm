# Pembuat workbook perhitungan manual lengkap:
# 16 Fitur (4 HSV + 4 GLCM 4-Arah + 8 HOG) -> Standardisasi Z-Score -> SVM RBF One-vs-One (3 Kelas)
# Seluruh rumus Excel aktif (live) dan divalidasi langsung terhadap hasil CSV & Python svm_core.py.

import csv
from pathlib import Path
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from p07_fish_features import (
    CLASS_NAMES,
    FEATURES_16_NAMES,
    extract_16_features_detailed,
    load_image_and_mask,
)
from p09_svm_core import MultiClassSVM

PROJECT_DIR = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_DIR / "dataset_sam_compressed"
OUTPUT_DIR = PROJECT_DIR / "hasil"
FEAT16_CSV_PATH = OUTPUT_DIR / "fitur_16_hsv_glcm_hog.csv"
MODEL_PATH = PROJECT_DIR / "models" / "svm_fish_model.json"
MANUAL_EXCEL_PATH = OUTPUT_DIR / "Perhitungan_Manual_Klasifikasi_Ikan_SVM.xlsx"

NAVY = "0B1628"
SLATE = "1E3A5F"
LIGHT_BLUE = "D9E1F2"
LIGHT_GREEN = "E2F0D9"
PALE_YELLOW = "FFF2CC"
LIGHT_RED = "FCE4D6"
SOFT_GRAY = "F2F4F8"
WHITE = "FFFFFF"
THIN_SIDE = Side(style="thin", color="B8C2CC")
THIN_BORDER = Border(left=THIN_SIDE, right=THIN_SIDE, top=THIN_SIDE, bottom=THIN_SIDE)

FILL_GREEN = PatternFill("solid", fgColor=LIGHT_GREEN)
FILL_YELLOW = PatternFill("solid", fgColor=PALE_YELLOW)
FILL_BLUE = PatternFill("solid", fgColor=LIGHT_BLUE)
FILL_RED = PatternFill("solid", fgColor=LIGHT_RED)
FILL_GRAY = PatternFill("solid", fgColor=SOFT_GRAY)


def _style_hdr(ws, row, c1, c2, color=NAVY, size=10):
    fill = PatternFill("solid", fgColor=color)
    font = Font(bold=True, color=WHITE, size=size)
    align = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for c in range(c1, c2 + 1):
        cell = ws.cell(row, c)
        cell.fill = fill
        cell.font = font
        cell.alignment = align
        cell.border = THIN_BORDER


def _style_title(ws, row, c1, c2, text, color=NAVY, height=26):
    ws.cell(row, c1, text)
    _style_hdr(ws, row, c1, c2, color=color, size=11)
    if c2 > c1:
        ws.merge_cells(start_row=row, start_column=c1, end_row=row, end_column=c2)
    ws.row_dimensions[row].height = height


def _style_subtitle(ws, row, c1, c2, text):
    ws.cell(row, c1, text)
    cell = ws.cell(row, c1)
    cell.font = Font(italic=True, color=SLATE, size=10)
    cell.fill = FILL_GRAY
    cell.alignment = Alignment(horizontal="left", vertical="center")
    for c in range(c1, c2 + 1):
        ws.cell(row, c).fill = FILL_GRAY
        ws.cell(row, c).border = THIN_BORDER
    if c2 > c1:
        ws.merge_cells(start_row=row, start_column=c1, end_row=row, end_column=c2)
    ws.row_dimensions[row].height = 20


def _pick_sample_index(filenames, labels, preferred="patin/Patin (1).png"):
    fn_list = [str(f) for f in filenames]
    if preferred in fn_list:
        return fn_list.index(preferred)
    patin_idxs = [i for i, c in enumerate(labels) if str(c) == "patin"]
    return patin_idxs[0] if patin_idxs else 0


def _pick_class_representatives(filenames, labels):
    fn_list = [str(f) for f in filenames]
    preferred = {
        "patin": "patin/Patin (1).png",
        "gabus": "gabus/Gabus (1).png",
        "lele": "lele/Lele (1).png",
    }
    reps = []
    for cls in CLASS_NAMES:
        pref = preferred.get(cls)
        if pref in fn_list:
            reps.append(fn_list.index(pref))
        else:
            idxs = [i for i, c in enumerate(labels) if str(c) == cls]
            reps.append(idxs[0])
    return reps


def build_manual_calculation_excel(
    filenames,
    labels,
    X16,
    final_model,
    out_path=MANUAL_EXCEL_PATH,
    preferred_sample="patin/Patin (1).png",
):
    filenames = [str(f) for f in filenames]
    labels = [str(c) for c in labels]
    X16 = np.asarray(X16, dtype=np.float64)

    sample_idx = _pick_sample_index(filenames, labels, preferred=preferred_sample)
    sample_rel = filenames[sample_idx]
    sample_cls = labels[sample_idx]
    sample_path = INPUT_DIR / sample_rel
    bgr, mask = load_image_and_mask(sample_path)
    detail_res = extract_16_features_detailed(bgr, mask, sample_count=30)
    feats = detail_res["features"]
    vec16 = detail_res["vector"]
    det = detail_res["details"]
    svm_det = final_model.decision_details(vec16)

    wb = Workbook()

    # Buat 8 sheet dalam urutan pedagogis (sama seperti referensi teman, diperluas untuk HOG & SVM)
    ws_recap = wb.active
    ws_recap.title = "1. Rekap 16 Fitur & Bukti CSV"
    ws_hsv = wb.create_sheet("2. Perhitungan Fitur HSV")
    ws_glcm = wb.create_sheet("3. Perhitungan Fitur GLCM")
    ws_hog = wb.create_sheet("4. Perhitungan Fitur HOG")
    ws_hist = wb.create_sheet("5. Data Histogram HSV (256x128)")
    ws_z = wb.create_sheet("6. Standardisasi Z-Score (201)")
    ws_svm = wb.create_sheet("7. Perhitungan SVM RBF OvO")
    ws_ref = wb.create_sheet("8. Nilai Asli CSV & Python")

    # =========================================================================
    # SHEET 5: 5. Data Histogram HSV (256x128)
    # =========================================================================
    _style_title(
        ws_hist, 1, 1, 10,
        "DATA DISTRIBUSI PIKSEL FOREGROUND HSV KANVAS 256x128 (SUMBER PERHITUNGAN MANUAL)",
        NAVY,
    )
    _style_subtitle(
        ws_hist, 2, 1, 10,
        f"Citra: '{sample_rel}' (Kelas: {sample_cls}) | Resolusi Asli: {det['raw_shape'][1]}x{det['raw_shape'][0]} | "
        f"Kanvas Align: 256x128 | Piksel Foreground (mask=True): {det['canvas_foreground_pixels']:,} piksel",
    )
    hist_headers = [
        "Nilai (k)", "Freq_H (0-179)", "Freq_S (0-255)", "Freq_V (0-255)",
        "k * Freq_H", "k * Freq_S", "k * Freq_V",
        "k^2 * Freq_H", "k^2 * Freq_S", "k^2 * Freq_V",
    ]
    for ci, h in enumerate(hist_headers, 1):
        ws_hist.cell(4, ci, h)
    _style_hdr(ws_hist, 4, 1, 10, SLATE)

    hist_h = det["hist_h"]
    hist_s = det["hist_s"]
    hist_v = det["hist_v"]
    for k_val in range(256):
        r = 5 + k_val
        fh = int(hist_h[k_val]) if k_val < 180 else 0
        fs = int(hist_s[k_val])
        fv = int(hist_v[k_val])
        ws_hist.cell(r, 1, k_val)
        ws_hist.cell(r, 2, fh)
        ws_hist.cell(r, 3, fs)
        ws_hist.cell(r, 4, fv)
        ws_hist.cell(r, 5, f"=A{r}*B{r}")
        ws_hist.cell(r, 6, f"=A{r}*C{r}")
        ws_hist.cell(r, 7, f"=A{r}*D{r}")
        ws_hist.cell(r, 8, f"=(A{r}^2)*B{r}")
        ws_hist.cell(r, 9, f"=(A{r}^2)*C{r}")
        ws_hist.cell(r, 10, f"=(A{r}^2)*D{r}")
        for ci in range(1, 11):
            ws_hist.cell(r, ci).border = THIN_BORDER
            ws_hist.cell(r, ci).number_format = "#,##0"

    # Baris 261: TOTAL
    ws_hist.cell(261, 1, "TOTAL").font = Font(bold=True)
    ws_hist.cell(261, 1).fill = FILL_YELLOW
    ws_hist.cell(261, 1).border = THIN_BORDER
    for ci in range(2, 11):
        col_l = get_column_letter(ci)
        c = ws_hist.cell(261, ci, f"=SUM({col_l}5:{col_l}260)")
        c.font = Font(bold=True)
        c.fill = FILL_YELLOW
        c.border = THIN_BORDER
        c.number_format = "#,##0"

    # Baris 263-264: Ringkasan Mean & Std Populasi (ddof=0)
    ws_hist.cell(263, 1, "MEAN (μ)").font = Font(bold=True)
    ws_hist.cell(263, 1).fill = FILL_GREEN
    ws_hist.cell(263, 1).border = THIN_BORDER
    for ci, sum_col, n_col in [(2, "E", "B"), (3, "F", "C"), (4, "G", "D")]:
        c = ws_hist.cell(263, ci, f"={sum_col}261/{n_col}261")
        c.font = Font(bold=True)
        c.fill = FILL_GREEN
        c.border = THIN_BORDER
        c.number_format = "0.000000"

    ws_hist.cell(264, 1, "STD POPULASI (σ, ddof=0)").font = Font(bold=True)
    ws_hist.cell(264, 1).fill = FILL_GREEN
    ws_hist.cell(264, 1).border = THIN_BORDER
    for ci, sq_col, n_col, mean_col in [(2, "H", "B", "B"), (3, "I", "C", "C"), (4, "J", "D", "D")]:
        c = ws_hist.cell(264, ci, f"=SQRT(MAX(0,{sq_col}261/{n_col}261-{mean_col}263^2))")
        c.font = Font(bold=True)
        c.fill = FILL_GREEN
        c.border = THIN_BORDER
        c.number_format = "0.000000"

    ws_hist.freeze_panes = "B5"
    for ci, w in enumerate([24, 15, 15, 15, 16, 16, 16, 18, 18, 18], 1):
        ws_hist.column_dimensions[get_column_letter(ci)].width = w

    # =========================================================================
    # SHEET 2: 2. Perhitungan Fitur HSV
    # =========================================================================
    _style_title(
        ws_hsv, 2, 2, 15,
        "EKSTRAKSI 4 FITUR WARNA HSV — extract_16_features_from_bgr_mask() (FOREGROUND KANVAS 256x128)",
        NAVY,
    )
    _style_subtitle(
        ws_hsv, 3, 2, 15,
        f"Citra: '{sample_rel}' (Kelas: {sample_cls}) | Hanya piksel objek ikan (canvas_mask = True, N = {det['canvas_foreground_pixels']:,} piksel) yang dihitung",
    )

    ws_hsv.cell(5, 2, "A. Hasil 4 Fitur Warna HSV Asli Project (Formula Live Terhubung ke Sheet 5):").font = Font(bold=True, size=10, color=NAVY)
    hsv_hdr_a = ["No", "Fitur Python", "Sintaks Codingan", "Rumus Matematis", "Rumus Excel (Teks)", "Hasil Perhitungan Excel", "Keterangan"]
    for ci, h in enumerate(hsv_hdr_a, 2):
        ws_hsv.cell(6, ci, h)
    _style_hdr(ws_hsv, 6, 2, 8, SLATE)

    hsv_rows_a = [
        (1, "mean_h", "np.mean(hsv_px[:, 0])", "μH = (1/N) ∑ k·fH(k)",
         "Formula: ='5. Data Histogram HSV (256x128)'!B263", "='5. Data Histogram HSV (256x128)'!B263",
         "Rata-rata warna Hue (0-179) piksel ikan"),
        (2, "mean_s", "np.mean(hsv_px[:, 1])", "μS = (1/N) ∑ k·fS(k)",
         "Formula: ='5. Data Histogram HSV (256x128)'!C263", "='5. Data Histogram HSV (256x128)'!C263",
         "Rata-rata saturasi warna Saturation (0-255)"),
        (3, "mean_v", "np.mean(hsv_px[:, 2])", "μV = (1/N) ∑ k·fV(k)",
         "Formula: ='5. Data Histogram HSV (256x128)'!D263", "='5. Data Histogram HSV (256x128)'!D263",
         "Rata-rata kecerahan Value (0-255)"),
        (4, "std_v", "np.std(hsv_px[:, 2], ddof=0)", "σV = √( (1/N)∑V² - μV² )",
         "Formula: ='5. Data Histogram HSV (256x128)'!D264", "='5. Data Histogram HSV (256x128)'!D264",
         "Standar deviasi populasi kecerahan Value (ddof=0)"),
    ]
    for idx_r, (no, fn, syn, math_s, f_txt, f_live, desc) in enumerate(hsv_rows_a, start=7):
        ws_hsv.cell(idx_r, 2, no).alignment = Alignment(horizontal="center")
        ws_hsv.cell(idx_r, 3, fn).font = Font(bold=True)
        ws_hsv.cell(idx_r, 4, syn)
        ws_hsv.cell(idx_r, 5, math_s)
        ws_hsv.cell(idx_r, 6, f_txt)
        c_val = ws_hsv.cell(idx_r, 7, f_live)
        c_val.fill = FILL_GREEN
        c_val.font = Font(bold=True)
        c_val.number_format = "0.000000"
        ws_hsv.cell(idx_r, 8, desc)
        for ci in range(2, 9):
            ws_hsv.cell(idx_r, ci).border = THIN_BORDER

    # Bagian B: Dekomposisi Statistik Populasi H, S, V
    ws_hsv.cell(13, 2, "B. Rincian Dekomposisi Komponen Statistik Populasi (N Piksel Foreground):").font = Font(bold=True, size=10, color=NAVY)
    hsv_hdr_b = ["No", "Parameter Matematis", "Notasi Rumus", "Kanal Hue (H)", "Kanal Saturation (S)", "Kanal Value (V)", "Keterangan & Cara Hitung"]
    for ci, h in enumerate(hsv_hdr_b, 2):
        ws_hsv.cell(14, ci, h)
    _style_hdr(ws_hsv, 14, 2, 8, SLATE)

    hsv_rows_b = [
        (1, "Jumlah Piksel Foreground (N)", "N = ∑ f(k)",
         "='5. Data Histogram HSV (256x128)'!B261", "='5. Data Histogram HSV (256x128)'!C261", "='5. Data Histogram HSV (256x128)'!D261",
         "#,##0", "Total piksel objek ikan (background diabaikan)"),
        (2, "Total Penjumlahan Intensitas (∑ x)", "∑ x = ∑ k · f(k)",
         "='5. Data Histogram HSV (256x128)'!E261", "='5. Data Histogram HSV (256x128)'!F261", "='5. Data Histogram HSV (256x128)'!G261",
         "#,##0", "Jumlah seluruh nilai kanal pada piksel foreground"),
        (3, "Rata-rata / Mean (μ)", "μ = (∑ x) / N",
         "=E16/E15", "=F16/F15", "=G16/G15",
         "0.000000", "Mean populasi = np.mean(...)"),
        (4, "Total Kuadrat Intensitas (∑ x²)", "∑ x² = ∑ k² · f(k)",
         "='5. Data Histogram HSV (256x128)'!H261", "='5. Data Histogram HSV (256x128)'!I261", "='5. Data Histogram HSV (256x128)'!J261",
         "#,##0", "Jumlah kuadrat intensitas untuk identitas varians"),
        (5, "Jumlah Kuadrat Deviasi ∑(x - μ)²", "∑(x-μ)² = ∑x² - N·μ²",
         "=E18-E15*E17^2", "=F18-F15*F17^2", "=G18-G15*G17^2",
         "#,##0.00", "Setara fungsi DEVSQ atas seluruh piksel foreground"),
        (6, "Varians Populasi (σ²)", "σ² = ∑(x - μ)² / N",
         "=E19/E15", "=F19/F15", "=G19/G15",
         "0.000000", "Ragam populasi (pembagi N, ddof=0)"),
        (7, "Standar Deviasi Populasi (σ)", "σ = √(σ²)",
         "=SQRT(MAX(0,E20))", "=SQRT(MAX(0,F20))", "=SQRT(MAX(0,G20))",
         "0.000000", "Simpangan baku populasi (std_v diambil dari kolom V)"),
    ]
    for idx_r, (no, par, nota, fh, fs, fv, fmt, desc) in enumerate(hsv_rows_b, start=15):
        ws_hsv.cell(idx_r, 2, no).alignment = Alignment(horizontal="center")
        ws_hsv.cell(idx_r, 3, par).font = Font(bold=(no in (3, 7)))
        ws_hsv.cell(idx_r, 4, nota)
        for ci, formula in [(5, fh), (6, fs), (7, fv)]:
            c = ws_hsv.cell(idx_r, ci, formula)
            c.number_format = fmt
            if no in (3, 7):
                c.fill = FILL_YELLOW
                c.font = Font(bold=True)
        ws_hsv.cell(idx_r, 8, desc)
        for ci in range(2, 9):
            ws_hsv.cell(idx_r, ci).border = THIN_BORDER

    # Bagian C: Panduan Konversi RGB -> HSV OpenCV & Kuantisasi Gray 8 Level
    ws_hsv.cell(24, 2, "C. Panduan Matematis Konversi Piksel RGB ke HSV (OpenCV) & Grayscale 8 Level (Project Ikan):").font = Font(bold=True, size=10, color=NAVY)
    guide_rows = [
        ("1. Value (V)", "V = MAX(R, G, B)", "Intensitas maksimum kanal R, G, B (0-255)."),
        ("2. Minimum (m) & Delta (Δ)", "m = MIN(R, G, B),   Δ = V - m", "Rentang warna antar kanal piksel."),
        ("3. Saturation (S)", "S = IF(V=0, 0, ROUND(255 * Δ / V, 0))", "Skala saturasi OpenCV [0..255]."),
        ("4. Hue OpenCV (H)", "H = MOD(ROUND(Derajat / 2, 0), 180)", "Derajat 0°-360° dibagi 2 agar muat 8-bit [0..179]."),
        ("   - Jika V = R", "Derajat = 60*(G-B)/Δ (jika G>=B) atau 360 + 60*(G-B)/Δ", "Sudut warna dominan merah."),
        ("   - Jika V = G", "Derajat = 120 + 60*(B-R)/Δ", "Sudut warna dominan hijau."),
        ("   - Jika V = B", "Derajat = 240 + 60*(R-G)/Δ", "Sudut warna dominan biru."),
        ("5. Grayscale & 8 Level GLCM", "Gray = ROUND(0.299R+0.587G+0.114B,0) ; Level = INT(Gray*8/256)", "Kuantisasi 8 level (0..7) sesuai fish_features.py (GLCM_LEVELS=8)."),
    ]
    for idx_g, (k, f, d) in enumerate(guide_rows, start=25):
        ws_hsv.cell(idx_g, 2, k).font = Font(bold=True)
        ws_hsv.cell(idx_g, 3, f)
        ws_hsv.merge_cells(start_row=idx_g, start_column=3, end_row=idx_g, end_column=5)
        ws_hsv.cell(idx_g, 6, d)
        ws_hsv.merge_cells(start_row=idx_g, start_column=6, end_row=idx_g, end_column=8)
        for ci in range(2, 9):
            ws_hsv.cell(idx_g, ci).border = THIN_BORDER
            ws_hsv.cell(idx_g, ci).fill = FILL_GRAY if idx_g % 2 == 0 else PatternFill(fill_type=None)

    # Bagian D: Simulasi 30 Piksel Foreground Kanvas 256x128
    ws_hsv.cell(35, 2, "D. Tabel Simulasi Konversi Manual 30 Piksel Foreground Ikan (Kanvas 256x128, Rumus Live Excel):").font = Font(bold=True, size=10, color=NAVY)
    px_hdrs = [
        "Piksel & Koordinat (y, x)", "R (Input)", "G (Input)", "B (Input)",
        "V = MAX", "m = MIN", "Delta = V-m", "S (Excel)", "H OpenCV (Excel)",
        "Grayscale", "Gray 8-Lv (0-7)", "H (OpenCV Py)", "S (OpenCV Py)", "Gray 8-Lv (Py)",
    ]
    for ci, h in enumerate(px_hdrs, 2):
        ws_hsv.cell(36, ci, h)
    _style_hdr(ws_hsv, 36, 2, 15, SLATE)

    for idx_p, px in enumerate(det["sample_pixels"], start=37):
        ws_hsv.cell(idx_p, 2, f"P_{px['id']:02d} (y={px['y']}, x={px['x']})")
        ws_hsv.cell(idx_p, 3, px["r"])
        ws_hsv.cell(idx_p, 4, px["g"])
        ws_hsv.cell(idx_p, 5, px["b"])
        ws_hsv.cell(idx_p, 6, f"=MAX(C{idx_p}:E{idx_p})")
        ws_hsv.cell(idx_p, 7, f"=MIN(C{idx_p}:E{idx_p})")
        ws_hsv.cell(idx_p, 8, f"=F{idx_p}-G{idx_p}")
        ws_hsv.cell(idx_p, 9, f"=IF(F{idx_p}=0,0,ROUND(255*H{idx_p}/F{idx_p},0))")
        ws_hsv.cell(
            idx_p, 10,
            f"=MOD(ROUND(IF(H{idx_p}=0,0,IF(F{idx_p}=C{idx_p},IF(D{idx_p}>=E{idx_p},"
            f"60*(D{idx_p}-E{idx_p})/H{idx_p},360+60*(D{idx_p}-E{idx_p})/H{idx_p}),"
            f"IF(F{idx_p}=D{idx_p},120+60*(E{idx_p}-C{idx_p})/H{idx_p},"
            f"240+60*(C{idx_p}-D{idx_p})/H{idx_p})))/2,0),180)",
        )
        ws_hsv.cell(idx_p, 11, f"=ROUND(0.299*C{idx_p}+0.587*D{idx_p}+0.114*E{idx_p},0)")
        ws_hsv.cell(idx_p, 12, f"=MIN(7,INT(K{idx_p}*8/256))")
        ws_hsv.cell(idx_p, 13, px["h_cv"]).fill = FILL_GRAY
        ws_hsv.cell(idx_p, 14, px["s_cv"]).fill = FILL_GRAY
        ws_hsv.cell(idx_p, 15, px["gray_level_8"]).fill = FILL_GRAY
        for ci in range(2, 16):
            ws_hsv.cell(idx_p, ci).border = THIN_BORDER
            if ci >= 3:
                ws_hsv.cell(idx_p, ci).alignment = Alignment(horizontal="center")

    for ci, w in enumerate([4, 24, 15, 22, 24, 34, 18, 34, 12, 14, 13, 14, 14, 14, 14], 1):
        ws_hsv.column_dimensions[get_column_letter(ci)].width = w

    # =========================================================================
    # SHEET 3: 3. Perhitungan Fitur GLCM (8x8, 6 Offset Multi-Arah)
    # =========================================================================
    _style_title(
        ws_glcm, 2, 2, 22,
        "EKSTRAKSI 4 FITUR TEKSTUR GLCM MULTI-ARAH — _calculate_multidir_glcm() (8 LEVEL, 6 OFFSET)",
        NAVY,
    )
    _style_subtitle(
        ws_glcm, 3, 2, 22,
        f"Citra: '{sample_rel}' | Grayscale 8 Level (0-7) -> 6 Matriks Simetris (0°, 45°, 90°, 135°, d=1 & d=2) -> Rata-rata Normalisasi P_avg(i,j) -> 4 Fitur Haralick",
    )

    # Susun 6 matriks per-offset terlebih dahulu agar alamat barisnya diketahui pasti
    glcm_det = det["glcm"]
    offset_norm_starts = []
    offset_norm_sum_cells = []
    cur_row = 24
    ws_glcm.cell(cur_row, 2, "C. Enam Matriks Kookurensi Simetris Raw C_k(i,j) [Kiri] & Normalisasi P_k(i,j) [Kanan] (8x8):").font = Font(bold=True, size=10, color=NAVY)
    cur_row += 1

    for idx_o, off in enumerate(glcm_det["per_offset"], start=1):
        title_r = cur_row
        ws_glcm.cell(title_r, 2, f"Offset {idx_o}: {off['label']} [dy={off['dy']}, dx={off['dx']}] — Raw C_{idx_o}(i,j)")
        _style_hdr(ws_glcm, title_r, 2, 11, SLATE, size=9)
        ws_glcm.merge_cells(start_row=title_r, start_column=2, end_row=title_r, end_column=11)

        ws_glcm.cell(title_r, 13, f"Normalisasi P_{idx_o}(i,j) = C_{idx_o}(i,j) / Total Pasangan")
        _style_hdr(ws_glcm, title_r, 13, 22, SLATE, size=9)
        ws_glcm.merge_cells(start_row=title_r, start_column=13, end_row=title_r, end_column=22)

        hdr_r = title_r + 1
        ws_glcm.cell(hdr_r, 2, "i \\ j")
        ws_glcm.cell(hdr_r, 13, "i \\ j")
        for lv in range(8):
            ws_glcm.cell(hdr_r, 3 + lv, lv)
            ws_glcm.cell(hdr_r, 14 + lv, lv)
        ws_glcm.cell(hdr_r, 11, "Total Baris")
        ws_glcm.cell(hdr_r, 22, "Sum Baris")
        _style_hdr(ws_glcm, hdr_r, 2, 11, NAVY, size=9)
        _style_hdr(ws_glcm, hdr_r, 13, 22, NAVY, size=9)

        data_r0 = hdr_r + 1
        tot_r = data_r0 + 8
        offset_norm_starts.append(data_r0)
        offset_norm_sum_cells.append(f"$V${tot_r}")

        counts = off["counts"]
        for i in range(8):
            r = data_r0 + i
            ws_glcm.cell(r, 2, i).font = Font(bold=True)
            ws_glcm.cell(r, 2).fill = FILL_BLUE
            ws_glcm.cell(r, 2).border = THIN_BORDER
            ws_glcm.cell(r, 13, i).font = Font(bold=True)
            ws_glcm.cell(r, 13).fill = FILL_BLUE
            ws_glcm.cell(r, 13).border = THIN_BORDER
            for j in range(8):
                rc = ws_glcm.cell(r, 3 + j, int(counts[i, j]))
                rc.border = THIN_BORDER
                rc.number_format = "#,##0"
                raw_col = get_column_letter(3 + j)
                nc = ws_glcm.cell(r, 14 + j, f"=IF($K${tot_r}=0,0,{raw_col}{r}/$K${tot_r})")
                nc.border = THIN_BORDER
                nc.number_format = "0.00000"
            c_rt = ws_glcm.cell(r, 11, f"=SUM(C{r}:J{r})")
            c_rt.border = THIN_BORDER
            c_rt.font = Font(bold=True)
            c_rt.number_format = "#,##0"
            c_nt = ws_glcm.cell(r, 22, f"=SUM(N{r}:U{r})")
            c_nt.border = THIN_BORDER
            c_nt.font = Font(bold=True)
            c_nt.number_format = "0.00000"

        ws_glcm.cell(tot_r, 2, "Total").font = Font(bold=True)
        ws_glcm.cell(tot_r, 2).fill = FILL_YELLOW
        ws_glcm.cell(tot_r, 2).border = THIN_BORDER
        ws_glcm.cell(tot_r, 13, "Total").font = Font(bold=True)
        ws_glcm.cell(tot_r, 13).fill = FILL_YELLOW
        ws_glcm.cell(tot_r, 13).border = THIN_BORDER
        for j in range(8):
            rc_l = get_column_letter(3 + j)
            nc_l = get_column_letter(14 + j)
            c1 = ws_glcm.cell(tot_r, 3 + j, f"=SUM({rc_l}{data_r0}:{rc_l}{data_r0+7})")
            c1.fill = FILL_YELLOW
            c1.font = Font(bold=True)
            c1.border = THIN_BORDER
            c1.number_format = "#,##0"
            c2 = ws_glcm.cell(tot_r, 14 + j, f"=SUM({nc_l}{data_r0}:{nc_l}{data_r0+7})")
            c2.fill = FILL_YELLOW
            c2.font = Font(bold=True)
            c2.border = THIN_BORDER
            c2.number_format = "0.00000"
        c_all_raw = ws_glcm.cell(tot_r, 11, f"=SUM(K{data_r0}:K{data_r0+7})")
        c_all_raw.fill = FILL_YELLOW
        c_all_raw.font = Font(bold=True)
        c_all_raw.border = THIN_BORDER
        c_all_raw.number_format = "#,##0"

        c_all_norm = ws_glcm.cell(tot_r, 22, f"=SUM(V{data_r0}:V{data_r0+7})")
        c_all_norm.fill = FILL_YELLOW
        c_all_norm.font = Font(bold=True)
        c_all_norm.border = THIN_BORDER
        c_all_norm.number_format = "0.00000"

        cur_row = tot_r + 2

    # Bagian D: Matriks GLCM Gabungan Rata-Rata 6 Offset P_avg(i,j) + Marginal
    avg_title_r = cur_row
    ws_glcm.cell(avg_title_r, 2, "D. Matriks GLCM Gabungan Rata-Rata 6 Offset P_avg(i,j) & Distribusi Marginal (Rumus Live):").font = Font(bold=True, size=10, color=NAVY)
    avg_hdr_r = avg_title_r + 1
    ws_glcm.cell(avg_hdr_r, 2, "Level i \\ j")
    for lv in range(8):
        ws_glcm.cell(avg_hdr_r, 3 + lv, lv)
    ws_glcm.cell(avg_hdr_r, 11, "p_i(i) (SUM)")
    ws_glcm.cell(avg_hdr_r, 12, "i * p_i(i)")
    ws_glcm.cell(avg_hdr_r, 13, "(i - μi)² * p_i(i)")
    _style_hdr(ws_glcm, avg_hdr_r, 2, 13, NAVY, size=9)

    avg_r0 = avg_hdr_r + 1
    avg_r1 = avg_r0 + 7
    avg_tot_r = avg_r1 + 1
    denom_expr = f"SUM({','.join(offset_norm_sum_cells)})"

    for i in range(8):
        r = avg_r0 + i
        ws_glcm.cell(r, 2, i).font = Font(bold=True)
        ws_glcm.cell(r, 2).fill = FILL_BLUE
        ws_glcm.cell(r, 2).border = THIN_BORDER
        for j in range(8):
            nc_l = get_column_letter(14 + j)
            terms = "+".join(f"{nc_l}{o_r0 + i}" for o_r0 in offset_norm_starts)
            c = ws_glcm.cell(r, 3 + j, f"=({terms})/{denom_expr}")
            c.border = THIN_BORDER
            c.number_format = "0.000000"
        c_pi = ws_glcm.cell(r, 11, f"=SUM(C{r}:J{r})")
        c_mi = ws_glcm.cell(r, 12, f"=$B{r}*K{r}")
        c_vi = ws_glcm.cell(r, 13, f"=($B{r}-$F$15)^2*K{r}")
        for c in (c_pi, c_mi, c_vi):
            c.border = THIN_BORDER
            c.number_format = "0.000000"

    ws_glcm.cell(avg_tot_r, 2, "Total p_j(j)").font = Font(bold=True)
    ws_glcm.cell(avg_tot_r, 2).fill = FILL_YELLOW
    ws_glcm.cell(avg_tot_r, 2).border = THIN_BORDER
    for j in range(8):
        col_l = get_column_letter(3 + j)
        c = ws_glcm.cell(avg_tot_r, 3 + j, f"=SUM({col_l}{avg_r0}:{col_l}{avg_r1})")
        c.fill = FILL_YELLOW
        c.font = Font(bold=True)
        c.border = THIN_BORDER
        c.number_format = "0.000000"
    for ci, col_l in [(11, "K"), (12, "L"), (13, "M")]:
        c = ws_glcm.cell(avg_tot_r, ci, f"=SUM({col_l}{avg_r0}:{col_l}{avg_r1})")
        c.fill = FILL_GREEN if ci in (12, 13) else FILL_YELLOW
        c.font = Font(bold=True)
        c.border = THIN_BORDER
        c.number_format = "0.000000"

    # Bagian E-H: 4 Matriks Kontribusi 8x8 (2 baris x 2 kolom: kiri B..J, kanan L..T)
    comp_specs = [
        ("E. Matriks Kontribusi Contrast: (i - j)² * P_avg(i,j)", "TOTAL CONTRAST:",
         lambda ar, ac: f"=($B{ar}-{ac}${avg_hdr_r})^2*{ac}{ar}"),
        ("F. Matriks Kontribusi Dissimilarity: |i - j| * P_avg(i,j)", "TOTAL DISSIMILARITY:",
         lambda ar, ac: f"=ABS($B{ar}-{ac}${avg_hdr_r})*{ac}{ar}"),
        ("G. Matriks Kontribusi Homogeneity: P_avg(i,j) / (1 + (i - j)²)", "TOTAL HOMOGENEITY:",
         lambda ar, ac: f"={ac}{ar}/(1+($B{ar}-{ac}${avg_hdr_r})^2)"),
        ("H. Matriks Kontribusi Kovariansi: (i - μi)(j - μj) * P_avg(i,j)", "TOTAL KOVARIANSI:",
         lambda ar, ac: f"=($B{ar}-$F$15)*({ac}${avg_hdr_r}-$F$16)*{ac}{ar}"),
    ]

    comp_tot_cells = []
    comp_base_row = avg_tot_r + 2
    for idx_c, (ctitle, clbl, fn_formula) in enumerate(comp_specs):
        block_r = comp_base_row + (idx_c // 2) * 13
        col_off = 2 if (idx_c % 2 == 0) else 13
        ws_glcm.cell(block_r, col_off, ctitle)
        _style_hdr(ws_glcm, block_r, col_off, col_off + 8, SLATE, size=9)
        ws_glcm.merge_cells(start_row=block_r, start_column=col_off, end_row=block_r, end_column=col_off + 8)

        tot_line = block_r + 1
        ws_glcm.cell(tot_line, col_off, clbl).font = Font(bold=True)
        ws_glcm.merge_cells(start_row=tot_line, start_column=col_off, end_row=tot_line, end_column=col_off + 1)
        m_r0 = block_r + 3
        m_r1 = m_r0 + 7
        c_start_l = get_column_letter(col_off + 1)
        c_end_l = get_column_letter(col_off + 8)
        tot_cell_coord = f"{get_column_letter(col_off + 2)}{tot_line}"
        comp_tot_cells.append(tot_cell_coord)
        c_tot = ws_glcm.cell(tot_line, col_off + 2, f"=SUM({c_start_l}{m_r0}:{c_end_l}{m_r1})")
        c_tot.font = Font(bold=True)
        c_tot.fill = FILL_GREEN
        c_tot.border = THIN_BORDER
        c_tot.number_format = "0.000000"

        hdr_line = block_r + 2
        ws_glcm.cell(hdr_line, col_off, "i \\ j")
        for lv in range(8):
            ws_glcm.cell(hdr_line, col_off + 1 + lv, lv)
        _style_hdr(ws_glcm, hdr_line, col_off, col_off + 8, NAVY, size=9)

        for i in range(8):
            r = m_r0 + i
            ar = avg_r0 + i
            ws_glcm.cell(r, col_off, i).font = Font(bold=True)
            ws_glcm.cell(r, col_off).fill = FILL_BLUE
            ws_glcm.cell(r, col_off).border = THIN_BORDER
            for j in range(8):
                ac = get_column_letter(3 + j)
                cell = ws_glcm.cell(r, col_off + 1 + j, fn_formula(ar, ac))
                cell.border = THIN_BORDER
                cell.number_format = "0.000000"

    con_cell, dis_cell, hom_cell, cov_cell = comp_tot_cells

    # Sekarang isi Bagian A & B di bagian atas Sheet 3 (merujuk tepat ke sel yang sudah terbuat)
    ws_glcm.cell(5, 2, "A. Hasil 4 Fitur Tekstur GLCM Multi-Arah (Dihitung 100% Dinamis dari Matriks P_avg):").font = Font(bold=True, size=10, color=NAVY)
    glcm_hdr_a = ["No", "Nama Fitur Python", "Sintaks Codingan", "Rumus Matematis", "Rumus Excel (Teks)", "Hasil Perhitungan Excel", "Keterangan Fitur"]
    for ci, h in enumerate(glcm_hdr_a, 2):
        ws_glcm.cell(6, ci, h)
    _style_hdr(ws_glcm, 6, 2, 8, SLATE)

    glcm_rows_a = [
        (1, "glcm_contrast", "_calculate_multidir_glcm()['contrast']", "∑ p(i,j) · (i - j)²",
         f"Formula: ={con_cell}", f"={con_cell}", "Variasi kontras intensitas lokal 4-arah"),
        (2, "glcm_dissimilarity", "_calculate_multidir_glcm()['dissimilarity']", "∑ p(i,j) · |i - j|",
         f"Formula: ={dis_cell}", f"={dis_cell}", "Perbedaan linier pasangan tingkat keabuan"),
        (3, "glcm_homogeneity", "_calculate_multidir_glcm()['homogeneity']", "∑ p(i,j) / (1 + (i - j)²)",
         f"Formula: ={hom_cell}", f"={hom_cell}", "Keseragaman tekstur sisik/kulit ikan"),
        (4, "glcm_correlation", "_calculate_multidir_glcm()['correlation']", "∑ (i-μi)(j-μj)p(i,j) / (σi·σj)",
         f"Formula: =IF(F19*F20=0,0,{cov_cell}/(F19*F20))", f"=IF(F19*F20=0,0,{cov_cell}/(F19*F20))",
         "Korelasi linier tingkat keabuan antar piksel bertetangga"),
    ]
    for idx_r, (no, fn, syn, m_s, f_txt, f_live, desc) in enumerate(glcm_rows_a, start=7):
        ws_glcm.cell(idx_r, 2, no).alignment = Alignment(horizontal="center")
        ws_glcm.cell(idx_r, 3, fn).font = Font(bold=True)
        ws_glcm.cell(idx_r, 4, syn)
        ws_glcm.cell(idx_r, 5, m_s)
        ws_glcm.cell(idx_r, 6, f_txt)
        c_v = ws_glcm.cell(idx_r, 7, f_live)
        c_v.fill = FILL_GREEN
        c_v.font = Font(bold=True)
        c_v.number_format = "0.000000"
        ws_glcm.cell(idx_r, 8, desc)
        for ci in range(2, 9):
            ws_glcm.cell(idx_r, ci).border = THIN_BORDER

    ws_glcm.cell(13, 2, "B. Parameter Statistik Distribusi Marginal GLCM (Simetris: μi = μj, σi = σj):").font = Font(bold=True, size=10, color=NAVY)
    glcm_hdr_b = ["No", "Parameter Distribusi", "Notasi Matematis", "Rumus Excel (Teks)", "Nilai Perhitungan Excel", "Keterangan"]
    for ci, h in enumerate(glcm_hdr_b, 2):
        ws_glcm.cell(14, ci, h)
    _style_hdr(ws_glcm, 14, 2, 7, SLATE)

    glcm_rows_b = [
        (1, "Mean Baris GLCM (μi)", "μi = ∑ i · p_i(i)", f"Formula: =L{avg_tot_r}", f"=L{avg_tot_r}", "Total kolom i*p_i(i) pada matriks P_avg"),
        (2, "Mean Kolom GLCM (μj)", "μj = ∑ j · p_j(j)", f"Formula: =L{avg_tot_r}", f"=L{avg_tot_r}", "Matriks simetris => μj = μi"),
        (3, "Varians Baris GLCM (σi²)", "σi² = ∑ (i - μi)² · p_i(i)", f"Formula: =M{avg_tot_r}", f"=M{avg_tot_r}", "Total kolom (i-μi)²*p_i(i) pada matriks P_avg"),
        (4, "Varians Kolom GLCM (σj²)", "σj² = ∑ (j - μj)² · p_j(j)", f"Formula: =M{avg_tot_r}", f"=M{avg_tot_r}", "Matriks simetris => σj² = σi²"),
        (5, "Standar Deviasi Baris (σi)", "σi = √(σi²)", "Formula: =SQRT(MAX(0,F17))", "=SQRT(MAX(0,F17))", "Akar varians baris (sel F17)"),
        (6, "Standar Deviasi Kolom (σj)", "σj = √(σj²)", "Formula: =SQRT(MAX(0,F18))", "=SQRT(MAX(0,F18))", "Akar varians kolom (sel F18)"),
        (7, "Kovariansi Korelasi (Cov)", "Cov = ∑ (i-μi)(j-μj)p(i,j)", f"Formula: ={cov_cell}", f"={cov_cell}", "Total matriks kontribusi kovariansi (Bagian H)"),
    ]
    for idx_r, (no, par, nota, f_txt, f_live, desc) in enumerate(glcm_rows_b, start=15):
        ws_glcm.cell(idx_r, 2, no).alignment = Alignment(horizontal="center")
        ws_glcm.cell(idx_r, 3, par).font = Font(bold=(no in (1, 5, 7)))
        ws_glcm.cell(idx_r, 4, nota)
        ws_glcm.cell(idx_r, 5, f_txt)
        c_v = ws_glcm.cell(idx_r, 6, f_live)
        c_v.fill = FILL_YELLOW
        c_v.font = Font(bold=True)
        c_v.number_format = "0.000000"
        ws_glcm.cell(idx_r, 7, desc)
        for ci in range(2, 8):
            ws_glcm.cell(idx_r, ci).border = THIN_BORDER

    for ci in range(2, 23):
        ws_glcm.column_dimensions[get_column_letter(ci)].width = 12
    ws_glcm.column_dimensions["B"].width = 16
    ws_glcm.column_dimensions["C"].width = 22
    ws_glcm.column_dimensions["D"].width = 26
    ws_glcm.column_dimensions["E"].width = 26
    ws_glcm.column_dimensions["F"].width = 28
    ws_glcm.column_dimensions["G"].width = 18
    ws_glcm.column_dimensions["H"].width = 32

    # =========================================================================
    # SHEET 4: 4. Perhitungan Fitur HOG (8 Bin + Normalisasi L2 + Simulasi Sobel)
    # =========================================================================
    _style_title(
        ws_hog, 2, 2, 13,
        "EKSTRAKSI 8 FITUR BENTUK HOG — _calculate_hog_8bins() (CLAHE + SOBEL 3x3 + NORMALISASI L2)",
        NAVY,
    )
    _style_subtitle(
        ws_hog, 3, 2, 13,
        f"Citra: '{sample_rel}' | Kanvas Align 256x128 -> CLAHE (clip=2.0, grid=4x4) -> Resize 128x64 -> Sobel Gx,Gy -> 8 Bin (0°-180°) Zona Kiri & Kanan -> Normalisasi L2",
    )

    ws_hog.cell(5, 2, "A. Perhitungan 8 Fitur HOG (hog_0 s.d. hog_7) 100% Rumus Live Excel:").font = Font(bold=True, size=10, color=NAVY)
    hog_hdrs = [
        "Bin Fitur", "Rentang Sudut", "h_left_raw (x<64)", "h_right_raw (x>=64)",
        "h_left_norm (L2)", "h_right_norm (L2)", "hog_sum (L+R)",
        "Hasil HOG Final (Excel)", "Nilai Asli CSV", "Selisih", "Status Validasi",
    ]
    for ci, h in enumerate(hog_hdrs, 2):
        ws_hog.cell(6, ci, h)
    _style_hdr(ws_hog, 6, 2, 12, SLATE)

    hog_det = det["hog"]
    for b_i in range(8):
        r = 7 + b_i
        csv_r = 15 + b_i  # hog_0..hog_7 di Sheet 8 baris 15..22
        ang0 = b_i * 22.5
        ang1 = (b_i + 1) * 22.5
        ws_hog.cell(r, 2, f"hog_{b_i}").font = Font(bold=True)
        ws_hog.cell(r, 3, f"{ang0:.1f}° - {ang1:.1f}°").alignment = Alignment(horizontal="center")
        ws_hog.cell(r, 4, float(hog_det["h_left_raw"][b_i])).number_format = "0.000000"
        ws_hog.cell(r, 5, float(hog_det["h_right_raw"][b_i])).number_format = "0.000000"
        ws_hog.cell(r, 6, f"=D{r}/($D$15+0.000001)").number_format = "0.000000"
        ws_hog.cell(r, 7, f"=E{r}/($E$15+0.000001)").number_format = "0.000000"
        ws_hog.cell(r, 8, f"=F{r}+G{r}").number_format = "0.000000"
        c_fin = ws_hog.cell(r, 9, f"=H{r}/($H$15+0.000001)")
        c_fin.fill = FILL_GREEN
        c_fin.font = Font(bold=True)
        c_fin.number_format = "0.000000"
        c_csv = ws_hog.cell(r, 10, f"='8. Nilai Asli CSV & Python'!D{csv_r}")
        c_csv.number_format = "0.000000"
        c_dif = ws_hog.cell(r, 11, f"=I{r}-J{r}")
        c_dif.number_format = "0.000000"
        c_st = ws_hog.cell(r, 12, f'=IF(ABS(K{r})<0.00001,"COCOK 100% PERSIS","BEDA")')
        c_st.fill = FILL_GREEN
        c_st.alignment = Alignment(horizontal="center")
        for ci in range(2, 13):
            ws_hog.cell(r, ci).border = THIN_BORDER

    # Baris 15: Norma L2 = SQRT(SUMSQ(...))
    ws_hog.cell(15, 2, "NORMA L2 (||v||₂)").font = Font(bold=True)
    ws_hog.cell(15, 3, "√(∑ v_k²)").alignment = Alignment(horizontal="center")
    for ci, col_l in [(4, "D"), (5, "E"), (6, "F"), (7, "G"), (8, "H"), (9, "I")]:
        c = ws_hog.cell(15, ci, f"=SQRT(SUMSQ({col_l}7:{col_l}14))")
        c.font = Font(bold=True)
        c.fill = FILL_YELLOW
        c.number_format = "0.000000"
    for ci in range(2, 13):
        ws_hog.cell(15, ci).border = THIN_BORDER
        if ci in (2, 3):
            ws_hog.cell(15, ci).fill = FILL_YELLOW

    # Bagian B: Panduan Matematis HOG
    ws_hog.cell(17, 2, "B. Rumus Matematis Tahapan HOG 8-Bin (Sesuai fish_features.py):").font = Font(bold=True, size=10, color=NAVY)
    hog_guide = [
        ("1. Magnitudo Gradien Sobel", "M(x,y) = √(Gx² + Gy²)", "Menangkap kekuatan tepi siluet tubuh, sirip, dan ekor ikan."),
        ("2. Orientasi Gradien (Unsigned)", "θ(x,y) = (atan2(Gy, Gx) · 180/π) mod 180°", "Rentang 0°-180° dibagi 8 bin masing-masing selebar 22,5°."),
        ("3. Histogram Berbobot 2 Zona", "h_left[b] = ∑_{x<64, bin=b} M ;  h_right[b] = ∑_{x>=64, bin=b} M", "Memisahkan profil kepala/badan depan dan ekor/belakang."),
        ("4. Normalisasi L2 & Gabungan", "ĥ_L = h_L/(||h_L||₂+ε), ĥ_R = h_R/(||h_R||₂+ε), hog = (ĥ_L+ĥ_R)/(||ĥ_L+ĥ_R||₂+ε)", "ε = 10⁻⁶; menghasilkan vektor bentuk tahan perubahan pencahayaan."),
    ]
    for idx_g, (k, f, d) in enumerate(hog_guide, start=18):
        ws_hog.cell(idx_g, 2, k).font = Font(bold=True)
        ws_hog.merge_cells(start_row=idx_g, start_column=2, end_row=idx_g, end_column=3)
        ws_hog.cell(idx_g, 4, f)
        ws_hog.merge_cells(start_row=idx_g, start_column=4, end_row=idx_g, end_column=8)
        ws_hog.cell(idx_g, 9, d)
        ws_hog.merge_cells(start_row=idx_g, start_column=9, end_row=idx_g, end_column=12)
        for ci in range(2, 13):
            ws_hog.cell(idx_g, ci).border = THIN_BORDER

    # Bagian C: Simulasi 30 Piksel Gradien Sobel (128x64)
    ws_hog.cell(24, 2, "C. Simulasi Perhitungan Manual Gradien Sobel -> Bin Orientasi HOG (30 Piksel Sampel 128x64):").font = Font(bold=True, size=10, color=NAVY)
    grad_hdrs = [
        "Sampel", "x (0-127)", "y (0-63)", "Gx (Sobel)", "Gy (Sobel)",
        "Magnitudo M (Excel)", "Sudut θ 0-180° (Excel)", "Bin HOG (Excel)", "Zona (Excel)",
        "Mag (Python)", "Sudut (Python)", "Bin (Python)",
    ]
    for ci, h in enumerate(grad_hdrs, 2):
        ws_hog.cell(25, ci, h)
    _style_hdr(ws_hog, 25, 2, 13, SLATE)

    for idx_g, g in enumerate(hog_det["sample_gradients"], start=26):
        ws_hog.cell(idx_g, 2, f"G_{g['id']:02d}")
        ws_hog.cell(idx_g, 3, g["x"])
        ws_hog.cell(idx_g, 4, g["y"])
        ws_hog.cell(idx_g, 5, g["gx"]).number_format = "0.0000"
        ws_hog.cell(idx_g, 6, g["gy"]).number_format = "0.0000"
        ws_hog.cell(idx_g, 7, f"=SQRT(E{idx_g}^2+F{idx_g}^2)").number_format = "0.0000"
        # Excel ATAN2(x_num, y_num) mengambil Gx di argumen pertama dan Gy di argumen kedua
        ws_hog.cell(idx_g, 8, f"=MOD(DEGREES(ATAN2(E{idx_g},F{idx_g})),180)").number_format = "0.0000"
        ws_hog.cell(idx_g, 9, f"=MIN(7,INT(H{idx_g}/22.5))").alignment = Alignment(horizontal="center")
        ws_hog.cell(idx_g, 10, f'=IF(C{idx_g}<64,"Kiri (Depan)","Kanan (Belakang)")')
        ws_hog.cell(idx_g, 11, g["mag"]).number_format = "0.0000"
        ws_hog.cell(idx_g, 12, g["ang"]).number_format = "0.0000"
        ws_hog.cell(idx_g, 13, g["bin"]).alignment = Alignment(horizontal="center")
        for ci in range(11, 14):
            ws_hog.cell(idx_g, ci).fill = FILL_GRAY
        for ci in range(2, 14):
            ws_hog.cell(idx_g, ci).border = THIN_BORDER

    for ci, w in enumerate([4, 14, 16, 16, 16, 16, 16, 16, 18, 16, 14, 18, 14], 1):
        ws_hog.column_dimensions[get_column_letter(ci)].width = w

    # =========================================================================
    # SHEET 6: 6. Standardisasi Z-Score (201 Citra x 16 Fitur)
    # =========================================================================
    n_full = len(X16)
    n_f = len(FEATURES_16_NAMES)
    z_headers = ["filename", "class", *(f"raw_{f}" for f in FEATURES_16_NAMES), *(f"z_{f}" for f in FEATURES_16_NAMES)]
    ws_z.append(z_headers)
    _style_hdr(ws_z, 1, 1, len(z_headers), NAVY)
    first_z, last_z = 4, 4 + n_full - 1
    ws_z.cell(2, 1, "MEAN (mu)")
    ws_z.cell(2, 2, "-")
    ws_z.cell(3, 1, "STD POPULASI (sigma)")
    ws_z.cell(3, 2, "-")
    for j in range(n_f):
        rc = get_column_letter(3 + j)
        zc = get_column_letter(3 + n_f + j)
        ws_z.cell(2, 3 + j, f"=AVERAGE({rc}{first_z}:{rc}{last_z})").number_format = "0.000000"
        ws_z.cell(3, 3 + j, f"=STDEVP({rc}{first_z}:{rc}{last_z})").number_format = "0.000000"
        ws_z.cell(2, 3 + n_f + j, f"=AVERAGE({zc}{first_z}:{zc}{last_z})").number_format = "0.000000"
        ws_z.cell(3, 3 + n_f + j, f"=STDEVP({zc}{first_z}:{zc}{last_z})").number_format = "0.000000"
    for rs in (2, 3):
        for ci in range(1, len(z_headers) + 1):
            ws_z.cell(rs, ci).fill = FILL_YELLOW
            ws_z.cell(rs, ci).font = Font(bold=True)
            ws_z.cell(rs, ci).border = THIN_BORDER

    z_sample_row = first_z + sample_idx
    for idx in range(n_full):
        r = first_z + idx
        vals = [filenames[idx], labels[idx], *[float(v) for v in X16[idx]]]
        for j in range(n_f):
            rc = get_column_letter(3 + j)
            vals.append(f"=IF({rc}$3=0,0,({rc}{r}-{rc}$2)/{rc}$3)")
        ws_z.append(vals)
        is_samp = (idx == sample_idx)
        for ci in range(1, len(z_headers) + 1):
            cell = ws_z.cell(r, ci)
            if ci >= 3:
                cell.number_format = "0.000000"
            if is_samp:
                cell.fill = FILL_BLUE
                cell.font = Font(bold=True)
            elif ci >= 3 + n_f:
                cell.fill = FILL_GREEN
    ws_z.freeze_panes = "C4"
    ws_z.column_dimensions["A"].width = 34
    ws_z.column_dimensions["B"].width = 10
    for ci in range(3, len(z_headers) + 1):
        ws_z.column_dimensions[get_column_letter(ci)].width = 14

    # =========================================================================
    # SHEET 7: 7. Perhitungan SVM RBF One-vs-One (LENGKAP 3 PASANGAN + VOTING + PLATT)
    # =========================================================================
    _style_title(
        ws_svm, 1, 1, 21,
        "PERHITUNGAN MANUAL LENGKAP MULTI-CLASS SVM KERNEL RBF ONE-VS-ONE (3 KELAS: PATIN, GABUS, LELE)",
        NAVY,
    )
    _style_subtitle(
        ws_svm, 2, 1, 21,
        f"Citra Sampel Uji: '{sample_rel}' (Kelas Aktual: {sample_cls}) | Model: SVM RBF OvO (C={final_model.C}, γ={final_model.gamma}, Total SV={final_model.total_support_vectors()})",
    )

    ws_svm.cell(4, 1, "Parameter Gamma (γ)").font = Font(bold=True)
    ws_svm.cell(4, 2, float(final_model.gamma)).fill = FILL_YELLOW
    ws_svm.cell(4, 2).font = Font(bold=True)
    ws_svm.cell(4, 2).border = THIN_BORDER
    ws_svm.cell(4, 4, "Parameter C").font = Font(bold=True)
    ws_svm.cell(4, 5, float(final_model.C)).fill = FILL_YELLOW
    ws_svm.cell(4, 5).font = Font(bold=True)
    ws_svm.cell(4, 5).border = THIN_BORDER
    ws_svm.cell(4, 7, "Total Support Vectors").font = Font(bold=True)
    ws_svm.cell(4, 8, int(final_model.total_support_vectors())).fill = FILL_YELLOW
    ws_svm.cell(4, 8).font = Font(bold=True)
    ws_svm.cell(4, 8).border = THIN_BORDER

    # Bagian 1: Vektor Z-Score Sampel Uji + 3 Sampel Representatif (patin, gabus, lele)
    ws_svm.cell(6, 1, "1. Vektor 16 Fitur Terstandardisasi (Link Live dari Sheet '6. Standardisasi Z-Score (201)')")
    _style_hdr(ws_svm, 6, 1, 18, SLATE)
    ws_svm.merge_cells("A6:R6")
    ws_svm.cell(7, 1, "Sampel")
    ws_svm.cell(7, 2, "Kelas")
    for j, fn in enumerate(FEATURES_16_NAMES):
        ws_svm.cell(7, 3 + j, f"z_{fn}")
    _style_hdr(ws_svm, 7, 1, 18, NAVY)

    rep_indices = _pick_class_representatives(filenames, labels)
    # Baris 8..10 = X1 (patin), X2 (gabus), X3 (lele); X1 adalah sample_idx bila preferred='patin/Patin (1).png'
    for si, oidx in enumerate(rep_indices):
        r = 8 + si
        zr = first_z + oidx
        tag = f"X{si+1} ({filenames[oidx]})" + (" [SAMPEL UJI]" if oidx == sample_idx else "")
        ws_svm.cell(r, 1, tag).border = THIN_BORDER
        ws_svm.cell(r, 1).font = Font(bold=(oidx == sample_idx))
        ws_svm.cell(r, 2, f"='6. Standardisasi Z-Score (201)'!B{zr}").border = THIN_BORDER
        for j in range(16):
            z_col = get_column_letter(3 + n_f + j)
            c = ws_svm.cell(r, 3 + j, f"='6. Standardisasi Z-Score (201)'!{z_col}{zr}")
            c.number_format = "0.000000"
            c.fill = FILL_BLUE if oidx == sample_idx else FILL_YELLOW
            c.border = THIN_BORDER

    # Tentukan baris X_uji di Sheet 7 (jika sampel ada di rep_indices gunakan baris itu, jika tidak tambah baris 11)
    if sample_idx in rep_indices:
        x_uji_row = 8 + rep_indices.index(sample_idx)
        mat_start_row = 12
    else:
        x_uji_row = 11
        ws_svm.cell(11, 1, f"X_uji ({sample_rel}) [SAMPEL UJI]").font = Font(bold=True)
        ws_svm.cell(11, 1).border = THIN_BORDER
        ws_svm.cell(11, 2, f"='6. Standardisasi Z-Score (201)'!B{z_sample_row}").border = THIN_BORDER
        for j in range(16):
            z_col = get_column_letter(3 + n_f + j)
            c = ws_svm.cell(11, 3 + j, f"='6. Standardisasi Z-Score (201)'!{z_col}{z_sample_row}")
            c.number_format = "0.000000"
            c.fill = FILL_BLUE
            c.border = THIN_BORDER
        mat_start_row = 13

    # Matriks Jarak Euclidean Kuadrat 3x3 (Kiri) & Matriks Kernel RBF 3x3 (Kanan)
    ws_svm.cell(mat_start_row, 1, "2. Matriks Jarak Euclidean Kuadrat ||Xi - Xj||² (SUMXMY2)")
    _style_hdr(ws_svm, mat_start_row, 1, 4, SLATE)
    ws_svm.merge_cells(start_row=mat_start_row, start_column=1, end_row=mat_start_row, end_column=4)

    ws_svm.cell(mat_start_row, 6, "3. Matriks Kernel RBF: K(Xi, Xj) = EXP(-γ · ||Xi - Xj||²)")
    _style_hdr(ws_svm, mat_start_row, 6, 9, SLATE)
    ws_svm.merge_cells(start_row=mat_start_row, start_column=6, end_row=mat_start_row, end_column=9)

    m_hdr = mat_start_row + 1
    ws_svm.cell(m_hdr, 1, "Xi \\ Xj")
    ws_svm.cell(m_hdr, 6, "Xi \\ Xj")
    for j, cls in enumerate(CLASS_NAMES):
        ws_svm.cell(m_hdr, 2 + j, f"X{j+1} ({cls})")
        ws_svm.cell(m_hdr, 7 + j, f"X{j+1} ({cls})")
    _style_hdr(ws_svm, m_hdr, 1, 4, NAVY)
    _style_hdr(ws_svm, m_hdr, 6, 9, NAVY)

    for i, cls in enumerate(CLASS_NAMES):
        r = m_hdr + 1 + i
        si = 8 + i
        ws_svm.cell(r, 1, f"X{i+1} ({cls})").font = Font(bold=True)
        ws_svm.cell(r, 1).fill = FILL_BLUE
        ws_svm.cell(r, 1).border = THIN_BORDER
        ws_svm.cell(r, 6, f"X{i+1} ({cls})").font = Font(bold=True)
        ws_svm.cell(r, 6).fill = FILL_BLUE
        ws_svm.cell(r, 6).border = THIN_BORDER
        for j in range(3):
            sj = 8 + j
            cd = ws_svm.cell(r, 2 + j, f"=SUMXMY2($C${si}:$R${si},$C${sj}:$R${sj})")
            cd.number_format = "0.000000"
            cd.border = THIN_BORDER
            d_col = get_column_letter(2 + j)
            ck = ws_svm.cell(r, 7 + j, f"=EXP(-$B$4*{d_col}{r})")
            ck.number_format = "0.000000"
            ck.fill = FILL_GREEN
            ck.border = THIN_BORDER

    # Bagian 4, 5, 6: Ketiga Classifier Biner One-vs-One (KOLOM A..U = 21 KOLOM, TANPA PERGESERAN!)
    pair_order = [
        ("patin__vs__gabus", "patin", "gabus", "4"),
        ("patin__vs__lele", "patin", "lele", "5"),
        ("gabus__vs__lele", "gabus", "lele", "6"),
    ]
    pair_score_cells = {}
    pair_platt_cells = {}
    pair_winner_cells = {}
    cur_r = m_hdr + 5

    for idx_p, (pkey, cls_a, cls_b, sec_no) in enumerate(pair_order):
        clf = final_model.models_[pkey]
        sv_mat = clf.support_vectors_
        dual_c = clf.dual_coef_
        n_sv = len(dual_c)
        ref_row_f = 26 + idx_p  # Baris skor f_ab di Sheet 8

        ws_svm.cell(
            cur_r, 1,
            f"{sec_no}. Model Biner OvO: {cls_a.upper()} (+1) vs {cls_b.upper()} (-1) — {n_sv} Support Vectors (100% Rumus Live)",
        )
        _style_hdr(ws_svm, cur_r, 1, 21, SLATE)
        ws_svm.merge_cells(start_row=cur_r, start_column=1, end_row=cur_r, end_column=21)

        info_r = cur_r + 1
        hdr_r = cur_r + 2
        sv_r0 = cur_r + 3
        sv_r1 = sv_r0 + n_sv - 1

        ws_svm.cell(info_r, 1, "Bias (b)").font = Font(bold=True)
        ws_svm.cell(info_r, 2, float(clf.b_)).fill = FILL_YELLOW
        ws_svm.cell(info_r, 2).number_format = "0.000000"
        ws_svm.cell(info_r, 2).border = THIN_BORDER

        ws_svm.cell(info_r, 3, "Platt A").font = Font(bold=True)
        ws_svm.cell(info_r, 4, float(clf.platt_a_)).fill = FILL_YELLOW
        ws_svm.cell(info_r, 4).number_format = "0.000000"
        ws_svm.cell(info_r, 4).border = THIN_BORDER

        ws_svm.cell(info_r, 5, "Platt B").font = Font(bold=True)
        ws_svm.cell(info_r, 6, float(clf.platt_b_)).fill = FILL_YELLOW
        ws_svm.cell(info_r, 6).number_format = "0.000000"
        ws_svm.cell(info_r, 6).border = THIN_BORDER

        ws_svm.cell(info_r, 7, "Skor f(X_uji)").font = Font(bold=True)
        c_fx = ws_svm.cell(info_r, 8, f"=SUM(U{sv_r0}:U{sv_r1})+B{info_r}")
        c_fx.fill = FILL_GREEN
        c_fx.font = Font(bold=True)
        c_fx.number_format = "0.000000"
        c_fx.border = THIN_BORDER
        pair_score_cells[pkey] = f"H{info_r}"

        ws_svm.cell(info_r, 9, "Pemenang").font = Font(bold=True)
        c_win = ws_svm.cell(info_r, 10, f'=IF(H{info_r}>=0,"{cls_a}","{cls_b}")')
        c_win.fill = FILL_GREEN
        c_win.font = Font(bold=True)
        c_win.alignment = Alignment(horizontal="center")
        c_win.border = THIN_BORDER
        pair_winner_cells[pkey] = f"J{info_r}"

        ws_svm.cell(info_r, 11, f"Platt P({cls_a})").font = Font(bold=True)
        c_pl = ws_svm.cell(info_r, 12, f"=1/(1+EXP(MAX(-30,MIN(30,D{info_r}*H{info_r}+F{info_r}))))")
        c_pl.fill = FILL_GREEN
        c_pl.font = Font(bold=True)
        c_pl.number_format = "0.000000"
        c_pl.border = THIN_BORDER
        pair_platt_cells[pkey] = f"L{info_r}"

        ws_svm.cell(info_r, 13, "f(X) Python").font = Font(bold=True)
        c_py = ws_svm.cell(info_r, 14, f"='8. Nilai Asli CSV & Python'!D{ref_row_f}")
        c_py.number_format = "0.000000"
        c_py.fill = FILL_GRAY
        c_py.border = THIN_BORDER

        ws_svm.cell(info_r, 15, "Selisih").font = Font(bold=True)
        c_df = ws_svm.cell(info_r, 16, f"=H{info_r}-N{info_r}")
        c_df.number_format = "0.000000"
        c_df.border = THIN_BORDER

        c_st = ws_svm.cell(info_r, 17, f'=IF(ABS(P{info_r})<0.00001,"COCOK 100%","BEDA")')
        c_st.fill = FILL_GREEN
        c_st.font = Font(bold=True)
        c_st.alignment = Alignment(horizontal="center")
        c_st.border = THIN_BORDER

        sv_hdrs = [
            "SV #", "alpha_i * y_i",
            *(f"sv_z_{fn}" for fn in FEATURES_16_NAMES),
            "||SV_i - X_uji||²", "K(SV_i, X_uji)", "alpha_i*y_i*K",
        ]
        for ci, h in enumerate(sv_hdrs, 1):
            ws_svm.cell(hdr_r, ci, h)
        _style_hdr(ws_svm, hdr_r, 1, 21, NAVY, size=9)

        for i_sv in range(n_sv):
            r = sv_r0 + i_sv
            ws_svm.cell(r, 1, f"SV-{i_sv+1}").border = THIN_BORDER
            c_dc = ws_svm.cell(r, 2, float(dual_c[i_sv]))
            c_dc.number_format = "0.000000"
            c_dc.border = THIN_BORDER
            for j in range(16):
                c_sv = ws_svm.cell(r, 3 + j, float(sv_mat[i_sv, j]))
                c_sv.number_format = "0.000000"
                c_sv.border = THIN_BORDER
            # KOLOM S (19), T (20), U (21) — tepat sejajar dengan header sv_hdrs!
            c_d2 = ws_svm.cell(r, 19, f"=SUMXMY2(C{r}:R{r},$C${x_uji_row}:$R${x_uji_row})")
            c_kr = ws_svm.cell(r, 20, f"=EXP(-$B$4*S{r})")
            c_ct = ws_svm.cell(r, 21, f"=B{r}*T{r}")
            for c_obj in (c_d2, c_kr, c_ct):
                c_obj.number_format = "0.000000"
                c_obj.border = THIN_BORDER
            c_ct.fill = FILL_GREEN

        cur_r = sv_r1 + 2

    # Bagian 7: Rekap Voting One-vs-One, Margin Tie-Breaker, & Keputusan Akhir 3 Kelas
    vote_title_r = cur_r
    ws_svm.cell(vote_title_r, 1, "7. Keputusan Akhir Multi-Class SVM One-vs-One (Voting + Margin Tie-Breaker + Validasi Python)")
    _style_hdr(ws_svm, vote_title_r, 1, 8, NAVY)
    ws_svm.merge_cells(start_row=vote_title_r, start_column=1, end_row=vote_title_r, end_column=8)

    vhdr_r = vote_title_r + 1
    for ci, h in enumerate([
        "Kelas Ikan", "Suara Voting (0-2)", "Margin Tie-Breaker", "Skor Akhir OvO",
        "Prob. Wu-Lin-Weng (Py)", "Kelas Aktual", "Prediksi Akhir Excel", "Status Prediksi",
    ], 1):
        ws_svm.cell(vhdr_r, ci, h)
    _style_hdr(ws_svm, vhdr_r, 1, 8, SLATE)

    f_pg = pair_score_cells["patin__vs__gabus"]
    f_pl = pair_score_cells["patin__vs__lele"]
    f_gl = pair_score_cells["gabus__vs__lele"]

    vote_r0 = vhdr_r + 1
    vote_defs = [
        ("patin", f"=IF({f_pg}>=0,1,0)+IF({f_pl}>=0,1,0)", f"={f_pg}+{f_pl}", 32),
        ("gabus", f"=IF({f_pg}<0,1,0)+IF({f_gl}>=0,1,0)", f"=-{f_pg}+{f_gl}", 33),
        ("lele",  f"=IF({f_pl}<0,1,0)+IF({f_gl}<0,1,0)",  f"=-{f_pl}-{f_gl}", 34),
    ]
    for i_c, (cls, f_v, f_m, py_prob_r) in enumerate(vote_defs):
        r = vote_r0 + i_c
        ws_svm.cell(r, 1, cls).font = Font(bold=True)
        ws_svm.cell(r, 1).fill = FILL_BLUE
        ws_svm.cell(r, 2, f_v).alignment = Alignment(horizontal="center")
        ws_svm.cell(r, 3, f_m).number_format = "0.000000"
        ws_svm.cell(r, 4, f"=B{r}+0.0001*TANH(C{r})").number_format = "0.000000"
        ws_svm.cell(r, 5, f"='8. Nilai Asli CSV & Python'!D{py_prob_r}").number_format = "0.00%"
        for ci in range(1, 6):
            ws_svm.cell(r, ci).border = THIN_BORDER

    pred_final_cell = f"G{vote_r0}"
    ws_svm.cell(vote_r0, 6, sample_cls).alignment = Alignment(horizontal="center")
    ws_svm.cell(vote_r0, 6).font = Font(bold=True)
    ws_svm.cell(vote_r0, 6).fill = FILL_YELLOW
    ws_svm.cell(vote_r0, 7, f"=INDEX(A{vote_r0}:A{vote_r0+2},MATCH(MAX(D{vote_r0}:D{vote_r0+2}),D{vote_r0}:D{vote_r0+2},0))")
    ws_svm.cell(vote_r0, 7).alignment = Alignment(horizontal="center")
    ws_svm.cell(vote_r0, 7).font = Font(bold=True)
    ws_svm.cell(vote_r0, 7).fill = FILL_GREEN
    ws_svm.cell(vote_r0, 8, f'=IF(G{vote_r0}=F{vote_r0},"BENAR (COCOK 100%)","SALAH")')
    ws_svm.cell(vote_r0, 8).alignment = Alignment(horizontal="center")
    ws_svm.cell(vote_r0, 8).font = Font(bold=True)
    ws_svm.cell(vote_r0, 8).fill = FILL_GREEN
    for col_m in (6, 7, 8):
        ws_svm.merge_cells(start_row=vote_r0, start_column=col_m, end_row=vote_r0 + 2, end_column=col_m)
        for rr in range(vote_r0, vote_r0 + 3):
            ws_svm.cell(rr, col_m).border = THIN_BORDER

    ws_svm.column_dimensions["A"].width = 30
    ws_svm.column_dimensions["B"].width = 16
    for ci in range(3, 22):
        ws_svm.column_dimensions[get_column_letter(ci)].width = 14

    # =========================================================================
    # SHEET 8: 8. Nilai Asli CSV & Python (Pembanding Validasi)
    # =========================================================================
    _style_title(
        ws_ref, 2, 2, 6,
        f"DATA TARGET ASLI DARI CSV & PYTHON — '{sample_rel}' (KELAS: {sample_cls.upper()})",
        NAVY,
    )
    _style_subtitle(
        ws_ref, 3, 2, 6,
        "Nilai acuan tanpa formula dari fitur_16_hsv_glcm_hog.csv dan svm_core.py untuk membuktikan selisih = 0",
    )
    for ci, h in enumerate(["No", "Nama Variabel / Fitur", "Nilai Asli CSV / Python", "Kelompok", "Keterangan Asal Codingan Python"], 2):
        ws_ref.cell(5, ci, h)
    _style_hdr(ws_ref, 5, 2, 6, SLATE)

    # Baca nilai langsung dari CSV jika tersedia agar benar-benar cocok dengan file CSV
    csv_feat_vals = {fn: float(feats[fn]) for fn in FEATURES_16_NAMES}
    if FEAT16_CSV_PATH.exists():
        with open(FEAT16_CSV_PATH, "r", encoding="utf-8") as f_csv:
            for row in csv.DictReader(f_csv):
                if row["filename"] == sample_rel:
                    for fn in FEATURES_16_NAMES:
                        csv_feat_vals[fn] = float(row[fn])
                    break

    feat_meta = [
        ("mean_h", "HSV (Warna)", "np.mean(hsv_px[:, 0]) pada canvas_mask 256x128"),
        ("mean_s", "HSV (Warna)", "np.mean(hsv_px[:, 1]) pada canvas_mask 256x128"),
        ("mean_v", "HSV (Warna)", "np.mean(hsv_px[:, 2]) pada canvas_mask 256x128"),
        ("std_v", "HSV (Warna)", "np.std(hsv_px[:, 2], ddof=0) pada canvas_mask 256x128"),
        ("glcm_contrast", "GLCM 4-Arah", "_calculate_multidir_glcm() 8-level 6-offset"),
        ("glcm_dissimilarity", "GLCM 4-Arah", "_calculate_multidir_glcm() 8-level 6-offset"),
        ("glcm_homogeneity", "GLCM 4-Arah", "_calculate_multidir_glcm() 8-level 6-offset"),
        ("glcm_correlation", "GLCM 4-Arah", "_calculate_multidir_glcm() 8-level 6-offset"),
        *[(f"hog_{i}", "HOG 8-Bin", f"_calculate_hog_8bins() bin {i} ({i*22.5:.1f}°-{(i+1)*22.5:.1f}°)") for i in range(8)],
    ]
    for idx_f, (fn, grp, desc) in enumerate(feat_meta, start=1):
        r = 6 + idx_f  # Baris 7..22
        ws_ref.cell(r, 2, idx_f).alignment = Alignment(horizontal="center")
        ws_ref.cell(r, 3, fn).font = Font(bold=True)
        ws_ref.cell(r, 4, csv_feat_vals[fn]).number_format = "0.000000"
        ws_ref.cell(r, 5, grp)
        ws_ref.cell(r, 6, desc)
        for ci in range(2, 7):
            ws_ref.cell(r, ci).border = THIN_BORDER

    # Baris 24..35: Nilai Asli Output Python svm_core.py (decision_details)
    ws_ref.cell(24, 2, "B. Output Asli Klasifikasi SVM RBF One-vs-One dari svm_core.py:").font = Font(bold=True, size=10, color=NAVY)
    for ci, h in enumerate(["No", "Variabel SVM Python", "Nilai Asli Python", "Tahap SVM", "Keterangan"], 2):
        ws_ref.cell(25, ci, h)
    _style_hdr(ws_ref, 25, 2, 6, SLATE)

    svm_ref_rows = [
        (1, "f(patin vs gabus)", svm_det["pairs"]["patin__vs__gabus"]["decision_score"], "Fungsi Keputusan OvO", "K @ dual_coef + b (16 SV)"),
        (2, "f(patin vs lele)",  svm_det["pairs"]["patin__vs__lele"]["decision_score"],  "Fungsi Keputusan OvO", "K @ dual_coef + b (12 SV)"),
        (3, "f(gabus vs lele)",  svm_det["pairs"]["gabus__vs__lele"]["decision_score"],  "Fungsi Keputusan OvO", "K @ dual_coef + b (22 SV)"),
        (4, "Platt P(patin | P vs G)", svm_det["pairs"]["patin__vs__gabus"]["platt_prob_a"], "Platt Scaling", "1 / (1 + exp(A*f + B))"),
        (5, "Platt P(patin | P vs L)", svm_det["pairs"]["patin__vs__lele"]["platt_prob_a"],  "Platt Scaling", "1 / (1 + exp(A*f + B))"),
        (6, "Platt P(gabus | G vs L)", svm_det["pairs"]["gabus__vs__lele"]["platt_prob_a"],  "Platt Scaling", "1 / (1 + exp(A*f + B))"),
        (7, "Prob. Akhir Patin", svm_det["probabilities"]["patin"], "Wu-Lin-Weng Coupling", "Probabilitas multi-kelas final"),
        (8, "Prob. Akhir Gabus", svm_det["probabilities"]["gabus"], "Wu-Lin-Weng Coupling", "Probabilitas multi-kelas final"),
        (9, "Prob. Akhir Lele",  svm_det["probabilities"]["lele"],  "Wu-Lin-Weng Coupling", "Probabilitas multi-kelas final"),
        (10, "Prediksi Kelas Akhir", svm_det["label"], "Keputusan OvO", "Hasil akhir final_model.predict()"),
    ]
    for no, var, val, stg, desc in svm_ref_rows:
        r = 25 + no  # Baris 26..35
        ws_ref.cell(r, 2, no).alignment = Alignment(horizontal="center")
        ws_ref.cell(r, 3, var).font = Font(bold=True)
        c_v = ws_ref.cell(r, 4, val)
        if isinstance(val, float):
            c_v.number_format = "0.000000"
        else:
            c_v.alignment = Alignment(horizontal="center")
            c_v.font = Font(bold=True)
            c_v.fill = FILL_GREEN
        ws_ref.cell(r, 5, stg)
        ws_ref.cell(r, 6, desc)
        for ci in range(2, 7):
            ws_ref.cell(r, ci).border = THIN_BORDER

    for ci, w in enumerate([4, 8, 26, 22, 22, 46], 1):
        ws_ref.column_dimensions[get_column_letter(ci)].width = w

    # =========================================================================
    # SHEET 1: 1. Rekap 16 Fitur & Bukti CSV (+ Rekap SVM OvO)
    # =========================================================================
    _style_title(
        ws_recap, 2, 2, 11,
        "REKAPITULASI PERHITUNGAN MANUAL 16 FITUR & KLASIFIKASI SVM RBF ONE-VS-ONE — KLASIFIKASI CITRA IKAN",
        NAVY,
    )
    _style_subtitle(
        ws_recap, 3, 2, 11,
        f"Citra Sampel: '{sample_rel}' (Kelas: {sample_cls.upper()}) | Kanvas Align: 256x128 ({det['canvas_foreground_pixels']:,} piksel foreground) | 3 Kelas: Patin, Gabus, Lele",
    )

    meta_rows = [
        ("Nama File Citra Contoh", sample_rel, "Sampel primer dataset tersegmentasi (dataset_sam_compressed/)"),
        ("Kategori / Kelas Asli", sample_cls, "Ground truth 3 kelas ikan air tawar (patin, gabus, lele)"),
        ("Preprocessing Citra", "SAM 2.1 + Alignment Sumbu Utama + Kanvas 256x128", f"Piksel foreground aktif: {det['canvas_foreground_pixels']:,} piksel (background diabaikan)"),
        ("Fitur Warna (HSV)", "4 Fitur", "mean_h, mean_s, mean_v, std_v (populasi ddof=0 pada mask foreground)"),
        ("Fitur Tekstur (GLCM)", "4 Fitur", "glcm_contrast, glcm_dissimilarity, glcm_homogeneity, glcm_correlation (8-level, 6 offset 4-arah)"),
        ("Fitur Bentuk (HOG)", "8 Fitur", "hog_0 s.d. hog_7 (CLAHE + Sobel 3x3 + 8 bin 0°-180° zona kiri/kanan + L2-norm)"),
        ("Algoritma Klasifikasi", f"SVM RBF One-vs-One (C={final_model.C}, γ={final_model.gamma})", f"3 model biner ({final_model.total_support_vectors()} Support Vectors) + StandardScaler Z-Score + Platt Scaling"),
        ("Status Validasi 16 Fitur", '=IF(COUNTIF(J16:J31,"COCOK 100% PERSIS")=16,"16/16 COCOK 100% PERSIS","CEK ULANG")', "Verifikasi otomatis rumus manual Excel vs fitur_16_hsv_glcm_hog.csv"),
    ]
    for idx_m, (k, v, d) in enumerate(meta_rows, start=5):
        ws_recap.cell(idx_m, 2, k).font = Font(bold=True)
        ws_recap.cell(idx_m, 2).fill = FILL_BLUE
        ws_recap.merge_cells(start_row=idx_m, start_column=2, end_row=idx_m, end_column=3)
        cv = ws_recap.cell(idx_m, 4, v)
        cv.font = Font(bold=True)
        if idx_m == 12:
            cv.fill = FILL_GREEN
        ws_recap.merge_cells(start_row=idx_m, start_column=4, end_row=idx_m, end_column=6)
        ws_recap.cell(idx_m, 7, d)
        ws_recap.merge_cells(start_row=idx_m, start_column=7, end_row=idx_m, end_column=11)
        for ci in range(2, 12):
            ws_recap.cell(idx_m, ci).border = THIN_BORDER

    ws_recap.cell(14, 2, "A. Tabel Vektor 16 Fitur Asli Project (100% Rumus Live Excel vs Nilai Target CSV Python):").font = Font(bold=True, size=10, color=NAVY)
    recap_hdrs = [
        "No", "Nama Fitur Python", "Sintaks Codingan Python", "Rumus Matematis",
        "Rujukan Sheet (Teks)", "Hasil Perhitungan Excel", "Nilai Target di CSV",
        "Selisih (Excel - CSV)", "Status Validasi", "Keterangan Fitur",
    ]
    for ci, h in enumerate(recap_hdrs, 2):
        ws_recap.cell(15, ci, h)
    _style_hdr(ws_recap, 15, 2, 11, SLATE)

    recap_defs = [
        (1, "mean_h", "np.mean(hsv_px[:, 0])", "μH = (1/N)∑H", "Sheet 2!G7", "='2. Perhitungan Fitur HSV'!G7", 7, "Rata-rata Hue piksel ikan"),
        (2, "mean_s", "np.mean(hsv_px[:, 1])", "μS = (1/N)∑S", "Sheet 2!G8", "='2. Perhitungan Fitur HSV'!G8", 8, "Rata-rata Saturation piksel ikan"),
        (3, "mean_v", "np.mean(hsv_px[:, 2])", "μV = (1/N)∑V", "Sheet 2!G9", "='2. Perhitungan Fitur HSV'!G9", 9, "Rata-rata kecerahan Value piksel ikan"),
        (4, "std_v", "np.std(hsv_px[:, 2], ddof=0)", "σV = √((1/N)∑(V-μV)²)", "Sheet 2!G10", "='2. Perhitungan Fitur HSV'!G10", 10, "Standar deviasi populasi Value"),
        (5, "glcm_contrast", "_calculate_multidir_glcm()['contrast']", "∑ p(i,j)(i-j)²", "Sheet 3!G7", "='3. Perhitungan Fitur GLCM'!G7", 11, "Kontras tekstur GLCM 8-level 4-arah"),
        (6, "glcm_dissimilarity", "_calculate_multidir_glcm()['dissimilarity']", "∑ p(i,j)|i-j|", "Sheet 3!G8", "='3. Perhitungan Fitur GLCM'!G8", 12, "Dissimilarity tekstur GLCM 4-arah"),
        (7, "glcm_homogeneity", "_calculate_multidir_glcm()['homogeneity']", "∑ p(i,j)/(1+(i-j)²)", "Sheet 3!G9", "='3. Perhitungan Fitur GLCM'!G9", 13, "Homogenitas tekstur GLCM 4-arah"),
        (8, "glcm_correlation", "_calculate_multidir_glcm()['correlation']", "Cov / (σi·σj)", "Sheet 3!G10", "='3. Perhitungan Fitur GLCM'!G10", 14, "Korelasi linier pasangan keabuan"),
        *[(9 + i, f"hog_{i}", f"_calculate_hog_8bins()[{i}]", "h_sum[i] / (||h_sum||₂+ε)", f"Sheet 4!I{7+i}", f"='4. Perhitungan Fitur HOG'!I{7+i}", 15 + i, f"Orientasi gradien HOG bin {i} ({i*22.5:.1f}°-{(i+1)*22.5:.1f}°)") for i in range(8)],
    ]
    for no, fn, syn, m_s, r_txt, r_live, csv_r, desc in recap_defs:
        r = 15 + no  # Baris 16..31
        ws_recap.cell(r, 2, no).alignment = Alignment(horizontal="center")
        ws_recap.cell(r, 3, fn).font = Font(bold=True)
        ws_recap.cell(r, 4, syn)
        ws_recap.cell(r, 5, m_s)
        ws_recap.cell(r, 6, r_txt).alignment = Alignment(horizontal="center")
        c_ex = ws_recap.cell(r, 7, r_live)
        c_ex.fill = FILL_GREEN
        c_ex.font = Font(bold=True)
        c_ex.number_format = "0.000000"
        c_cs = ws_recap.cell(r, 8, f"='8. Nilai Asli CSV & Python'!D{csv_r}")
        c_cs.number_format = "0.000000"
        c_df = ws_recap.cell(r, 9, f"=G{r}-H{r}")
        c_df.number_format = "0.000000"
        c_st = ws_recap.cell(r, 10, f'=IF(ABS(I{r})<0.00001,"COCOK 100% PERSIS","BEDA")')
        c_st.fill = FILL_GREEN
        c_st.font = Font(bold=True)
        c_st.alignment = Alignment(horizontal="center")
        ws_recap.cell(r, 11, desc)
        for ci in range(2, 12):
            ws_recap.cell(r, ci).border = THIN_BORDER

    # Tabel B di Sheet 1: Ringkasan Validasi Klasifikasi SVM RBF One-vs-One
    ws_recap.cell(33, 2, "B. Ringkasan Validasi Klasifikasi Multi-Class SVM RBF One-vs-One (Sheet 7 vs Python svm_core.py):").font = Font(bold=True, size=10, color=NAVY)
    for ci, h in enumerate(["No", "Tahap / Pasangan SVM OvO", "Rumus Matematis", "Rujukan Sheet", "Hasil Perhitungan Excel", "Nilai Asli Python", "Selisih", "Status Validasi", "Keterangan"], 2):
        ws_recap.cell(34, ci, h)
    _style_hdr(ws_recap, 34, 2, 10, SLATE)

    svm_recap_defs = [
        (1, "Skor f(patin vs gabus)", "∑ α_s y_s K(SV_s, z) + b", f"Sheet 7!{f_pg}", f"='7. Perhitungan SVM RBF OvO'!{f_pg}", 26, "Model biner 1 (16 SV); f>=0 -> patin"),
        (2, "Skor f(patin vs lele)",  "∑ α_s y_s K(SV_s, z) + b", f"Sheet 7!{f_pl}", f"='7. Perhitungan SVM RBF OvO'!{f_pl}", 27, "Model biner 2 (12 SV); f>=0 -> patin"),
        (3, "Skor f(gabus vs lele)",  "∑ α_s y_s K(SV_s, z) + b", f"Sheet 7!{f_gl}", f"='7. Perhitungan SVM RBF OvO'!{f_gl}", 28, "Model biner 3 (22 SV); f>=0 -> gabus"),
        (4, "Platt P(patin | P vs G)", "1 / (1 + exp(A·f + B))", f"Sheet 7!{pair_platt_cells['patin__vs__gabus']}", f"='7. Perhitungan SVM RBF OvO'!{pair_platt_cells['patin__vs__gabus']}", 29, "Probabilitas biner terkalibrasi Platt"),
        (5, "Platt P(patin | P vs L)", "1 / (1 + exp(A·f + B))", f"Sheet 7!{pair_platt_cells['patin__vs__lele']}",  f"='7. Perhitungan SVM RBF OvO'!{pair_platt_cells['patin__vs__lele']}",  30, "Probabilitas biner terkalibrasi Platt"),
        (6, "Platt P(gabus | G vs L)", "1 / (1 + exp(A·f + B))", f"Sheet 7!{pair_platt_cells['gabus__vs__lele']}",  f"='7. Perhitungan SVM RBF OvO'!{pair_platt_cells['gabus__vs__lele']}",  31, "Probabilitas biner terkalibrasi Platt"),
        (7, "Prediksi Kelas Akhir OvO", "argmax(vote + 10⁻⁴·tanh(margin))", f"Sheet 7!{pred_final_cell}", f"='7. Perhitungan SVM RBF OvO'!{pred_final_cell}", 35, "Keputusan multi-kelas final (3 kelas)"),
    ]
    for no, lbl, m_s, r_txt, r_live, ref_r, desc in svm_recap_defs:
        r = 34 + no
        ws_recap.cell(r, 2, no).alignment = Alignment(horizontal="center")
        ws_recap.cell(r, 3, lbl).font = Font(bold=True)
        ws_recap.cell(r, 4, m_s)
        ws_recap.cell(r, 5, r_txt).alignment = Alignment(horizontal="center")
        c_ex = ws_recap.cell(r, 6, r_live)
        c_ex.fill = FILL_GREEN
        c_ex.font = Font(bold=True)
        c_py = ws_recap.cell(r, 7, f"='8. Nilai Asli CSV & Python'!D{ref_r}")
        if no <= 6:
            c_ex.number_format = "0.000000"
            c_py.number_format = "0.000000"
            ws_recap.cell(r, 8, f"=F{r}-G{r}").number_format = "0.000000"
            c_st = ws_recap.cell(r, 9, f'=IF(ABS(H{r})<0.00001,"COCOK 100% PERSIS","BEDA")')
        else:
            c_ex.alignment = Alignment(horizontal="center")
            c_py.alignment = Alignment(horizontal="center")
            ws_recap.cell(r, 8, "-").alignment = Alignment(horizontal="center")
            c_st = ws_recap.cell(r, 9, f'=IF(F{r}=G{r},"COCOK 100% PERSIS","BEDA")')
        c_st.fill = FILL_GREEN
        c_st.font = Font(bold=True)
        c_st.alignment = Alignment(horizontal="center")
        ws_recap.cell(r, 10, desc)
        for ci in range(2, 11):
            ws_recap.cell(r, ci).border = THIN_BORDER

    for ci, w in enumerate([4, 6, 22, 30, 24, 16, 18, 18, 16, 20, 38], 1):
        ws_recap.column_dimensions[get_column_letter(ci)].width = w

    try:
        wb.calculation.fullCalcOnLoad = True
        wb.calculation.forceFullCalc = True
        wb.calculation.calcMode = "auto"
    except Exception:
        pass

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    return {
        "path": str(out_path),
        "sample_filename": sample_rel,
        "sample_class": sample_cls,
        "features": feats,
        "svm_details": svm_det,
        "canvas_fg_pixels": det["canvas_foreground_pixels"],
    }


def main():
    if not FEAT16_CSV_PATH.exists():
        raise FileNotFoundError(f"CSV 16 fitur tidak ditemukan: {FEAT16_CSV_PATH}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model SVM JSON tidak ditemukan: {MODEL_PATH}")

    filenames, labels, rows_x = [], [], []
    with open(FEAT16_CSV_PATH, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            filenames.append(row["filename"])
            labels.append(row["class"])
            rows_x.append([float(row[k]) for k in FEATURES_16_NAMES])

    model = MultiClassSVM.load_json(MODEL_PATH)
    res = build_manual_calculation_excel(filenames, labels, np.array(rows_x, dtype=np.float64), model)
    print(f"[OK] Workbook perhitungan manual tersimpan: {res['path']}")
    print(f"     Sampel uji : {res['sample_filename']} (kelas={res['sample_class']}, prediksi={res['svm_details']['label']})")
    print(f"     Piksel FG  : {res['canvas_fg_pixels']:,} (kanvas align 256x128)")


if __name__ == "__main__":
    main()
