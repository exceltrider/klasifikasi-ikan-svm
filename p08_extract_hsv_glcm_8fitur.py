# Ekstraksi 8 fitur HSV + GLCM ke CSV dan Excel (1 foto = 1 baris + rumus Excel live)

import csv
from pathlib import Path
import numpy as np
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from p07_fish_features import (
    CLASS_NAMES,
    FEATURE_NAMES,
    GLCM_LEVELS,
    SUPPORTED_EXTENSIONS,
    extract_features_from_bgr_mask,
    load_image_and_mask,
)

# -------------------- SETTINGS --------------------
PROJECT_DIR = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_DIR / "dataset_sam_compressed"
OUTPUT_DIR = PROJECT_DIR / "hasil"

EXCEL_PATH = OUTPUT_DIR / "baseline_hsv_glcm_8fitur.xlsx"
EXCEL_FALLBACK_PATH = OUTPUT_DIR / "baseline_hsv_glcm_8fitur_manual_compact.xlsx"
CSV_PATH = OUTPUT_DIR / "baseline_hsv_glcm_8fitur.csv"

# Excel styling palette (matches presentation theme)
NAVY = "0B1628"
SLATE = "1E3A5F"
SUBHEADER_BLUE = "D9E1F2"
PALE_YELLOW = "FFF2CC"
LIGHT_GREEN = "E2F0D9"
SOFT_GRAY = "F2F4F8"
WHITE = "FFFFFF"
THIN_BORDER_SIDE = Side(style="thin", color="B8C2CC")
THIN_BORDER = Border(
    left=THIN_BORDER_SIDE,
    right=THIN_BORDER_SIDE,
    top=THIN_BORDER_SIDE,
    bottom=THIN_BORDER_SIDE,
)
# --------------------------------------------------


def style_header(ws, row, first_col, last_col, fill_color=NAVY):
    fill = PatternFill("solid", fgColor=fill_color)
    font = Font(bold=True, color=WHITE, size=10)
    align = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for col in range(first_col, last_col + 1):
        cell = ws.cell(row, col)
        cell.font = font
        cell.fill = fill
        cell.alignment = align
        cell.border = THIN_BORDER


def style_subheader(ws, row, first_col, last_col, fill_color=SUBHEADER_BLUE):
    fill = PatternFill("solid", fgColor=fill_color)
    font = Font(bold=True, color="0B1628", size=9)
    align = Alignment(horizontal="center", vertical="center")
    for col in range(first_col, last_col + 1):
        cell = ws.cell(row, col)
        cell.font = font
        cell.fill = fill
        cell.alignment = align
        cell.border = THIN_BORDER


def build_hsv_sheet(wb, records):
    """Sheet: Data Pixel HSV (1 foto = 1 baris, tanpa repetisi vertikal).

    Layout:
      Row 1: Headers
        A: image_key | B: filename | C: class | D: total_pixel
        E: mean_h | F: mean_s | G: mean_v | H: std_v
        I..GF (180 cols): H_0 .. H_179
        GG..QB (256 cols): S_0 .. S_255
        QC..ZY (256 cols): V_0 .. V_255
      Row 2: Numeric bin values (0..179, 0..255, 0..255) for SUMPRODUCT
      Row 3..N+2: 1 row per image with live formulas in D..H
    """
    ws = wb.create_sheet("Data Pixel HSV")

    h_start = 9
    h_end = h_start + 180 - 1  # 188
    s_start = h_end + 1  # 189
    s_end = s_start + 256 - 1  # 444
    v_start = s_end + 1  # 445
    v_end = v_start + 256 - 1  # 700

    h_s, h_e = get_column_letter(h_start), get_column_letter(h_end)
    s_s, s_e = get_column_letter(s_start), get_column_letter(s_end)
    v_s, v_e = get_column_letter(v_start), get_column_letter(v_end)

    headers = [
        "image_key",
        "filename",
        "class",
        "total_pixel",
        "mean_h",
        "mean_s",
        "mean_v",
        "std_v",
    ]
    headers.extend(f"H_{i}" for i in range(180))
    headers.extend(f"S_{i}" for i in range(256))
    headers.extend(f"V_{i}" for i in range(256))
    ws.append(headers)
    style_header(ws, 1, 1, len(headers))
    ws.row_dimensions[1].height = 24

    # Row 2: Bin intensity reference values used directly in SUMPRODUCT formulas
    bin_row = [
        "NILAI_BIN",
        "Nilai intensitas bin (dipakai rumus SUMPRODUCT)",
        "-",
        "Rumus ->",
        "Mean H",
        "Mean S",
        "Mean V",
        "Std V",
    ]
    bin_row.extend(range(180))
    bin_row.extend(range(256))
    bin_row.extend(range(256))
    ws.append(bin_row)
    style_subheader(ws, 2, 1, len(headers))

    green_fill = PatternFill("solid", fgColor=LIGHT_GREEN)

    for idx, rec in enumerate(records):
        row_num = idx + 3
        px = rec["hsv_pixels"]
        hist_h = np.bincount(px[:, 0].astype(np.uint8), minlength=180)[:180].tolist()
        hist_s = np.bincount(px[:, 1].astype(np.uint8), minlength=256)[:256].tolist()
        hist_v = np.bincount(px[:, 2].astype(np.uint8), minlength=256)[:256].tolist()

        row_values = [
            rec["image_key"],
            rec["filename"],
            rec["class"],
            f"=SUM({h_s}{row_num}:{h_e}{row_num})",
            f"=SUMPRODUCT(${h_s}$2:${h_e}$2,{h_s}{row_num}:{h_e}{row_num})/$D{row_num}",
            f"=SUMPRODUCT(${s_s}$2:${s_e}$2,{s_s}{row_num}:{s_e}{row_num})/$D{row_num}",
            f"=SUMPRODUCT(${v_s}$2:${v_e}$2,{v_s}{row_num}:{v_e}{row_num})/$D{row_num}",
            (
                f"=SQRT(MAX(0,SUMPRODUCT(${v_s}$2:${v_e}$2,${v_s}$2:${v_e}$2,"
                f"{v_s}{row_num}:{v_e}{row_num})/$D{row_num}-G{row_num}^2))"
            ),
        ]
        row_values.extend(hist_h)
        row_values.extend(hist_s)
        row_values.extend(hist_v)
        ws.append(row_values)

        ws.cell(row_num, 4).number_format = "#,##0"
        for col_i in range(5, 9):
            c = ws.cell(row_num, col_i)
            c.number_format = "0.000000"
            c.fill = green_fill

    ws.freeze_panes = "I3"
    ws.auto_filter.ref = f"A1:H{len(records) + 2}"
    for col_letter, width in {
        "A": 15,
        "B": 28,
        "C": 10,
        "D": 13,
        "E": 13,
        "F": 13,
        "G": 13,
        "H": 13,
    }.items():
        ws.column_dimensions[col_letter].width = width

    return {
        "h_range": (h_s, h_e),
        "s_range": (s_s, s_e),
        "v_range": (v_s, v_e),
        "first_data_row": 3,
    }


def build_glcm_sheet(wb, records):
    """Sheet: Matriks GLCM (1 foto = 1 baris, 100% rumus manual Excel).

    Layout:
      Row 1: Headers
        A: image_key | B: filename | C: class
        D: Sum_P | E: mu_x | F: sigma_x
        G: Contrast | H: Dissimilarity | I: Homogeneity | J: Correlation
        K..R (8 cols): px_0 .. px_7 (marginal probabilities via SUM)
        S..CD (64 cols): P(0,0) .. P(7,7) (normalized symmetric horizontal GLCM)
      Row 2: Indeks i (0..7 for px_0..px_7, and i for each of 64 GLCM pairs)
      Row 3: Indeks j (j for each of 64 GLCM pairs)
      Row 4: Bobot Contrast = (i-j)^2        (live Excel formula)
      Row 5: Bobot Dissimilarity = |i-j|     (live Excel formula)
      Row 6: Bobot Homogeneity = 1/(1+(i-j)^2) (live Excel formula)
      Row 7: Bobot Correlation = i*j         (live Excel formula)
      Row 8..N+7: 1 row per image with ALL metrics computed via live Excel formulas
    """
    ws = wb.create_sheet("Matriks GLCM")

    px_start = 11  # K
    px_end = px_start + GLCM_LEVELS - 1  # R (18)
    p_start = px_end + 1  # S (19)
    p_end = p_start + (GLCM_LEVELS * GLCM_LEVELS) - 1  # CD (82)

    px_s, px_e = get_column_letter(px_start), get_column_letter(px_end)
    p_s, p_e = get_column_letter(p_start), get_column_letter(p_end)

    headers = [
        "image_key",
        "filename",
        "class",
        "Sum_P",
        "mu_x",
        "sigma_x",
        "Contrast",
        "Dissimilarity",
        "Homogeneity",
        "Correlation",
    ]
    headers.extend(f"px_{i}" for i in range(GLCM_LEVELS))
    for i in range(GLCM_LEVELS):
        for j in range(GLCM_LEVELS):
            headers.append(f"P({i},{j})")

    ws.append(headers)
    style_header(ws, 1, 1, len(headers))
    ws.row_dimensions[1].height = 24

    # Reference rows 2..7
    ref_labels = [
        (2, "REF_i", "Indeks baris i (0..7)", "-"),
        (3, "REF_j", "Indeks kolom j (0..7)", "-"),
        (4, "BOBOT_CON", "Bobot Contrast = (i - j)^2", "Rumus"),
        (5, "BOBOT_DIS", "Bobot Dissimilarity = |i - j|", "Rumus"),
        (6, "BOBOT_HOM", "Bobot Homogeneity = 1 / (1 + (i - j)^2)", "Rumus"),
        (7, "BOBOT_COR", "Bobot Correlation = i * j", "Rumus"),
    ]
    for row_idx, key, desc, tag in ref_labels:
        ws.cell(row_idx, 1, key)
        ws.cell(row_idx, 2, desc)
        ws.cell(row_idx, 3, tag)

    # Marginal level indices 0..7 in row 2 above px_0..px_7
    for i in range(GLCM_LEVELS):
        ws.cell(2, px_start + i, i)

    # Indices & live formula weights across the 64 GLCM columns
    pair_idx = 0
    for i in range(GLCM_LEVELS):
        for j in range(GLCM_LEVELS):
            col = p_start + pair_idx
            col_l = get_column_letter(col)
            ws.cell(2, col, i)
            ws.cell(3, col, j)
            ws.cell(4, col, f"=({col_l}2-{col_l}3)^2")
            ws.cell(5, col, f"=ABS({col_l}2-{col_l}3)")
            ws.cell(6, col, f"=1/(1+({col_l}2-{col_l}3)^2)")
            ws.cell(7, col, f"={col_l}2*{col_l}3")
            ws.cell(6, col).number_format = "0.0000"
            pair_idx += 1

    for row_idx in range(2, 8):
        style_subheader(ws, row_idx, 1, len(headers))

    green_fill = PatternFill("solid", fgColor=LIGHT_GREEN)
    yellow_fill = PatternFill("solid", fgColor=PALE_YELLOW)

    first_data_row = 8
    for idx, rec in enumerate(records):
        r = first_data_row + idx
        matrix = rec["glcm_norm"]

        row_values = [
            rec["image_key"],
            rec["filename"],
            rec["class"],
            f"=SUM({p_s}{r}:{p_e}{r})",
            f"=SUMPRODUCT(${px_s}$2:${px_e}$2,{px_s}{r}:{px_e}{r})",
            (
                f"=SQRT(MAX(0,SUMPRODUCT(${px_s}$2:${px_e}$2,${px_s}$2:${px_e}$2,"
                f"{px_s}{r}:{px_e}{r})-E{r}^2))"
            ),
            f"=SUMPRODUCT({p_s}{r}:{p_e}{r},${p_s}$4:${p_e}$4)",
            f"=SUMPRODUCT({p_s}{r}:{p_e}{r},${p_s}$5:${p_e}$5)",
            f"=SUMPRODUCT({p_s}{r}:{p_e}{r},${p_s}$6:${p_e}$6)",
            f"=IF(F{r}=0,0,(SUMPRODUCT({p_s}{r}:{p_e}{r},${p_s}$7:${p_e}$7)-E{r}^2)/(F{r}^2))",
        ]

        # px_0..px_7: each sums its 8 columns P(i, 0..7)
        for i in range(GLCM_LEVELS):
            seg_start = get_column_letter(p_start + i * GLCM_LEVELS)
            seg_end = get_column_letter(p_start + (i + 1) * GLCM_LEVELS - 1)
            row_values.append(f"=SUM({seg_start}{r}:{seg_end}{r})")

        # 64 normalized probabilities P(0,0)..P(7,7)
        for i in range(GLCM_LEVELS):
            for j in range(GLCM_LEVELS):
                row_values.append(float(matrix[i, j]))

        ws.append(row_values)

        for col_i in range(4, 11):
            c = ws.cell(r, col_i)
            c.number_format = "0.000000"
            if col_i >= 7:
                c.fill = green_fill
        for col_i in range(px_start, px_end + 1):
            ws.cell(r, col_i).number_format = "0.000000"
        for col_i in range(p_start, p_end + 1):
            c = ws.cell(r, col_i)
            c.number_format = "0.000000"
            c.fill = yellow_fill

    ws.freeze_panes = "K8"
    ws.auto_filter.ref = f"A1:J{first_data_row + len(records) - 1}"
    for col_letter, width in {
        "A": 15,
        "B": 28,
        "C": 10,
        "D": 11,
        "E": 11,
        "F": 11,
        "G": 13,
        "H": 14,
        "I": 14,
        "J": 13,
    }.items():
        ws.column_dimensions[col_letter].width = width

    return {
        "p_range": (p_s, p_e),
        "first_data_row": first_data_row,
    }


def build_manual_simulation_sheet(wb, sample_rec, sample_feature_row):
    """Sheet: Simulasi Manual 1 Foto (visual 8x8 GLCM step-by-step live formulas).

    Makes it effortless during presentation to demonstrate the exact manual
    8x8 GLCM calculation from raw integer counts C(i,j) -> normalized P(i,j)
    -> marginal px/py -> mu, sigma -> Contrast, Dissimilarity, Homogeneity, Correlation.
    """
    ws = wb.create_sheet("Simulasi Manual 1 Foto")
    ws.sheet_view.showGridLines = True

    ws.cell(1, 1, f"SIMULASI PERHITUNGAN MANUAL 8x8 GLCM & HSV — {sample_rec['filename']}")
    ws.cell(1, 1).font = Font(bold=True, size=12, color=WHITE)
    ws.cell(1, 1).fill = PatternFill("solid", fgColor=NAVY)
    ws.merge_cells("A1:K1")
    ws.row_dimensions[1].height = 26

    ws.cell(
        2,
        1,
        "Semua sel hijau & kuning dihitung otomatis oleh rumus Excel langsung dari matriks frekuensi mentah 8x8.",
    )
    ws.cell(2, 1).font = Font(italic=True, size=9, color="334155")
    ws.merge_cells("A2:K2")

    yellow = PatternFill("solid", fgColor=PALE_YELLOW)
    green = PatternFill("solid", fgColor=LIGHT_GREEN)
    gray = PatternFill("solid", fgColor=SOFT_GRAY)

    # --- Block A: Raw Symmetric Co-occurrence Matrix C(i,j) (rows 4..13) ---
    ws.cell(4, 1, "1. Matriks Co-occurrence Simetris Mentah C(i,j)")
    style_header(ws, 4, 1, 10, fill_color=SLATE)
    ws.merge_cells("A4:J4")

    ws.cell(5, 1, "i \\ j")
    for j in range(GLCM_LEVELS):
        ws.cell(5, 2 + j, j)
    ws.cell(5, 10, "Jumlah Baris")
    style_header(ws, 5, 1, 10)

    counts = sample_rec["glcm_counts"]
    for i in range(GLCM_LEVELS):
        r = 6 + i
        ws.cell(r, 1, i).font = Font(bold=True)
        ws.cell(r, 1).fill = gray
        ws.cell(r, 1).alignment = Alignment(horizontal="center")
        for j in range(GLCM_LEVELS):
            c = ws.cell(r, 2 + j, int(counts[i, j]))
            c.number_format = "#,##0"
            c.fill = yellow
            c.border = THIN_BORDER
        rc = ws.cell(r, 10, f"=SUM(B{r}:I{r})")
        rc.number_format = "#,##0"
        rc.border = THIN_BORDER

    ws.cell(14, 1, "Total Pasangan (N)")
    ws.cell(14, 1).font = Font(bold=True)
    for j in range(GLCM_LEVELS):
        col_l = get_column_letter(2 + j)
        c = ws.cell(14, 2 + j, f"=SUM({col_l}6:{col_l}13)")
        c.number_format = "#,##0"
        c.border = THIN_BORDER
    tot_cell = ws.cell(14, 10, "=SUM(B6:I13)")
    tot_cell.font = Font(bold=True)
    tot_cell.number_format = "#,##0"
    tot_cell.fill = green
    tot_cell.border = THIN_BORDER

    # --- Block B: Normalized GLCM Matrix P(i,j) = C(i,j) / $J$14 (rows 16..26) ---
    ws.cell(16, 1, "2. Matriks GLCM Ternormalisasi P(i,j) = C(i,j) / Total Pasangan")
    style_header(ws, 16, 1, 10, fill_color=SLATE)
    ws.merge_cells("A16:J16")

    ws.cell(17, 1, "i \\ j")
    for j in range(GLCM_LEVELS):
        ws.cell(17, 2 + j, j)
    ws.cell(17, 10, "px(i)")
    style_header(ws, 17, 1, 10)

    for i in range(GLCM_LEVELS):
        r = 18 + i
        src_r = 6 + i
        ws.cell(r, 1, i).font = Font(bold=True)
        ws.cell(r, 1).fill = gray
        ws.cell(r, 1).alignment = Alignment(horizontal="center")
        for j in range(GLCM_LEVELS):
            col_l = get_column_letter(2 + j)
            c = ws.cell(r, 2 + j, f"={col_l}{src_r}/$J$14")
            c.number_format = "0.000000"
            c.border = THIN_BORDER
        px_c = ws.cell(r, 10, f"=SUM(B{r}:I{r})")
        px_c.number_format = "0.000000"
        px_c.fill = yellow
        px_c.border = THIN_BORDER

    ws.cell(26, 1, "py(j)")
    ws.cell(26, 1).font = Font(bold=True)
    for j in range(GLCM_LEVELS):
        col_l = get_column_letter(2 + j)
        c = ws.cell(26, 2 + j, f"=SUM({col_l}18:{col_l}25)")
        c.number_format = "0.000000"
        c.fill = yellow
        c.border = THIN_BORDER
    sum_p = ws.cell(26, 10, "=SUM(B18:I25)")
    sum_p.font = Font(bold=True)
    sum_p.number_format = "0.000000"
    sum_p.fill = green
    sum_p.border = THIN_BORDER

    # --- Block C: Mean & Std Marginal + 4 GLCM Features (rows 28..42) ---
    ws.cell(28, 1, "3. Perhitungan Statistik Marginal & 4 Fitur GLCM (Rumus Manual)")
    style_header(ws, 28, 1, 5, fill_color=SLATE)
    ws.merge_cells("A28:E28")

    headers_stat = ["Parameter", "Rumus Matematis", "Nilai (Simulasi 8x8)", "Nilai (Data Fitur)", "Selisih"]
    for idx, h in enumerate(headers_stat, 1):
        ws.cell(29, idx, h)
    style_header(ws, 29, 1, 5)

    # Put 8x8 contribution grids on the right (cols M..T) for transparent verification
    grid_specs = [
        ("Kontribusi Contrast: P(i,j)*(i-j)^2", 4, lambda col_l, r: f"={col_l}{r}*($A{r}-{col_l}$17)^2"),
        ("Kontribusi Dissimilarity: P(i,j)*|i-j|", 15, lambda col_l, r: f"={col_l}{r}*ABS($A{r}-{col_l}$17)"),
        ("Kontribusi Homogeneity: P(i,j)/(1+(i-j)^2)", 26, lambda col_l, r: f"={col_l}{r}/(1+($A{r}-{col_l}$17)^2)"),
        ("Kontribusi Covariance: P(i,j)*(i-mu_x)*(j-mu_y)", 37, lambda col_l, r: f"={col_l}{r}*($A{r}-$C$30)*({col_l}$17-$C$31)"),
    ]
    for title, top_row, formula_fn in grid_specs:
        ws.cell(top_row, 12, title)
        style_header(ws, top_row, 12, 20, fill_color=SLATE)
        ws.merge_cells(start_row=top_row, start_column=12, end_row=top_row, end_column=20)
        ws.cell(top_row + 1, 12, "i \\ j")
        for j in range(GLCM_LEVELS):
            ws.cell(top_row + 1, 13 + j, j)
        style_header(ws, top_row + 1, 12, 20)
        for i in range(GLCM_LEVELS):
            rr = top_row + 2 + i
            p_row = 18 + i
            ws.cell(rr, 12, i).alignment = Alignment(horizontal="center")
            ws.cell(rr, 12).fill = gray
            for j in range(GLCM_LEVELS):
                p_col = get_column_letter(2 + j)
                c = ws.cell(rr, 13 + j, formula_fn(p_col, p_row))
                c.number_format = "0.000000"
                c.border = THIN_BORDER

    summary_rows = [
        ("mu_x", "SUM(i * px(i))", "=SUMPRODUCT(A18:A25,J18:J25)", "-", "-"),
        ("mu_y", "SUM(j * py(j))", "=SUMPRODUCT(B17:I17,B26:I26)", "-", "-"),
        ("sigma_x", "SQRT(SUM(i^2*px(i)) - mu_x^2)", "=SQRT(MAX(0,SUMPRODUCT(A18:A25,A18:A25,J18:J25)-C30^2))", "-", "-"),
        ("sigma_y", "SQRT(SUM(j^2*py(j)) - mu_y^2)", "=SQRT(MAX(0,SUMPRODUCT(B17:I17,B17:I17,B26:I26)-C31^2))", "-", "-"),
        ("Contrast", "SUM(P(i,j) * (i-j)^2)", "=SUM(M6:T13)", f"='Data Fitur'!G{sample_feature_row}", "=ABS(C34-D34)"),
        ("Dissimilarity", "SUM(P(i,j) * |i-j|)", "=SUM(M17:T24)", f"='Data Fitur'!H{sample_feature_row}", "=ABS(C35-D35)"),
        ("Homogeneity", "SUM(P(i,j) / (1+(i-j)^2))", "=SUM(M28:T35)", f"='Data Fitur'!I{sample_feature_row}", "=ABS(C36-D36)"),
        ("Correlation", "SUM(P(i,j)*(i-mu_x)*(j-mu_y))/(sigma_x*sigma_y)", "=IF(C32*C33=0,0,SUM(M39:T46)/(C32*C33))", f"='Data Fitur'!J{sample_feature_row}", "=ABS(C37-D37)"),
    ]

    for idx, (param, desc, f_sim, f_ref, f_diff) in enumerate(summary_rows):
        r = 30 + idx
        ws.cell(r, 1, param).font = Font(bold=True)
        ws.cell(r, 2, desc)
        ws.cell(r, 3, f_sim).number_format = "0.000000"
        ws.cell(r, 3).fill = green
        ws.cell(r, 4, f_ref)
        ws.cell(r, 5, f_diff)
        if f_ref != "-":
            ws.cell(r, 4).number_format = "0.000000"
            ws.cell(r, 5).number_format = "0.00000000"
        for col_i in range(1, 6):
            ws.cell(r, col_i).border = THIN_BORDER

    for col_letter, width in {
        "A": 18,
        "B": 36,
        "C": 18,
        "D": 18,
        "E": 14,
        "F": 12,
        "G": 12,
        "H": 12,
        "I": 12,
        "J": 14,
        "K": 3,
        "L": 8,
    }.items():
        ws.column_dimensions[col_letter].width = width
    for col_i in range(13, 21):
        ws.column_dimensions[get_column_letter(col_i)].width = 11


def build_excel_with_formulas(records, errors):
    """Build compact, 100% live-formula Excel workbook."""
    wb = Workbook()

    # Sheet 1: Data Fitur
    feature_ws = wb.active
    feature_ws.title = "Data Fitur"

    # Sheet 2: Jumlah Data (matches presentation Slide 11 + class averages)
    summary_ws = wb.create_sheet("Jumlah Data")

    # Sheet 3: Data Pixel HSV (1 photo = 1 row)
    hsv_meta = build_hsv_sheet(wb, records)

    # Sheet 4: Matriks GLCM (1 photo = 1 row, live Excel formulas)
    glcm_meta = build_glcm_sheet(wb, records)

    # Populate Sheet 1: Data Fitur with 100% live, short, uniform Excel formulas
    headers = ["filename", "class", *FEATURE_NAMES]
    for c, h in enumerate(headers, 1):
        feature_ws.cell(1, c, h)
    style_header(feature_ws, 1, 1, len(headers))
    feature_ws.row_dimensions[1].height = 24
    feature_ws.freeze_panes = "C2"
    feature_ws.auto_filter.ref = f"A1:J{len(records) + 1}"
    for col, width in enumerate([34, 12, 14, 14, 14, 14, 14, 16, 15, 14], 1):
        feature_ws.column_dimensions[get_column_letter(col)].width = width

    h_s, h_e = hsv_meta["h_range"]
    s_s, s_e = hsv_meta["s_range"]
    v_s, v_e = hsv_meta["v_range"]
    hsv_r0 = hsv_meta["first_data_row"]

    p_s, p_e = glcm_meta["p_range"]
    glcm_r0 = glcm_meta["first_data_row"]

    green_fill = PatternFill("solid", fgColor=LIGHT_GREEN)

    sample_idx = 0
    for idx, rec in enumerate(records):
        if rec["filename"].lower().endswith("patin (1).png"):
            sample_idx = idx
        r = idx + 2
        rh = hsv_r0 + idx
        rg = glcm_r0 + idx

        feature_ws.cell(r, 1, rec["filename"])
        feature_ws.cell(r, 2, rec["class"])

        # 4 HSV formulas directly referencing the single-row histogram in 'Data Pixel HSV'
        feature_ws.cell(
            r,
            3,
            f"=SUMPRODUCT('Data Pixel HSV'!${h_s}$2:${h_e}$2,'Data Pixel HSV'!{h_s}{rh}:{h_e}{rh})/'Data Pixel HSV'!$D{rh}",
        )
        feature_ws.cell(
            r,
            4,
            f"=SUMPRODUCT('Data Pixel HSV'!${s_s}$2:${s_e}$2,'Data Pixel HSV'!{s_s}{rh}:{s_e}{rh})/'Data Pixel HSV'!$D{rh}",
        )
        feature_ws.cell(
            r,
            5,
            f"=SUMPRODUCT('Data Pixel HSV'!${v_s}$2:${v_e}$2,'Data Pixel HSV'!{v_s}{rh}:{v_e}{rh})/'Data Pixel HSV'!$D{rh}",
        )
        feature_ws.cell(
            r,
            6,
            (
                f"=SQRT(MAX(0,SUMPRODUCT('Data Pixel HSV'!${v_s}$2:${v_e}$2,"
                f"'Data Pixel HSV'!${v_s}$2:${v_e}$2,'Data Pixel HSV'!{v_s}{rh}:{v_e}{rh})"
                f"/'Data Pixel HSV'!$D{rh}-E{r}^2))"
            ),
        )

        # 4 GLCM formulas directly referencing the single-row 64-cell GLCM in 'Matriks GLCM'
        feature_ws.cell(
            r,
            7,
            f"=SUMPRODUCT('Matriks GLCM'!{p_s}{rg}:{p_e}{rg},'Matriks GLCM'!${p_s}$4:${p_e}$4)",
        )
        feature_ws.cell(
            r,
            8,
            f"=SUMPRODUCT('Matriks GLCM'!{p_s}{rg}:{p_e}{rg},'Matriks GLCM'!${p_s}$5:${p_e}$5)",
        )
        feature_ws.cell(
            r,
            9,
            f"=SUMPRODUCT('Matriks GLCM'!{p_s}{rg}:{p_e}{rg},'Matriks GLCM'!${p_s}$6:${p_e}$6)",
        )
        feature_ws.cell(
            r,
            10,
            (
                f"=IF('Matriks GLCM'!F{rg}=0,0,"
                f"(SUMPRODUCT('Matriks GLCM'!{p_s}{rg}:{p_e}{rg},'Matriks GLCM'!${p_s}$7:${p_e}$7)"
                f"-'Matriks GLCM'!E{rg}^2)/('Matriks GLCM'!F{rg}^2))"
            ),
        )

        for col_i in range(3, 11):
            c = feature_ws.cell(r, col_i)
            c.number_format = "0.000000"
            c.fill = green_fill
            c.border = THIN_BORDER
        feature_ws.cell(r, 1).border = THIN_BORDER
        feature_ws.cell(r, 2).border = THIN_BORDER

    # Populate Sheet 2: Jumlah Data (live COUNTIF & AVERAGEIF formulas)
    last_feat_row = len(records) + 1
    sum_headers = ["class", "image_count", *(f"avg_{f}" for f in FEATURE_NAMES)]
    for col_i, h in enumerate(sum_headers, 1):
        summary_ws.cell(1, col_i, h)
    style_header(summary_ws, 1, 1, len(sum_headers))
    summary_ws.row_dimensions[1].height = 24

    for idx, cls in enumerate(CLASS_NAMES):
        r = idx + 2
        summary_ws.cell(r, 1, cls).border = THIN_BORDER
        cnt_cell = summary_ws.cell(r, 2, f"=COUNTIF('Data Fitur'!$B$2:$B${last_feat_row},A{r})")
        cnt_cell.number_format = "#,##0"
        cnt_cell.fill = green_fill
        cnt_cell.border = THIN_BORDER
        for f_idx in range(len(FEATURE_NAMES)):
            feat_col = get_column_letter(3 + f_idx)
            c = summary_ws.cell(
                r,
                3 + f_idx,
                f"=AVERAGEIF('Data Fitur'!$B$2:$B${last_feat_row},$A{r},'Data Fitur'!{feat_col}$2:{feat_col}${last_feat_row})",
            )
            c.number_format = "0.000000"
            c.border = THIN_BORDER

    tot_r = len(CLASS_NAMES) + 2
    summary_ws.cell(tot_r, 1, "TOTAL / RATA-RATA").font = Font(bold=True)
    summary_ws.cell(tot_r, 1).border = THIN_BORDER
    tot_cnt = summary_ws.cell(tot_r, 2, f"=SUM(B2:B{tot_r - 1})")
    tot_cnt.font = Font(bold=True)
    tot_cnt.number_format = "#,##0"
    tot_cnt.fill = PatternFill("solid", fgColor=PALE_YELLOW)
    tot_cnt.border = THIN_BORDER
    for f_idx in range(len(FEATURE_NAMES)):
        feat_col = get_column_letter(3 + f_idx)
        c = summary_ws.cell(
            tot_r,
            3 + f_idx,
            f"=AVERAGE('Data Fitur'!{feat_col}$2:{feat_col}${last_feat_row})",
        )
        c.font = Font(bold=True)
        c.number_format = "0.000000"
        c.fill = PatternFill("solid", fgColor=PALE_YELLOW)
        c.border = THIN_BORDER

    for col_i, width in enumerate([20, 14, 14, 14, 14, 14, 14, 16, 15, 14], 1):
        summary_ws.column_dimensions[get_column_letter(col_i)].width = width
    summary_ws.freeze_panes = "A2"

    # Grafik asli Excel 1: Jumlah Sampel per Kelas (terhubung ke rumus COUNTIF)
    ch_cnt = BarChart()
    ch_cnt.type = "col"
    ch_cnt.style = 10
    ch_cnt.title = "Jumlah Citra Ikan per Kelas (Rumus COUNTIF)"
    ch_cnt.y_axis.title = "Jumlah Citra"
    ch_cnt.x_axis.title = "Kelas Ikan"
    ch_cnt.width = 14
    ch_cnt.height = 9
    data_cnt = Reference(summary_ws, min_col=2, min_row=1, max_row=4)
    cats_cnt = Reference(summary_ws, min_col=1, min_row=2, max_row=4)
    ch_cnt.add_data(data_cnt, titles_from_data=True)
    ch_cnt.set_categories(cats_cnt)
    ch_cnt.legend = None
    summary_ws.add_chart(ch_cnt, "A8")

    # Grafik asli Excel 2: Rata-rata Fitur Warna HSV per Kelas (terhubung ke rumus AVERAGEIF)
    ch_hsv = BarChart()
    ch_hsv.type = "col"
    ch_hsv.grouping = "clustered"
    ch_hsv.style = 11
    ch_hsv.title = "Rata-Rata 4 Fitur Warna HSV per Kelas (Rumus AVERAGEIF)"
    ch_hsv.y_axis.title = "Nilai Rata-Rata"
    ch_hsv.x_axis.title = "Kelas Ikan"
    ch_hsv.width = 17
    ch_hsv.height = 9
    data_hsv = Reference(summary_ws, min_col=3, max_col=6, min_row=1, max_row=4)
    ch_hsv.add_data(data_hsv, titles_from_data=True)
    ch_hsv.set_categories(cats_cnt)
    summary_ws.add_chart(ch_hsv, "E8")

    # Grafik asli Excel 3: Rata-rata Fitur Tekstur GLCM per Kelas (terhubung ke rumus AVERAGEIF)
    ch_glcm = BarChart()
    ch_glcm.type = "col"
    ch_glcm.grouping = "clustered"
    ch_glcm.style = 12
    ch_glcm.title = "Rata-Rata 4 Fitur Tekstur GLCM per Kelas (Rumus AVERAGEIF)"
    ch_glcm.y_axis.title = "Nilai Rata-Rata"
    ch_glcm.x_axis.title = "Kelas Ikan"
    ch_glcm.width = 17
    ch_glcm.height = 9
    data_glcm = Reference(summary_ws, min_col=7, max_col=10, min_row=1, max_row=4)
    ch_glcm.add_data(data_glcm, titles_from_data=True)
    ch_glcm.set_categories(cats_cnt)
    summary_ws.add_chart(ch_glcm, "E27")

    # Sheet 5: Visual 8x8 step-by-step manual simulation for 1 fish
    build_manual_simulation_sheet(wb, records[sample_idx], sample_idx + 2)

    # Optional Sheet 6: File Bermasalah
    if errors:
        err_ws = wb.create_sheet("File Bermasalah")
        err_ws.append(["filename", "error"])
        style_header(err_ws, 1, 1, 2)
        for err in errors:
            err_ws.append([err["filename"], err["error"]])
        err_ws.column_dimensions["A"].width = 40
        err_ws.column_dimensions["B"].width = 60

    try:
        wb.calculation.fullCalcOnLoad = True
        wb.calculation.forceFullCalc = True
        wb.calculation.calcMode = "auto"
    except Exception:
        pass

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    saved_path = EXCEL_PATH
    try:
        wb.save(EXCEL_PATH)
    except PermissionError:
        saved_path = EXCEL_FALLBACK_PATH
        wb.save(saved_path)
        print(
            f"\n[INFO] File {EXCEL_PATH.name} sedang terbuka di Excel sehingga terkunci."
            f"\n       Hasil baru disimpan ke: {saved_path}"
            f"\n       Tutup file Excel lama lalu jalankan ulang script ini jika ingin menimpa {EXCEL_PATH.name}."
        )
    return saved_path


def main():
    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Input folder not found: {INPUT_DIR}\n"
            "Check that the dataset_sam_compressed folder exists."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    errors = []

    for class_name in CLASS_NAMES:
        class_folder = INPUT_DIR / class_name
        if not class_folder.exists():
            print(f"[WARNING] Missing folder: {class_folder}")
            continue

        image_paths = sorted(
            path
            for path in class_folder.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )

        for image_path in image_paths:
            try:
                bgr, mask = load_image_and_mask(image_path)
                extracted = extract_features_from_bgr_mask(bgr, mask, levels=GLCM_LEVELS)
                rel_path = image_path.relative_to(INPUT_DIR).as_posix()

                records.append(
                    {
                        "filename": rel_path,
                        "class": class_name,
                        "hsv_pixels": extracted["hsv_pixels"],
                        "glcm_counts": extracted["glcm_counts"],
                        "glcm_norm": extracted["glcm_norm"],
                        **extracted["features"],
                    }
                )
            except Exception as error:
                errors.append(
                    {
                        "filename": str(image_path.relative_to(INPUT_DIR)),
                        "error": str(error),
                    }
                )

            print(
                f"\rImages processed successfully: {len(records)}",
                end="",
                flush=True,
            )

    print()
    if not records:
        raise RuntimeError(
            "No features extracted. Check the dataset_sam_compressed folders."
        )

    # Sort consistently by (class, filename) and assign sequential image keys
    records.sort(key=lambda r: (r["class"], r["filename"]))
    for idx, rec in enumerate(records, start=1):
        rec["image_key"] = f"{rec['class']}_{idx:04d}"

    # Export CSV (pure stdlib csv -> fast & zero DLL errors)
    fieldnames = ["filename", "class", *FEATURE_NAMES]
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow({k: rec[k] for k in fieldnames})

    excel_saved = build_excel_with_formulas(records, errors)

    counts = {cls: sum(1 for r in records if r["class"] == cls) for cls in CLASS_NAMES}
    print("\n8-FEATURE HSV + GLCM EXTRACTION COMPLETE (COMPACT & 100% LIVE FORMULAS)")
    print(f"Images exported: {len(records)}")
    print(f"Errors: {len(errors)}")
    print(f"Excel file (1 foto = 1 baris + semua rumus manual): {excel_saved}")
    print(f"CSV file (numeric values): {CSV_PATH}")
    print("\nClass counts:")
    for cls, cnt in counts.items():
        print(f"  {cls:8s}: {cnt}")


if __name__ == "__main__":
    main()
