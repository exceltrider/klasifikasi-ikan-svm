# Skrip pengujian & validasi otomatis (Tahap 5):
# Memverifikasi konsistensi preprocessing, ekstraksi 16 fitur, klasifikasi SVM 3 kelas,
# integritas rumus Excel, dan kecocokan numerik (selisih = 0) antara Excel manual dan Python.

import csv
import math
from pathlib import Path
import numpy as np
import openpyxl

from p07_fish_features import (
    CLASS_NAMES,
    FEATURES_16_NAMES,
    extract_16_features_detailed,
    extract_16_features_from_bgr_mask,
    load_image_and_mask,
)
from p09_svm_core import MultiClassSVM

PROJECT_DIR = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_DIR / "dataset_sam_compressed"
OUTPUT_DIR = PROJECT_DIR / "hasil"
MODEL_PATH = PROJECT_DIR / "models" / "svm_fish_model.json"
CSV_PATH = OUTPUT_DIR / "fitur_16_hsv_glcm_hog.csv"

_MANUAL_CANDIDATES = [
    OUTPUT_DIR / "Excel Tri Dermawan_12450111812.xlsx",
    OUTPUT_DIR / "Perhitungan_Manual_Klasifikasi_Ikan_SVM.xlsx",
]
MANUAL_XLSX = next((p for p in _MANUAL_CANDIDATES if p.exists()), _MANUAL_CANDIDATES[0])
FEAT16_V2_XLSX = OUTPUT_DIR / "fitur_16_hsv_glcm_hog_v2.xlsx"
EVAL_V2_XLSX = OUTPUT_DIR / "evaluasi_svm" / "laporan_evaluasi_svm_v2.xlsx"

ACTIVE_XLSX = [
    MANUAL_XLSX,
    FEAT16_V2_XLSX,
    EVAL_V2_XLSX,
]


def test_original_files_preserved():
    print("[TEST 1] Verifikasi file Excel utama project tersedia...")
    for p in ACTIVE_XLSX:
        assert p.exists(), f"File Excel utama hilang: {p}"
        print(f"  OK: {p.relative_to(PROJECT_DIR)} ({p.stat().st_size:,} bytes)")


def test_feature_and_svm_consistency():
    print("\n[TEST 2] Verifikasi ekstraksi 16 fitur & inferensi SVM 3 kelas...")
    model = MultiClassSVM.load_json(MODEL_PATH)
    assert model.classes_ == list(CLASS_NAMES), f"Kelas tidak sesuai: {model.classes_}"
    assert model.total_support_vectors() == 50, f"Jumlah SV berubah: {model.total_support_vectors()}"

    correct = 0
    total = 0
    max_feat_diff = 0.0

    for cls in CLASS_NAMES:
        cls_files = sorted((INPUT_DIR / cls).glob("*.png"))[:5]
        assert len(cls_files) == 5, f"Sampel kelas {cls} kurang dari 5"
        for fp in cls_files:
            bgr, mask = load_image_and_mask(fp)
            r_std = extract_16_features_from_bgr_mask(bgr, mask)
            r_det = extract_16_features_detailed(bgr, mask)
            diff = float(np.max(np.abs(r_std["vector"] - r_det["vector"])))
            max_feat_diff = max(max_feat_diff, diff)
            assert diff == 0.0, f"Perbedaan fitur standard vs detailed pada {fp.name}: {diff}"

            pred_fast = model.predict(r_std["vector"])
            pred_det = model.predict_detailed(r_std["vector"])
            dec_det = model.decision_details(r_std["vector"])
            assert pred_fast == pred_det["label"] == dec_det["label"], (
                f"Inkonsistensi prediksi pada {fp.name}: {pred_fast}, {pred_det['label']}, {dec_det['label']}"
            )
            prob_sum = sum(dec_det["probabilities"].values())
            assert abs(prob_sum - 1.0) < 1e-6, f"Total probabilitas != 1: {prob_sum}"
            total += 1
            if pred_fast == cls:
                correct += 1

    print(f"  OK: Max selisih extract_16_features vs detailed = {max_feat_diff:.2e}")
    print(f"  OK: Uji inferensi 3 kelas ({total} sampel): benar {correct}/{total} ({correct/total*100:.1f}%)")


def test_manual_excel_math_vs_python():
    print("\n[TEST 3] Validasi matematis isi workbook manual Excel vs Python & CSV...")
    wb = openpyxl.load_workbook(MANUAL_XLSX, data_only=False)
    expected_sheets = [
        "1. Rekap 16 Fitur & Bukti CSV",
        "2. Perhitungan Fitur HSV",
        "3. Perhitungan Fitur GLCM",
        "4. Perhitungan Fitur HOG",
        "5. Data Histogram HSV (256x128)",
        "6. Standardisasi Z-Score (201)",
        "7. Perhitungan SVM RBF OvO",
        "8. Nilai Asli CSV & Python",
    ]
    assert set(wb.sheetnames) == set(expected_sheets), f"Daftar sheet tidak cocok: {wb.sheetnames}"

    ws_ref = wb["8. Nilai Asli CSV & Python"]
    ref_feats = {ws_ref.cell(r, 3).value: float(ws_ref.cell(r, 4).value) for r in range(7, 23)}
    ref_svm_f = {
        "patin__vs__gabus": float(ws_ref.cell(26, 4).value),
        "patin__vs__lele": float(ws_ref.cell(27, 4).value),
        "gabus__vs__lele": float(ws_ref.cell(28, 4).value),
    }
    ref_svm_platt = {
        "patin__vs__gabus": float(ws_ref.cell(29, 4).value),
        "patin__vs__lele": float(ws_ref.cell(30, 4).value),
        "gabus__vs__lele": float(ws_ref.cell(31, 4).value),
    }
    ref_pred = str(ws_ref.cell(35, 4).value)

    # 1) Verifikasi HSV dari Sheet 5 (Data Histogram HSV)
    ws_hist = wb["5. Data Histogram HSV (256x128)"]
    ks = np.arange(256, dtype=np.float64)
    fh = np.array([float(ws_hist.cell(5 + k, 2).value) for k in range(256)])
    fs = np.array([float(ws_hist.cell(5 + k, 3).value) for k in range(256)])
    fv = np.array([float(ws_hist.cell(5 + k, 4).value) for k in range(256)])
    n_fg = fh.sum()
    assert n_fg == fs.sum() == fv.sum() > 0
    ex_hsv = {
        "mean_h": float(np.sum(ks * fh) / n_fg),
        "mean_s": float(np.sum(ks * fs) / n_fg),
        "mean_v": float(np.sum(ks * fv) / n_fg),
        "std_v": float(math.sqrt(max(0.0, np.sum((ks ** 2) * fv) / n_fg - (np.sum(ks * fv) / n_fg) ** 2))),
    }
    for k, val in ex_hsv.items():
        err = abs(val - ref_feats[k])
        assert err < 1e-11, f"Selisih HSV {k} terlalu besar: {err}"
        print(f"  HSV  {k:18s}: Excel={val:.8f} | CSV={ref_feats[k]:.8f} | selisih={err:.2e}")

    # 2) Verifikasi GLCM 6-offset dari Sheet 3
    ws_glcm = wb["3. Perhitungan Fitur GLCM"]
    offset_starts = [27, 39, 51, 63, 75, 87]
    total_norm = np.zeros((8, 8), dtype=np.float64)
    for r0 in offset_starts:
        raw_m = np.array([[float(ws_glcm.cell(r0 + i, 3 + j).value) for j in range(8)] for i in range(8)])
        s = raw_m.sum()
        if s > 0:
            total_norm += raw_m / s
    p_avg = total_norm / total_norm.sum()
    ii, jj = np.indices((8, 8))
    px = p_avg.sum(axis=1)
    lv = np.arange(8, dtype=np.float64)
    mu_i = float(np.sum(lv * px))
    var_i = float(np.sum(((lv - mu_i) ** 2) * px))
    std_i = math.sqrt(var_i)
    ex_glcm = {
        "glcm_contrast": float(np.sum(((ii - jj) ** 2) * p_avg)),
        "glcm_dissimilarity": float(np.sum(np.abs(ii - jj) * p_avg)),
        "glcm_homogeneity": float(np.sum(p_avg / (1.0 + (ii - jj) ** 2))),
        "glcm_correlation": float(np.sum((ii - mu_i) * (jj - mu_i) * p_avg) / (std_i * std_i)),
    }
    for k, val in ex_glcm.items():
        err = abs(val - ref_feats[k])
        assert err < 1e-12, f"Selisih GLCM {k} terlalu besar: {err}"
        print(f"  GLCM {k:18s}: Excel={val:.8f} | CSV={ref_feats[k]:.8f} | selisih={err:.2e}")

    # 3) Verifikasi HOG 8-bin dari Sheet 4
    ws_hog = wb["4. Perhitungan Fitur HOG"]
    h_l = np.array([float(ws_hog.cell(7 + b, 4).value) for b in range(8)])
    h_r = np.array([float(ws_hog.cell(7 + b, 5).value) for b in range(8)])
    hl_n = h_l / (math.sqrt(float(np.sum(h_l ** 2))) + 1e-6)
    hr_n = h_r / (math.sqrt(float(np.sum(h_r ** 2))) + 1e-6)
    hs = hl_n + hr_n
    hog_fin = hs / (math.sqrt(float(np.sum(hs ** 2))) + 1e-6)
    for b in range(8):
        k = f"hog_{b}"
        err = abs(float(hog_fin[b]) - ref_feats[k])
        # Toleransi 1e-7 karena Sobel/histogram HOG memakai float32 di OpenCV/NumPy vs float64 di Excel
        assert err < 1e-7, f"Selisih HOG {k} terlalu besar: {err}"
        print(f"  HOG  {k:18s}: Excel={hog_fin[b]:.8f} | CSV={ref_feats[k]:.8f} | selisih={err:.2e}")

    # 4) Verifikasi Z-Score & 3 Pasangan SVM RBF OvO dari Sheet 6 & 7
    ws_z = wb["6. Standardisasi Z-Score (201)"]
    raw_all = np.array([[float(ws_z.cell(r, 3 + j).value) for j in range(16)] for r in range(4, 205)])
    mu_all = raw_all.mean(axis=0)
    sd_all = raw_all.std(axis=0, ddof=0)
    # Cari baris sampel di Sheet 6
    sample_name = wb["1. Rekap 16 Fitur & Bukti CSV"].cell(5, 4).value
    samp_row_idx = next(i for i in range(201) if ws_z.cell(4 + i, 1).value == sample_name)
    z_sample = (raw_all[samp_row_idx] - mu_all) / sd_all

    ws_svm = wb["7. Perhitungan SVM RBF OvO"]
    gamma = float(ws_svm.cell(4, 2).value)
    pair_blocks = []
    for r in range(1, ws_svm.max_row + 1):
        val = ws_svm.cell(r, 1).value
        if isinstance(val, str) and "Model Biner OvO:" in val:
            pair_blocks.append(r)
    assert len(pair_blocks) == 3, f"Harus ada 3 blok model biner OvO, ditemukan {len(pair_blocks)}"

    pair_keys = ["patin__vs__gabus", "patin__vs__lele", "gabus__vs__lele"]
    votes = {"patin": 0, "gabus": 0, "lele": 0}
    margins = {"patin": 0.0, "gabus": 0.0, "lele": 0.0}
    pair_cls = [("patin", "gabus"), ("patin", "lele"), ("gabus", "lele")]

    for pkey, (ca, cb), br in zip(pair_keys, pair_cls, pair_blocks):
        info_r = br + 1
        hdr_r = br + 2
        # Pastikan header S/T/U sejajar tanpa pergeseran kolom!
        assert ws_svm.cell(hdr_r, 19).value == "||SV_i - X_uji||²", f"Header S salah pada {pkey}"
        assert ws_svm.cell(hdr_r, 20).value == "K(SV_i, X_uji)", f"Header T salah pada {pkey}"
        assert ws_svm.cell(hdr_r, 21).value == "alpha_i*y_i*K", f"Header U salah pada {pkey}"

        b_val = float(ws_svm.cell(info_r, 2).value)
        pa = float(ws_svm.cell(info_r, 4).value)
        pb = float(ws_svm.cell(info_r, 6).value)

        r_sv = hdr_r + 1
        sv_contribs = []
        while ws_svm.cell(r_sv, 1).value and str(ws_svm.cell(r_sv, 1).value).startswith("SV-"):
            # Verifikasi formula kolom S, T, U benar-benar di kolom 19, 20, 21
            assert str(ws_svm.cell(r_sv, 19).value).startswith("=SUMXMY2(")
            assert str(ws_svm.cell(r_sv, 20).value).startswith("=EXP(")
            assert str(ws_svm.cell(r_sv, 21).value).startswith("=B")
            dc = float(ws_svm.cell(r_sv, 2).value)
            sv_v = np.array([float(ws_svm.cell(r_sv, 3 + j).value) for j in range(16)])
            d2 = float(np.sum((sv_v - z_sample) ** 2))
            kv = math.exp(-gamma * d2)
            sv_contribs.append(dc * kv)
            r_sv += 1

        f_excel = sum(sv_contribs) + b_val
        platt_excel = 1.0 / (1.0 + math.exp(max(-30.0, min(30.0, pa * f_excel + pb))))
        err_f = abs(f_excel - ref_svm_f[pkey])
        err_p = abs(platt_excel - ref_svm_platt[pkey])
        assert err_f < 1e-11, f"Selisih f({pkey}) terlalu besar: {err_f}"
        assert err_p < 1e-11, f"Selisih Platt({pkey}) terlalu besar: {err_p}"
        print(
            f"  SVM  {pkey:18s}: f_Excel={f_excel:+.8f} | f_Py={ref_svm_f[pkey]:+.8f} | "
            f"selisih={err_f:.2e} | Platt={platt_excel:.6f}"
        )
        if f_excel >= 0:
            votes[ca] += 1
        else:
            votes[cb] += 1
        margins[ca] += f_excel
        margins[cb] -= f_excel

    scores = {c: votes[c] + 1e-4 * math.tanh(margins[c]) for c in CLASS_NAMES}
    pred_excel = max(CLASS_NAMES, key=lambda c: scores[c])
    assert pred_excel == ref_pred, f"Prediksi Excel ({pred_excel}) != Python ({ref_pred})"
    print(f"  SVM  Keputusan OvO     : votes={votes} | Prediksi Excel='{pred_excel}' == Python='{ref_pred}' [COCOK 100%]")
    wb.close()


def test_eval_v2_and_feat16_v2_integrity():
    print("\n[TEST 4] Verifikasi integritas laporan_evaluasi_svm_v2.xlsx & fitur_16_hsv_glcm_hog_v2.xlsx...")
    wb_e = openpyxl.load_workbook(EVAL_V2_XLSX, data_only=False)
    ws_z = wb_e["Standardisasi Z-Score"]
    assert str(ws_z.cell(3, 3).value).startswith("=STDEVP("), "Standardisasi Z-Score harus memakai STDEVP"

    ws_sim = wb_e["Simulasi Kernel RBF SVM"]
    blocks = [r for r in range(1, ws_sim.max_row + 1) if isinstance(ws_sim.cell(r, 1).value, str) and "Simulasi Fungsi Keputusan Biner OvO" in ws_sim.cell(r, 1).value]
    assert len(blocks) == 3, f"Simulasi Kernel RBF SVM harus memuat 3 pasangan OvO, ditemukan {len(blocks)}"
    for br in blocks:
        hdr_r = br + 2
        sv_r = br + 3
        assert ws_sim.cell(hdr_r, 19).value == "||SV_i - X3||^2"
        assert ws_sim.cell(hdr_r, 20).value == "K(SV_i, X3)"
        assert ws_sim.cell(hdr_r, 21).value == "alpha_i*y_i*K"
        assert str(ws_sim.cell(sv_r, 19).value).startswith("=SUMXMY2(")
        assert str(ws_sim.cell(sv_r, 20).value).startswith("=EXP(")
        assert str(ws_sim.cell(sv_r, 21).value).startswith("=B")
        assert ws_sim.cell(sv_r, 22).value is None, "Kolom V (22) harus kosong setelah perbaikan bug pergeseran"
    wb_e.close()
    print("  OK: Bug pergeseran kolom S/T/U/V pada laporan_evaluasi_svm_v2.xlsx teratasi & 3 pasangan OvO terverifikasi.")

    wb_f = openpyxl.load_workbook(FEAT16_V2_XLSX, data_only=False)
    ws_f = wb_f["Data 16 Fitur"]
    assert ws_f.max_row == 202 and ws_f.max_column == 19
    # Pastikan label sumber baris 2 (shutterstock) adalah 'Variasi' konsisten dengan CSV 'Sampel Variasi'
    assert ws_f.cell(2, 3).value == "Variasi", f"Label sumber tidak konsisten: {ws_f.cell(2, 3).value}"
    wb_f.close()
    print("  OK: fitur_16_hsv_glcm_hog_v2.xlsx terverifikasi (201 citra x 16 fitur, label sumber konsisten).")


def main():
    test_original_files_preserved()
    test_feature_and_svm_consistency()
    test_manual_excel_math_vs_python()
    test_eval_v2_and_feat16_v2_integrity()
    print("\n" + "=" * 70)
    print("SEMUA PENGUJIAN & VALIDASI (TAHAP 5) LULUS 100% TANPA ERROR!")
    print("=" * 70)


if __name__ == "__main__":
    main()
