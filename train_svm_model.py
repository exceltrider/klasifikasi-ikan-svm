# Pelatihan, Grid Search, K-Fold CV, dan evaluasi SVM 16 fitur (4 HSV + 4 GLCM + 8 HOG)

import csv
from datetime import datetime
import json
from pathlib import Path
import re
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from fish_features import (
    CLASS_NAMES,
    FEATURES_16_NAMES,
    SUPPORTED_EXTENSIONS,
    extract_16_features_from_bgr_mask,
    extract_features_from_bgr_mask,
    load_image_and_mask,
)
from svm_core import (
    MultiClassSVM,
    compute_classification_metrics,
    stratified_kfold_splits,
    stratified_train_test_split,
)

PROJECT_DIR = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_DIR / "dataset_sam_compressed"
OUTPUT_DIR = PROJECT_DIR / "hasil"
FEAT16_CSV_PATH = OUTPUT_DIR / "fitur_16_hsv_glcm_hog.csv"
FEAT16_EXCEL_PATH = OUTPUT_DIR / "fitur_16_hsv_glcm_hog.xlsx"
MODEL_DIR = PROJECT_DIR / "models"
MODEL_PATH = MODEL_DIR / "svm_fish_model.json"
EVAL_DIR = OUTPUT_DIR / "evaluasi_svm"
EVAL_EXCEL_PATH = EVAL_DIR / "laporan_evaluasi_svm.xlsx"
EVAL_JSON_PATH = EVAL_DIR / "ringkasan_evaluasi.json"

ORIG_PATTERN = re.compile(r"^(Patin|Gabus|Lele) \(\d+\)\.png$", re.IGNORECASE)

NAVY = "0B1628"
SLATE = "1E3A5F"
LIGHT_BLUE = "D9E1F2"
LIGHT_GREEN = "E2F0D9"
PALE_YELLOW = "FFF2CC"
LIGHT_RED = "FCE4D6"
WHITE = "FFFFFF"
THIN_SIDE = Side(style="thin", color="B8C2CC")
THIN_BORDER = Border(left=THIN_SIDE, right=THIN_SIDE, top=THIN_SIDE, bottom=THIN_SIDE)

FEATURE_GROUPS_DOC = [
    ("Warna HSV (4 fitur)", "mean_h, mean_s, mean_v, std_v",
     "Sama seperti baseline UTS: rata-rata Hue, Saturation, Value, dan Standar Deviasi Value piksel ikan."),
    ("Tekstur GLCM 4-Arah (4 fitur)", "glcm_contrast, glcm_dissimilarity, glcm_homogeneity, glcm_correlation",
     "Sama seperti baseline UTS, namun diekstrak pada ikan yang sudah disejajarkan & dinormalisasi skala (256x128) rata-rata 4 arah (0°, 45°, 90°, 135°)."),
    ("Bentuk HOG Ringkas (8 fitur)", "hog_0 (0°-22.5°), hog_1 (22.5°-45°), ..., hog_7 (157.5°-180°)",
     "Histogram of Oriented Gradients ternormalisasi L2 & CLAHE (8 arah gradien) untuk menangkap siluet tubuh, sirip, dan bentuk ekor secara tahan cahaya (sesuai jurnal Jatisi)."),
]


def style_hdr(ws, row, c1, c2, color=NAVY):
    fill = PatternFill("solid", fgColor=color)
    font = Font(bold=True, color=WHITE, size=10)
    align = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for c in range(c1, c2 + 1):
        cell = ws.cell(row, c)
        cell.fill = fill
        cell.font = font
        cell.alignment = align
        cell.border = THIN_BORDER


def extract_all_dataset_features():
    """Extract both 8-feature baseline and 16-feature (HSV+GLCM+HOG) vectors."""
    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"Folder dataset tidak ditemukan: {INPUT_DIR}")

    records = []
    for cls in CLASS_NAMES:
        cls_dir = INPUT_DIR / cls
        if not cls_dir.exists():
            continue
        paths = sorted(
            p for p in cls_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        for p in paths:
            bgr, mask = load_image_and_mask(p)
            rel = p.relative_to(INPUT_DIR).as_posix()
            res8 = extract_features_from_bgr_mask(bgr, mask)
            res16 = extract_16_features_from_bgr_mask(bgr, mask)
            records.append(
                {
                    "filename": rel,
                    "class": cls,
                    "is_original_redmi": bool(ORIG_PATTERN.match(p.name)),
                    "vec8": res8["vector"],
                    "vec16": res16["vector"],
                    "feats16": res16["features"],
                }
            )
            print(f"\rEkstraksi 16 fitur (HSV+GLCM+HOG): {len(records)} foto...", end="", flush=True)
    print()

    records.sort(key=lambda r: (r["class"], r["filename"]))
    filenames = np.array([r["filename"] for r in records])
    labels = np.array([r["class"] for r in records])
    is_orig = np.array([r["is_original_redmi"] for r in records], dtype=bool)
    X8 = np.array([r["vec8"] for r in records], dtype=np.float64)
    X16 = np.array([r["vec16"] for r in records], dtype=np.float64)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = ["filename", "class", "sumber", *FEATURES_16_NAMES]
    with open(FEAT16_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow(
                {
                    "filename": r["filename"],
                    "class": r["class"],
                    "sumber": "Redmi C67" if r["is_original_redmi"] else "Tambahan Internet",
                    **r["feats16"],
                }
            )

    export_16_features_excel(records, FEAT16_EXCEL_PATH)
    return filenames, labels, is_orig, X8, X16


def export_16_features_excel(records, out_path):
    wb = Workbook()
    ws1 = wb.active
    ws1.title = "Data 16 Fitur"
    headers = ["filename", "class", "sumber", *FEATURES_16_NAMES]
    ws1.append(headers)
    style_hdr(ws1, 1, 1, len(headers))
    ws1.row_dimensions[1].height = 24

    for idx, r in enumerate(records, start=2):
        row_vals = [
            r["filename"],
            r["class"],
            "Redmi C67" if r["is_original_redmi"] else "Internet",
            *[float(r["feats16"][k]) for k in FEATURES_16_NAMES],
        ]
        ws1.append(row_vals)
        for c_i in range(4, len(headers) + 1):
            ws1.cell(idx, c_i).number_format = "0.000000"

    ws1.freeze_panes = "D2"
    ws1.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{len(records) + 1}"
    ws1.column_dimensions["A"].width = 34
    ws1.column_dimensions["B"].width = 10
    ws1.column_dimensions["C"].width = 13
    for c_i in range(4, len(headers) + 1):
        ws1.column_dimensions[get_column_letter(c_i)].width = 14

    # Sheet 2: Ringkasan per Kelas (live COUNTIF & AVERAGEIF)
    ws2 = wb.create_sheet("Ringkasan per Kelas")
    last_r = len(records) + 1
    ws2.append(["class", "jumlah_foto", *(f"avg_{k}" for k in FEATURES_16_NAMES)])
    style_hdr(ws2, 1, 1, 2 + len(FEATURES_16_NAMES))
    green = PatternFill("solid", fgColor=LIGHT_GREEN)
    yellow = PatternFill("solid", fgColor=PALE_YELLOW)

    for idx, cls in enumerate(CLASS_NAMES, start=2):
        ws2.cell(idx, 1, cls).border = THIN_BORDER
        c_cnt = ws2.cell(idx, 2, f"=COUNTIF('Data 16 Fitur'!$B$2:$B${last_r},A{idx})")
        c_cnt.number_format = "#,##0"
        c_cnt.fill = green
        c_cnt.border = THIN_BORDER
        for k_i in range(len(FEATURES_16_NAMES)):
            src_col = get_column_letter(4 + k_i)
            c = ws2.cell(
                idx,
                3 + k_i,
                f"=AVERAGEIF('Data 16 Fitur'!$B$2:$B${last_r},$A{idx},'Data 16 Fitur'!{src_col}$2:{src_col}${last_r})",
            )
            c.number_format = "0.0000"
            c.border = THIN_BORDER

    tot_r = len(CLASS_NAMES) + 2
    ws2.cell(tot_r, 1, "TOTAL / RATA-RATA").font = Font(bold=True)
    ws2.cell(tot_r, 1).fill = yellow
    ws2.cell(tot_r, 1).border = THIN_BORDER
    c_tot = ws2.cell(tot_r, 2, f"=SUM(B2:B{tot_r - 1})")
    c_tot.font = Font(bold=True)
    c_tot.number_format = "#,##0"
    c_tot.fill = yellow
    c_tot.border = THIN_BORDER
    for k_i in range(len(FEATURES_16_NAMES)):
        src_col = get_column_letter(4 + k_i)
        c = ws2.cell(tot_r, 3 + k_i, f"=AVERAGE('Data 16 Fitur'!{src_col}$2:{src_col}${last_r})")
        c.font = Font(bold=True)
        c.number_format = "0.0000"
        c.fill = yellow
        c.border = THIN_BORDER
    for c_i in range(1, 3 + len(FEATURES_16_NAMES)):
        ws2.column_dimensions[get_column_letter(c_i)].width = 15

    # Sheet 3: Kamus 16 Fitur
    ws3 = wb.create_sheet("Kamus 16 Fitur")
    ws3.append(["Kelompok Fitur", "Daftar Fitur", "Penjelasan Singkat"])
    style_hdr(ws3, 1, 1, 3)
    for row_i, (grp, flist, desc) in enumerate(FEATURE_GROUPS_DOC, start=2):
        ws3.append([grp, flist, desc])
        ws3.cell(row_i, 1).font = Font(bold=True)
        for c_i in range(1, 4):
            ws3.cell(row_i, c_i).alignment = Alignment(vertical="top", wrap_text=True)
            ws3.cell(row_i, c_i).border = THIN_BORDER
        ws3.row_dimensions[row_i].height = 42
    ws3.column_dimensions["A"].width = 28
    ws3.column_dimensions["B"].width = 46
    ws3.column_dimensions["C"].width = 62

    try:
        wb.calculation.fullCalcOnLoad = True
        wb.calculation.forceFullCalc = True
    except Exception:
        pass
    try:
        wb.save(out_path)
    except PermissionError:
        alt = out_path.with_name(out_path.stem + "_baru.xlsx")
        wb.save(alt)


def deduplicate_indices(labels, X8):
    seen = set()
    keep = []
    for idx in range(len(X8)):
        key = (str(labels[idx]), tuple(np.round(X8[idx], 6).tolist()))
        if key not in seen:
            seen.add(key)
            keep.append(idx)
    return np.array(keep, dtype=np.int64)


def evaluate_kfold(X, y, k, kernel, C, gamma=0.015625, degree=2, seed=42):
    splits = stratified_kfold_splits(y, k=k, seed=seed)
    oof_preds = np.empty_like(y)
    fold_accs = []
    for fold_i, (tr_idx, va_idx) in enumerate(splits):
        clf = MultiClassSVM(
            C=C, kernel=kernel, gamma=gamma, degree=degree, seed=seed + fold_i
        )
        clf.fit(X[tr_idx], y[tr_idx], class_order=CLASS_NAMES)
        preds = clf.predict(X[va_idx])
        oof_preds[va_idx] = preds
        fold_accs.append(float(np.mean(preds == y[va_idx])))
    metrics = compute_classification_metrics(y, oof_preds, CLASS_NAMES)
    metrics["fold_accuracies"] = fold_accs
    metrics["mean_fold_accuracy"] = float(np.mean(fold_accs))
    return metrics, oof_preds


def run_grid_search_16(X_full, y_full, X_uniq, y_uniq, web_mask_uniq):
    candidates = []
    for C in (0.5, 1.0, 5.0, 10.0):
        candidates.append({"kernel": "linear", "C": C, "gamma": 0.0625, "degree": 1})
    for C in (1.0, 5.0, 10.0):
        for deg in (2, 3):
            candidates.append({"kernel": "poly", "C": C, "gamma": 0.05, "degree": deg})
    for C in (5.0, 10.0, 20.0):
        for gamma in (0.015625, 0.03125, 0.05, 0.0625):
            candidates.append({"kernel": "rbf", "C": C, "gamma": gamma, "degree": 3})

    results = []
    for cfg in candidates:
        m_uniq, oof_u = evaluate_kfold(
            X_uniq, y_uniq, k=5, kernel=cfg["kernel"], C=cfg["C"], gamma=cfg["gamma"], degree=cfg["degree"]
        )
        m_full, _ = evaluate_kfold(
            X_full, y_full, k=5, kernel=cfg["kernel"], C=cfg["C"], gamma=cfg["gamma"], degree=cfg["degree"]
        )
        web_acc = float(np.mean(oof_u[web_mask_uniq] == y_uniq[web_mask_uniq])) if np.any(web_mask_uniq) else 1.0
        results.append(
            {
                **cfg,
                "cv5_unique_acc": m_uniq["accuracy"],
                "cv5_unique_f1": m_uniq["macro_f1"],
                "cv5_web_acc": web_acc,
                "cv5_full_acc": m_full["accuracy"],
                "cv5_full_f1": m_full["macro_f1"],
            }
        )

    best_per_kernel = {}
    for kname in ("linear", "poly", "rbf"):
        subset = [r for r in results if r["kernel"] == kname]
        subset.sort(
            key=lambda r: (
                round(r["cv5_unique_acc"], 6),
                round(r["cv5_web_acc"], 6),
                round(r["cv5_unique_f1"], 6),
                round(r["cv5_full_acc"], 6),
                -abs(np.log10(max(r["C"], 1e-3)) - 1.0),
            ),
            reverse=True,
        )
        best_per_kernel[kname] = subset[0]

    ranked = sorted(
        best_per_kernel.values(),
        key=lambda r: (
            round(r["cv5_unique_acc"], 6),
            round(r["cv5_web_acc"], 6),
            round(r["cv5_unique_f1"], 6),
            1 if r["kernel"] == "rbf" else 0,
        ),
        reverse=True,
    )
    return results, best_per_kernel, ranked[0]


def save_confusion_matrix_plot(cm_test, acc_test, cm_cv, acc_cv, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=160)
    fig.patch.set_facecolor("#0C0F14")
    labels = [c.capitalize() for c in CLASS_NAMES]
    panels = [
        (axes[0], np.array(cm_test), f"Hold-Out Test 80/20 (Akurasi: {acc_test*100:.2f}%)"),
        (axes[1], np.array(cm_cv), f"5-Fold CV Unik 16 Fitur (Akurasi: {acc_cv*100:.2f}%)"),
    ]
    for ax, cm, title in panels:
        ax.set_facecolor("#131720")
        ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(title, color="#F1F5F9", fontsize=11, fontweight="bold", pad=12)
        ticks = np.arange(len(labels))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(labels, color="#E2E8F0", fontsize=10)
        ax.set_yticklabels(labels, color="#E2E8F0", fontsize=10)
        ax.set_xlabel("Prediksi Model SVM", color="#94A3B8", fontsize=10)
        ax.set_ylabel("Kelas Aktual", color="#94A3B8", fontsize=10)
        thresh = cm.max() / 2.0 if cm.max() > 0 else 1.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = cm[i, j]
                ax.text(
                    j, i, f"{val}", ha="center", va="center",
                    color="white" if val > thresh else "#0C0F14",
                    fontsize=13, fontweight="bold",
                )
        for sp in ax.spines.values():
            sp.set_edgecolor("#1F2633")
    plt.tight_layout(pad=2.0)
    plt.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def save_kernel_comparison_plot(kfold_table, comp_8_vs_16, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=160)
    fig.patch.set_facecolor("#0C0F14")

    ax = axes[0]
    ax.set_facecolor("#131720")
    folds = [3, 4, 5]
    kernels = ["linear", "poly", "rbf"]
    klabels = {"linear": "SVM Linear", "poly": "SVM Polynomial", "rbf": "SVM RBF"}
    colors = {"linear": "#38BDF8", "poly": "#F59E0B", "rbf": "#10B981"}
    x = np.arange(len(folds))
    w = 0.25
    for idx, kname in enumerate(kernels):
        accs = [
            next(r["unique_accuracy"] * 100.0 for r in kfold_table if r["kernel"] == kname and r["k_fold"] == kf)
            for kf in folds
        ]
        bars = ax.bar(x + (idx - 1) * w, accs, width=w, label=klabels[kname], color=colors[kname], edgecolor="#0C0F14")
        for bar, val in zip(bars, accs):
            ax.text(bar.get_x() + bar.get_width() / 2.0, val + 0.4, f"{val:.1f}%", ha="center", va="bottom", color="#F1F5F9", fontsize=8.5, fontweight="bold")
    ax.set_title("Perbandingan Kernel SVM 16 Fitur (Dataset Unik)", color="#F1F5F9", fontsize=10.5, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k}-Fold" for k in folds], color="#E2E8F0")
    ax.set_ylabel("Akurasi (%)", color="#94A3B8")
    ax.set_ylim(85, 106)
    ax.tick_params(colors="#E2E8F0")
    ax.grid(axis="y", color="#1F2633", linestyle="--", alpha=0.8)
    ax.legend(loc="upper center", ncol=3, facecolor="#0C0F14", edgecolor="#1F2633", labelcolor="#F1F5F9", fontsize=8.5)
    for sp in ax.spines.values():
        sp.set_edgecolor("#1F2633")

    ax2 = axes[1]
    ax2.set_facecolor("#131720")
    cats = ["5-Fold CV\n(Semua Unik)", "5-Fold CV\n(Foto Internet)", "Hold-Out\nTest 20%"]
    v8 = [
        comp_8_vs_16["baseline_8"]["cv5_unique_acc"] * 100.0,
        comp_8_vs_16["baseline_8"]["cv5_web_acc"] * 100.0,
        comp_8_vs_16["baseline_8"]["holdout_acc"] * 100.0,
    ]
    v16 = [
        comp_8_vs_16["upgraded_16"]["cv5_unique_acc"] * 100.0,
        comp_8_vs_16["upgraded_16"]["cv5_web_acc"] * 100.0,
        comp_8_vs_16["upgraded_16"]["holdout_acc"] * 100.0,
    ]
    x2 = np.arange(len(cats))
    b1 = ax2.bar(x2 - 0.18, v8, width=0.34, label="8 Fitur (HSV + GLCM)", color="#475569", edgecolor="#0C0F14")
    b2 = ax2.bar(x2 + 0.18, v16, width=0.34, label="16 Fitur (HSV + GLCM + HOG)", color="#10B981", edgecolor="#0C0F14")
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, val + 0.8, f"{val:.1f}%", ha="center", va="bottom", color="#F1F5F9", fontsize=9, fontweight="bold")
    ax2.set_title("Peningkatan Akurasi: 8 Fitur (UTS) vs 16 Fitur (+8 HOG)", color="#F1F5F9", fontsize=10.5, fontweight="bold", pad=12)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, color="#E2E8F0", fontsize=9)
    ax2.set_ylabel("Akurasi (%)", color="#94A3B8")
    ax2.set_ylim(55, 112)
    ax2.tick_params(colors="#E2E8F0")
    ax2.grid(axis="y", color="#1F2633", linestyle="--", alpha=0.8)
    ax2.legend(loc="upper center", ncol=2, facecolor="#0C0F14", edgecolor="#1F2633", labelcolor="#F1F5F9", fontsize=8.5)
    for sp in ax2.spines.values():
        sp.set_edgecolor("#1F2633")

    plt.tight_layout(pad=1.8)
    plt.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def save_feature_scatter_plot(X16, y, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=160)
    fig.patch.set_facecolor("#0C0F14")
    colors = {"patin": "#38BDF8", "gabus": "#F59E0B", "lele": "#10B981"}
    markers = {"patin": "o", "gabus": "s", "lele": "^"}

    pairs = [
        (0, 3, "Mean Hue (H)", "Std Value (V)", "Sebaran Warna HSV (Mean H vs Std V)"),
        (8, 12, "HOG Bin 0 (Gradien Horizontal)", "HOG Bin 4 (Gradien Vertikal)", "Sebaran Fitur Bentuk HOG (Horizontal vs Vertikal)"),
    ]
    for ax, (i1, i2, xl, yl, title) in zip(axes, pairs):
        ax.set_facecolor("#131720")
        for cls in CLASS_NAMES:
            m = y == cls
            ax.scatter(
                X16[m, i1], X16[m, i2], c=colors[cls], marker=markers[cls],
                s=44, alpha=0.85, edgecolors="#0C0F14", linewidths=0.6,
                label=f"{cls.capitalize()} (n={int(m.sum())})",
            )
        ax.set_title(title, color="#F1F5F9", fontsize=10.5, fontweight="bold", pad=10)
        ax.set_xlabel(xl, color="#94A3B8", fontsize=9.5)
        ax.set_ylabel(yl, color="#94A3B8", fontsize=9.5)
        ax.tick_params(colors="#E2E8F0")
        ax.grid(color="#1F2633", linestyle="--", alpha=0.7)
        ax.legend(facecolor="#0C0F14", edgecolor="#1F2633", labelcolor="#F1F5F9", fontsize=9)
        for sp in ax.spines.values():
            sp.set_edgecolor("#1F2633")
    plt.tight_layout(pad=2.0)
    plt.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def build_evaluation_excel(
    filenames, labels, X16, test_idx, test_preds, test_probs,
    kfold_table, comp_8_vs_16, best_cfg, final_model, n_unique, out_path,
):
    wb = Workbook()
    green = PatternFill("solid", fgColor=LIGHT_GREEN)
    yellow = PatternFill("solid", fgColor=PALE_YELLOW)
    blue = PatternFill("solid", fgColor=LIGHT_BLUE)
    red = PatternFill("solid", fgColor=LIGHT_RED)

    ws1 = wb.active
    ws1.title = "Ringkasan Evaluasi"
    ws1.cell(1, 1, "LAPORAN EVALUASI KLASIFIKASI IKAN — SVM 16 FITUR (HSV + GLCM + HOG)")
    style_hdr(ws1, 1, 1, 7, NAVY)
    ws1.merge_cells("A1:G1")
    ws1.row_dimensions[1].height = 26

    info_rows = [
        ("Model Terbaik", f"SVM One-vs-One (Kernel: {best_cfg['kernel'].upper()})"),
        ("Hyperparameter", f"C = {best_cfg['C']}, gamma = {best_cfg['gamma']}, degree = {best_cfg['degree']}"),
        ("Total Support Vectors", final_model.total_support_vectors()),
        ("Jumlah Fitur", "16 Fitur (4 Warna HSV + 4 Tekstur GLCM + 8 Bentuk HOG)"),
        ("Dataset Total / Unik", f"{len(X16)} foto total ({n_unique} unik)"),
        ("Tanggal Pelatihan", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    ]
    for idx, (k, v) in enumerate(info_rows, start=3):
        ws1.cell(idx, 1, k).font = Font(bold=True)
        ws1.cell(idx, 1).fill = blue
        ws1.cell(idx, 1).border = THIN_BORDER
        ws1.cell(idx, 2, v).border = THIN_BORDER
        ws1.merge_cells(start_row=idx, start_column=2, end_row=idx, end_column=6)

    n_test = len(test_idx)
    last_pred_row = n_test + 1
    ws1.cell(11, 1, "CONFUSION MATRIX — DATA UJI 20% (RUMUS LIVE COUNTIFS)")
    style_hdr(ws1, 11, 1, 5, SLATE)
    ws1.merge_cells("A11:E11")
    ws1.cell(12, 1, "Aktual \\ Prediksi")
    for j, cls in enumerate(CLASS_NAMES):
        ws1.cell(12, 2 + j, cls)
    ws1.cell(12, 5, "Total Aktual")
    style_hdr(ws1, 12, 1, 5)

    for i, cls_actual in enumerate(CLASS_NAMES):
        r = 13 + i
        ws1.cell(r, 1, cls_actual).font = Font(bold=True)
        ws1.cell(r, 1).fill = blue
        ws1.cell(r, 1).border = THIN_BORDER
        for j in range(3):
            c_l = get_column_letter(2 + j)
            c = ws1.cell(
                r, 2 + j,
                f"=COUNTIFS('Prediksi Data Uji'!$B$2:$B${last_pred_row},$A{r},'Prediksi Data Uji'!$C$2:$C${last_pred_row},{c_l}$12)",
            )
            c.alignment = Alignment(horizontal="center")
            c.border = THIN_BORDER
            if i == j:
                c.fill = green
                c.font = Font(bold=True)
        tr = ws1.cell(r, 5, f"=SUM(B{r}:D{r})")
        tr.alignment = Alignment(horizontal="center")
        tr.font = Font(bold=True)
        tr.border = THIN_BORDER

    ws1.cell(16, 1, "Total Prediksi").font = Font(bold=True)
    ws1.cell(16, 1).fill = yellow
    ws1.cell(16, 1).border = THIN_BORDER
    for j in range(3):
        c_l = get_column_letter(2 + j)
        c = ws1.cell(16, 2 + j, f"=SUM({c_l}13:{c_l}15)")
        c.alignment = Alignment(horizontal="center")
        c.font = Font(bold=True)
        c.fill = yellow
        c.border = THIN_BORDER
    ca = ws1.cell(16, 5, "=SUM(B13:D15)")
    ca.alignment = Alignment(horizontal="center")
    ca.font = Font(bold=True)
    ca.fill = yellow
    ca.border = THIN_BORDER

    ws1.cell(18, 1, "METRIK EVALUASI PER KELAS (RUMUS MANUAL EXCEL)")
    style_hdr(ws1, 18, 1, 5, SLATE)
    ws1.merge_cells("A18:E18")
    for idx, h in enumerate(["Kelas", "Precision", "Recall", "F1-Score", "Support"], 1):
        ws1.cell(19, idx, h)
    style_hdr(ws1, 19, 1, 5)
    for i, cls in enumerate(CLASS_NAMES):
        r = 20 + i
        cm_r = 13 + i
        cm_col = get_column_letter(2 + i)
        ws1.cell(r, 1, cls).font = Font(bold=True)
        ws1.cell(r, 1).border = THIN_BORDER
        p_c = ws1.cell(r, 2, f"=IF({cm_col}16=0,0,{cm_col}{cm_r}/{cm_col}16)")
        r_c = ws1.cell(r, 3, f"=IF(E{cm_r}=0,0,{cm_col}{cm_r}/E{cm_r})")
        f_c = ws1.cell(r, 4, f"=IF((B{r}+C{r})=0,0,2*B{r}*C{r}/(B{r}+C{r}))")
        s_c = ws1.cell(r, 5, f"=E{cm_r}")
        for cell in (p_c, r_c, f_c):
            cell.number_format = "0.00%"
            cell.fill = green
            cell.border = THIN_BORDER
        s_c.number_format = "#,##0"
        s_c.border = THIN_BORDER

    ws1.cell(23, 1, "Akurasi Keseluruhan").font = Font(bold=True)
    ws1.cell(23, 1).fill = yellow
    ws1.cell(23, 1).border = THIN_BORDER
    ac = ws1.cell(23, 2, "=(B13+C14+D15)/E16")
    ac.number_format = "0.00%"
    ac.font = Font(bold=True)
    ac.fill = yellow
    ac.border = THIN_BORDER

    ws1.cell(24, 1, "Macro Average").font = Font(bold=True)
    ws1.cell(24, 1).border = THIN_BORDER
    for col_i in (2, 3, 4):
        col_l = get_column_letter(col_i)
        c = ws1.cell(24, col_i, f"=AVERAGE({col_l}20:{col_l}22)")
        c.number_format = "0.00%"
        c.font = Font(bold=True)
        c.border = THIN_BORDER
    ws1.cell(24, 5, "=SUM(E20:E22)").border = THIN_BORDER

    ws1.cell(27, 1, "PERBANDINGAN MODEL: 8 FITUR (UTS) VS 16 FITUR (HSV + GLCM + HOG)")
    style_hdr(ws1, 27, 1, 5, SLATE)
    ws1.merge_cells("A27:E27")
    for idx, h in enumerate(["Skenario Fitur", "5-Fold CV Unik", "5-Fold CV Foto Internet", "Hold-Out 20%", "Peningkatan Internet"], 1):
        ws1.cell(28, idx, h)
    style_hdr(ws1, 28, 1, 5)
    b8 = comp_8_vs_16["baseline_8"]
    u16 = comp_8_vs_16["upgraded_16"]
    ws1.append(["Baseline 8 Fitur (4 HSV + 4 GLCM)", b8["cv5_unique_acc"], b8["cv5_web_acc"], b8["holdout_acc"], "-"])
    ws1.append(["Upgrade 16 Fitur (4 HSV + 4 GLCM + 8 HOG)", u16["cv5_unique_acc"], u16["cv5_web_acc"], u16["holdout_acc"], "=C30-C29"])
    for rr in (29, 30):
        for cc in (2, 3, 4):
            ws1.cell(rr, cc).number_format = "0.00%"
            ws1.cell(rr, cc).border = THIN_BORDER
            if rr == 30:
                ws1.cell(rr, cc).fill = green
                ws1.cell(rr, cc).font = Font(bold=True)
        ws1.cell(rr, 1).border = THIN_BORDER
        ws1.cell(rr, 5).border = THIN_BORDER
    ws1.cell(30, 5).number_format = "+0.00%"
    ws1.cell(30, 5).fill = yellow
    ws1.cell(30, 5).font = Font(bold=True)
    for col_l, width in {"A": 42, "B": 18, "C": 22, "D": 16, "E": 20, "F": 14, "G": 14}.items():
        ws1.column_dimensions[col_l].width = width

    # Sheet 2: Perbandingan Kernel K-Fold
    ws2 = wb.create_sheet("Perbandingan Kernel K-Fold")
    ws2.append(["Kernel", "K-Fold", "Parameter C", "Gamma", "Degree", "Akurasi (Total)", "Macro F1 (Total)", "Akurasi (Unik)", "Macro F1 (Unik)"])
    style_hdr(ws2, 1, 1, 9)
    for row_i, item in enumerate(kfold_table, start=2):
        ws2.append([
            item["kernel"].upper(), f"{item['k_fold']}-Fold", item["C"], item["gamma"], item["degree"],
            item["full_accuracy"], item["full_f1"], item["unique_accuracy"], item["unique_f1"],
        ])
        for c_i in (6, 7, 8, 9):
            ws2.cell(row_i, c_i).number_format = "0.00%"
            if item["kernel"] == best_cfg["kernel"]:
                ws2.cell(row_i, c_i).fill = green
        for c_i in range(1, 10):
            ws2.cell(row_i, c_i).border = THIN_BORDER
    for ci, w in enumerate([14, 12, 14, 12, 10, 18, 18, 18, 18], 1):
        ws2.column_dimensions[get_column_letter(ci)].width = w
    ws2.freeze_panes = "A2"

    # Sheet 3: Standardisasi Z-Score (ALL 16 features with live formulas!)
    ws3 = wb.create_sheet("Standardisasi Z-Score")
    n_f = len(FEATURES_16_NAMES)
    z_headers = ["filename", "class", *(f"raw_{f}" for f in FEATURES_16_NAMES), *(f"z_{f}" for f in FEATURES_16_NAMES)]
    ws3.append(z_headers)
    style_hdr(ws3, 1, 1, len(z_headers))
    first_z, last_z = 4, 4 + len(X16) - 1
    ws3.cell(2, 1, "MEAN (mu)")
    ws3.cell(2, 2, "-")
    ws3.cell(3, 1, "STD (sigma)")
    ws3.cell(3, 2, "-")
    for j in range(n_f):
        rc = get_column_letter(3 + j)
        zc = get_column_letter(3 + n_f + j)
        ws3.cell(2, 3 + j, f"=AVERAGE({rc}{first_z}:{rc}{last_z})").number_format = "0.000000"
        ws3.cell(3, 3 + j, f"=STDEV.P({rc}{first_z}:{rc}{last_z})").number_format = "0.000000"
        ws3.cell(2, 3 + n_f + j, f"=AVERAGE({zc}{first_z}:{zc}{last_z})").number_format = "0.000000"
        ws3.cell(3, 3 + n_f + j, f"=STDEV.P({zc}{first_z}:{zc}{last_z})").number_format = "0.000000"
    for rs in (2, 3):
        for ci in range(1, len(z_headers) + 1):
            ws3.cell(rs, ci).fill = yellow
            ws3.cell(rs, ci).font = Font(bold=True)
            ws3.cell(rs, ci).border = THIN_BORDER
    for idx in range(len(X16)):
        r = first_z + idx
        vals = [str(filenames[idx]), str(labels[idx]), *[float(v) for v in X16[idx]]]
        for j in range(n_f):
            rc = get_column_letter(3 + j)
            vals.append(f"=IF({rc}$3=0,0,({rc}{r}-{rc}$2)/{rc}$3)")
        ws3.append(vals)
        for ci in range(3, len(z_headers) + 1):
            ws3.cell(r, ci).number_format = "0.000000"
            if ci >= 3 + n_f:
                ws3.cell(r, ci).fill = green
    ws3.freeze_panes = "C4"
    ws3.column_dimensions["A"].width = 30
    ws3.column_dimensions["B"].width = 10

    # Sheet 4: Prediksi Data Uji
    ws4 = wb.create_sheet("Prediksi Data Uji")
    ws4.append(["filename", "kelas_aktual", "prediksi_svm", "status", "prob_patin", "prob_gabus", "prob_lele"])
    style_hdr(ws4, 1, 1, 7)
    for idx_i, orig_idx in enumerate(test_idx):
        r = idx_i + 2
        actual = str(labels[orig_idx])
        pred = str(test_preds[idx_i])
        probs = test_probs[idx_i]
        ws4.append([
            str(filenames[orig_idx]), actual, pred, f'=IF(B{r}=C{r},"Benar","Salah")',
            float(probs[0]), float(probs[1]), float(probs[2]),
        ])
        ws4.cell(r, 4).fill = green if actual == pred else red
        ws4.cell(r, 4).alignment = Alignment(horizontal="center")
        for ci in (5, 6, 7):
            ws4.cell(r, ci).number_format = "0.00%"
        for ci in range(1, 8):
            ws4.cell(r, ci).border = THIN_BORDER
    sr = len(test_idx) + 3
    ws4.cell(sr, 1, "Akurasi Data Uji (Rumus Excel)").font = Font(bold=True)
    ws4.cell(sr, 2, f'=COUNTIF(D2:D{last_pred_row},"Benar")/COUNTA(D2:D{last_pred_row})')
    ws4.cell(sr, 2).number_format = "0.00%"
    ws4.cell(sr, 2).font = Font(bold=True)
    ws4.cell(sr, 2).fill = yellow
    for ci, w in enumerate([34, 15, 15, 12, 13, 13, 13], 1):
        ws4.column_dimensions[get_column_letter(ci)].width = w
    ws4.freeze_panes = "A2"

    # Sheet 5: Simulasi Kernel RBF SVM (all 16 features, live SUMXMY2 & EXP)
    ws5 = wb.create_sheet("Simulasi Kernel RBF SVM")
    ws5.cell(1, 1, "SIMULASI MANUAL KERNEL RBF SVM — 16 FITUR (RUMUS LIVE EXCEL)")
    style_hdr(ws5, 1, 1, 18, NAVY)
    ws5.merge_cells("A1:R1")
    ws5.cell(3, 1, "Parameter Gamma (γ)").font = Font(bold=True)
    ws5.cell(3, 2, float(best_cfg["gamma"])).fill = yellow
    ws5.cell(3, 2).border = THIN_BORDER

    Xs_all = final_model.scaler_.transform(X16)
    sample_indices = [int(np.where(labels == cls)[0][0]) for cls in CLASS_NAMES]
    ws5.cell(5, 1, "1. Vektor 16 Fitur Terstandardisasi (Z-Score) — 3 Sampel Kelas")
    style_hdr(ws5, 5, 1, 18, SLATE)
    ws5.merge_cells("A5:R5")
    ws5.cell(6, 1, "Sampel")
    ws5.cell(6, 2, "Kelas")
    for j, fn in enumerate(FEATURES_16_NAMES):
        ws5.cell(6, 3 + j, f"z_{fn}")
    style_hdr(ws5, 6, 1, 18)
    for si, oidx in enumerate(sample_indices):
        r = 7 + si
        ws5.cell(r, 1, f"X{si+1} ({filenames[oidx]})").border = THIN_BORDER
        ws5.cell(r, 2, str(labels[oidx])).border = THIN_BORDER
        for j in range(16):
            c = ws5.cell(r, 3 + j, float(Xs_all[oidx, j]))
            c.number_format = "0.000000"
            c.fill = yellow
            c.border = THIN_BORDER

    ws5.cell(11, 1, "2. Matriks Jarak Kuadrat ||Xi - Xj||^2 (Rumus SUMXMY2 pada 16 Fitur)")
    style_hdr(ws5, 11, 1, 4, SLATE)
    ws5.merge_cells("A11:D11")
    ws5.cell(12, 1, "Xi \\ Xj")
    for j, cls in enumerate(CLASS_NAMES):
        ws5.cell(12, 2 + j, f"X{j+1} ({cls})")
    style_hdr(ws5, 12, 1, 4)
    for i, cls in enumerate(CLASS_NAMES):
        r = 13 + i
        si = 7 + i
        ws5.cell(r, 1, f"X{i+1} ({cls})").font = Font(bold=True)
        ws5.cell(r, 1).fill = blue
        ws5.cell(r, 1).border = THIN_BORDER
        for j in range(3):
            sj = 7 + j
            c = ws5.cell(r, 2 + j, f"=SUMXMY2($C${si}:$R${si},$C${sj}:$R${sj})")
            c.number_format = "0.000000"
            c.border = THIN_BORDER

    ws5.cell(17, 1, "3. Matriks Kernel RBF: K(Xi, Xj) = EXP(-γ * ||Xi - Xj||^2)")
    style_hdr(ws5, 17, 1, 4, SLATE)
    ws5.merge_cells("A17:D17")
    ws5.cell(18, 1, "Xi \\ Xj")
    for j, cls in enumerate(CLASS_NAMES):
        ws5.cell(18, 2 + j, f"X{j+1} ({cls})")
    style_hdr(ws5, 18, 1, 4)
    for i, cls in enumerate(CLASS_NAMES):
        r = 19 + i
        dr = 13 + i
        ws5.cell(r, 1, f"X{i+1} ({cls})").font = Font(bold=True)
        ws5.cell(r, 1).fill = blue
        ws5.cell(r, 1).border = THIN_BORDER
        for j in range(3):
            cl = get_column_letter(2 + j)
            c = ws5.cell(r, 2 + j, f"=EXP(-$B$3*{cl}{dr})")
            c.number_format = "0.000000"
            c.fill = green
            c.border = THIN_BORDER

    ws5.column_dimensions["A"].width = 30
    ws5.column_dimensions["B"].width = 14
    for ci in range(3, 19):
        ws5.column_dimensions[get_column_letter(ci)].width = 13

    try:
        wb.calculation.fullCalcOnLoad = True
        wb.calculation.forceFullCalc = True
    except Exception:
        pass
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        wb.save(out_path)
    except PermissionError:
        alt = out_path.with_name(out_path.stem + "_baru.xlsx")
        wb.save(alt)


def train_and_evaluate():
    print("=" * 70)
    print("PELATIHAN & EVALUASI SVM OPTIMAL 16 FITUR (4 HSV + 4 GLCM + 8 HOG)")
    print("=" * 70)

    filenames, labels, is_orig, X8, X16 = extract_all_dataset_features()
    uniq_idx = deduplicate_indices(labels, X8)
    X8_u, X16_u, y_u = X8[uniq_idx], X16[uniq_idx], labels[uniq_idx]
    web_mask_u = ~is_orig[uniq_idx]

    print(f"Dataset total : {len(X16)} foto " + ", ".join(f"{c}={int(np.sum(labels == c))}" for c in CLASS_NAMES))
    print(f"Dataset unik  : {len(X16_u)} foto (Redmi={int(np.sum(~web_mask_u))}, Internet={int(np.sum(web_mask_u))})")

    print("\n[1/5] Grid Search 16 Fitur (Linear, Polynomial, RBF)...")
    _, best_per_kernel, best_cfg = run_grid_search_16(X16, labels, X16_u, y_u, web_mask_u)
    for kname, cfg in best_per_kernel.items():
        print(
            f"  Best {kname.upper():6s} (C={cfg['C']}, gamma={cfg['gamma']}, deg={cfg['degree']}): "
            f"5-Fold Unik={cfg['cv5_unique_acc']*100:.2f}% | Internet OOF={cfg['cv5_web_acc']*100:.1f}% | Full={cfg['cv5_full_acc']*100:.2f}%"
        )
    print(f"\n  >>> MODEL TERBAIK (16 FITUR): SVM {best_cfg['kernel'].upper()} (C={best_cfg['C']}, gamma={best_cfg['gamma']})")

    # Baseline 8-feature reference on identical splits
    m8_u, oof8_u = evaluate_kfold(X8_u, y_u, k=5, kernel="rbf", C=10.0, gamma=0.125)
    web8_acc = float(np.mean(oof8_u[web_mask_u] == y_u[web_mask_u])) if np.any(web_mask_u) else 1.0
    tr_idx, te_idx = stratified_train_test_split(labels, test_size=0.2, seed=42)
    clf8_ho = MultiClassSVM(C=10.0, kernel="rbf", gamma=0.125, seed=42).fit(X8[tr_idx], labels[tr_idx], class_order=CLASS_NAMES)
    acc8_ho = float(np.mean(clf8_ho.predict(X8[te_idx]) == labels[te_idx]))

    print("\n[2/5] Evaluasi K-Fold Cross Validation (3-Fold, 4-Fold, 5-Fold)...")
    kfold_table = []
    best_cv5_uniq_metrics = None
    for kname in ("linear", "poly", "rbf"):
        cfg = best_per_kernel[kname]
        for kf in (3, 4, 5):
            m_full, _ = evaluate_kfold(X16, labels, k=kf, kernel=cfg["kernel"], C=cfg["C"], gamma=cfg["gamma"], degree=cfg["degree"])
            m_uniq, _ = evaluate_kfold(X16_u, y_u, k=kf, kernel=cfg["kernel"], C=cfg["C"], gamma=cfg["gamma"], degree=cfg["degree"])
            if kname == best_cfg["kernel"] and kf == 5:
                best_cv5_uniq_metrics = m_uniq
            kfold_table.append(
                {
                    "kernel": kname, "k_fold": kf, "C": cfg["C"], "gamma": cfg["gamma"], "degree": cfg["degree"],
                    "full_accuracy": m_full["accuracy"], "full_f1": m_full["macro_f1"],
                    "unique_accuracy": m_uniq["accuracy"], "unique_f1": m_uniq["macro_f1"],
                }
            )
            print(f"  {kname.upper():6s} {kf}-Fold | Full: {m_full['accuracy']*100:6.2f}% | Unik: {m_uniq['accuracy']*100:6.2f}%")

    print("\n[3/5] Evaluasi Hold-Out 80/20 (Stratified)...")
    holdout_clf = MultiClassSVM(
        C=best_cfg["C"], kernel=best_cfg["kernel"], gamma=best_cfg["gamma"], degree=best_cfg["degree"], seed=42
    ).fit(X16[tr_idx], labels[tr_idx], class_order=CLASS_NAMES)
    te_preds = holdout_clf.predict(X16[te_idx])
    te_probs = holdout_clf.predict_proba(X16[te_idx])
    test_metrics = compute_classification_metrics(labels[te_idx], te_preds, CLASS_NAMES)

    tr_u, te_u = stratified_train_test_split(y_u, test_size=0.2, seed=42)
    holdout_u = MultiClassSVM(
        C=best_cfg["C"], kernel=best_cfg["kernel"], gamma=best_cfg["gamma"], degree=best_cfg["degree"], seed=42
    ).fit(X16_u[tr_u], y_u[tr_u], class_order=CLASS_NAMES)
    uniq_test_metrics = compute_classification_metrics(y_u[te_u], holdout_u.predict(X16_u[te_u]), CLASS_NAMES)

    comp_8_vs_16 = {
        "baseline_8": {
            "cv5_unique_acc": m8_u["accuracy"],
            "cv5_web_acc": web8_acc,
            "holdout_acc": acc8_ho,
        },
        "upgraded_16": {
            "cv5_unique_acc": best_cfg["cv5_unique_acc"],
            "cv5_web_acc": best_cfg["cv5_web_acc"],
            "holdout_acc": test_metrics["accuracy"],
        },
    }

    print(f"  Hold-Out 80/20 (Full {len(X16)} -> {len(te_idx)} uji): Akurasi = {test_metrics['accuracy']*100:.2f}%, Macro F1 = {test_metrics['macro_f1']*100:.2f}%")
    print(f"  Hold-Out 80/20 (Unik {len(X16_u)} -> {len(te_u)} uji): Akurasi = {uniq_test_metrics['accuracy']*100:.2f}%, Macro F1 = {uniq_test_metrics['macro_f1']*100:.2f}%")
    print(f"  PERBANDINGAN 8 vs 16 FITUR (Foto Internet OOF): {web8_acc*100:.1f}% -> {best_cfg['cv5_web_acc']*100:.1f}%")

    print("\n[4/5] Melatih Model Final 16 Fitur pada Seluruh 201 Foto...")
    final_model = MultiClassSVM(
        C=best_cfg["C"], kernel=best_cfg["kernel"], gamma=best_cfg["gamma"], degree=best_cfg["degree"], seed=42
    ).fit(X16, labels, class_order=CLASS_NAMES)
    final_model.metadata_ = {
        "feature_version": "hsv_glcm_hog_16",
        "num_features": len(FEATURES_16_NAMES),
        "feature_names": list(FEATURES_16_NAMES),
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_total": int(len(X16)),
        "dataset_unique": int(len(X16_u)),
        "class_counts": {c: int(np.sum(labels == c)) for c in CLASS_NAMES},
        "holdout_accuracy": test_metrics["accuracy"],
        "holdout_unique_accuracy": uniq_test_metrics["accuracy"],
        "cv5_full_accuracy": best_cfg["cv5_full_acc"],
        "cv5_unique_accuracy": best_cfg["cv5_unique_acc"],
        "cv5_web_accuracy": best_cfg["cv5_web_acc"],
        "support_vectors": final_model.total_support_vectors(),
    }
    final_model.save_json(MODEL_PATH)
    print(f"  Model tersimpan: {MODEL_PATH} (16 fitur, SV={final_model.total_support_vectors()})")

    print("\n[5/5] Membuat Grafik & Laporan Evaluasi Excel (Rumus Live)...")
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    save_confusion_matrix_plot(
        test_metrics["confusion_matrix"], test_metrics["accuracy"],
        best_cv5_uniq_metrics["confusion_matrix"], best_cv5_uniq_metrics["accuracy"],
        EVAL_DIR / "confusion_matrix.png",
    )
    save_kernel_comparison_plot(kfold_table, comp_8_vs_16, EVAL_DIR / "perbandingan_kernel_kfold.png")
    save_feature_scatter_plot(X16, labels, EVAL_DIR / "distribusi_fitur_ikan.png")
    build_evaluation_excel(
        filenames, labels, X16, te_idx, te_preds, te_probs,
        kfold_table, comp_8_vs_16, best_cfg, final_model, len(X16_u), EVAL_EXCEL_PATH,
    )

    summary = {
        "feature_version": "hsv_glcm_hog_16",
        "num_features": len(FEATURES_16_NAMES),
        "best_config": best_cfg,
        "best_per_kernel": best_per_kernel,
        "comparison_8_vs_16": comp_8_vs_16,
        "kfold_comparison": kfold_table,
        "holdout_full_metrics": test_metrics,
        "holdout_unique_metrics": uniq_test_metrics,
        "cv5_unique_metrics": best_cv5_uniq_metrics,
        "model_path": str(MODEL_PATH),
    }
    with open(EVAL_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"  Excel 16 Fitur  : {FEAT16_EXCEL_PATH}")
    print(f"  Laporan Evaluasi: {EVAL_EXCEL_PATH}")
    print(f"  Grafik Evaluasi : {EVAL_DIR}")
    print("\nSELESAI!")
    return summary


if __name__ == "__main__":
    train_and_evaluate()
