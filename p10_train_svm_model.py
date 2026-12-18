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
from openpyxl.chart import BarChart, Reference, ScatterChart, Series
from openpyxl.chart.series import SeriesLabel
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from p07_fish_features import (
    CLASS_NAMES,
    FEATURES_16_NAMES,
    SUPPORTED_EXTENSIONS,
    extract_16_features_from_bgr_mask,
    extract_features_from_bgr_mask,
    load_image_and_mask,
)
from p09_svm_core import (
    MultiClassSVM,
    compute_classification_metrics,
    stratified_kfold_splits,
    stratified_train_test_split,
)

from p11_build_manual_calculation_excel import (
    MANUAL_EXCEL_PATH,
    build_manual_calculation_excel,
)

PROJECT_DIR = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_DIR / "dataset_sam_compressed"
OUTPUT_DIR = PROJECT_DIR / "hasil"
FEAT16_CSV_PATH = OUTPUT_DIR / "fitur_16_hsv_glcm_hog.csv"
FEAT16_EXCEL_PATH = OUTPUT_DIR / "fitur_16_hsv_glcm_hog_v2.xlsx"
MODEL_DIR = PROJECT_DIR / "models"
MODEL_PATH = MODEL_DIR / "svm_fish_model.json"
EVAL_DIR = OUTPUT_DIR / "evaluasi_svm"
EVAL_EXCEL_PATH = EVAL_DIR / "laporan_evaluasi_svm_v2.xlsx"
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
                    "sumber": "Redmi C67" if r["is_original_redmi"] else "Sampel Variasi",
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
            "Primer" if r["is_original_redmi"] else "Variasi",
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

    # Sheet 2: Ringkasan per Kelas + Grafik Asli Excel (live COUNTIF & AVERAGEIF)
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

    # Grafik asli Excel 1: Jumlah Foto per Kelas (terikat ke rumus COUNTIF)
    cats_cls = Reference(ws2, min_col=1, min_row=2, max_row=4)
    ch1 = BarChart()
    ch1.type = "col"
    ch1.style = 10
    ch1.title = "Jumlah Sampel per Kelas (Rumus COUNTIF)"
    ch1.y_axis.title = "Jumlah Citra"
    ch1.x_axis.title = "Kelas"
    ch1.width = 13
    ch1.height = 9
    ch1.add_data(Reference(ws2, min_col=2, min_row=1, max_row=4), titles_from_data=True)
    ch1.set_categories(cats_cls)
    ch1.legend = None
    ws2.add_chart(ch1, "A8")

    # Grafik asli Excel 2: Rata-rata 4 Fitur Warna HSV per Kelas (terikat ke rumus AVERAGEIF)
    ch2 = BarChart()
    ch2.type = "col"
    ch2.grouping = "clustered"
    ch2.style = 11
    ch2.title = "Rata-Rata 4 Fitur Warna HSV per Kelas (Rumus AVERAGEIF)"
    ch2.y_axis.title = "Nilai Rata-Rata"
    ch2.x_axis.title = "Kelas"
    ch2.width = 17
    ch2.height = 9
    ch2.add_data(Reference(ws2, min_col=3, max_col=6, min_row=1, max_row=4), titles_from_data=True)
    ch2.set_categories(cats_cls)
    ws2.add_chart(ch2, "E8")

    # Grafik asli Excel 3: Profil Rata-rata 8 Bin Bentuk HOG per Kelas (terikat ke rumus AVERAGEIF)
    ch3 = BarChart()
    ch3.type = "col"
    ch3.grouping = "clustered"
    ch3.style = 12
    ch3.title = "Profil Rata-Rata 8 Bin Bentuk HOG per Kelas (Rumus AVERAGEIF)"
    ch3.y_axis.title = "Nilai Normalisasi L2"
    ch3.x_axis.title = "Orientasi HOG (hog_0 s.d. hog_7)"
    ch3.width = 18
    ch3.height = 9
    ch3.add_data(
        Reference(ws2, min_col=11, max_col=18, min_row=2, max_row=4),
        from_rows=True,
        titles_from_data=False,
    )
    for s_i, cls_n in enumerate(CLASS_NAMES):
        ch3.series[s_i].title = SeriesLabel(v=cls_n.capitalize())
    ch3.set_categories(Reference(ws2, min_col=11, max_col=18, min_row=1, max_row=1))
    ws2.add_chart(ch3, "A27")

    # Grafik asli Excel 4: Scatter Sebaran Fitur Warna (Mean H vs Std V) dari 'Data 16 Fitur'
    sc = ScatterChart()
    sc.style = 13
    sc.title = "Sebaran Fitur Warna HSV: Mean H vs Std V (201 Citra)"
    sc.x_axis.title = "Mean Hue (H)"
    sc.y_axis.title = "Std Value (V)"
    sc.width = 17
    sc.height = 9
    # Karena records sudah terurut berdasarkan class, ambil rentang baris tiap kelas secara langsung
    cls_list = [r["class"] for r in records]
    for cls_n in CLASS_NAMES:
        idxs = [i + 2 for i, c in enumerate(cls_list) if c == cls_n]
        if idxs:
            r0, r1 = min(idxs), max(idxs)
            xvals = Reference(ws1, min_col=4, min_row=r0, max_row=r1)  # mean_h
            yvals = Reference(ws1, min_col=7, min_row=r0, max_row=r1)  # std_v
            ser = Series(yvals, xvals, title=cls_n.capitalize())
            ser.graphicalProperties.line.noFill = True
            ser.marker.symbol = "circle"
            ser.marker.size = 6
            sc.series.append(ser)
    ws2.add_chart(sc, "E27")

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
    filenames, labels, is_orig, X16, uniq_idx,
    test_idx, test_preds_16, test_preds_8, test_probs,
    oof_uniq_map, oof_full_map, oof8_uniq,
    kfold_table, best_cfg, final_model, out_path,
):
    wb = Workbook()
    green = PatternFill("solid", fgColor=LIGHT_GREEN)
    yellow = PatternFill("solid", fgColor=PALE_YELLOW)
    blue = PatternFill("solid", fgColor=LIGHT_BLUE)
    red = PatternFill("solid", fgColor=LIGHT_RED)

    n_full = len(X16)
    n_uniq = len(uniq_idx)
    n_test = len(test_idx)
    last_pred_row = n_test + 1
    last_oof_u_row = n_uniq + 1
    last_oof_f_row = n_full + 1

    # ==================== SHEET 1: RINGKASAN & DIAGRAM EVALUASI (100% RUMUS EXCEL) ====================
    ws1 = wb.active
    ws1.title = "Ringkasan Evaluasi"
    ws1.cell(1, 1, "LAPORAN & DIAGRAM EVALUASI SVM 16 FITUR — 100% PERHITUNGAN RUMUS EXCEL")
    style_hdr(ws1, 1, 1, 7, NAVY)
    ws1.merge_cells("A1:G1")
    ws1.row_dimensions[1].height = 26

    info_rows = [
        ("Model Terbaik", f"SVM One-vs-One (Kernel: {best_cfg['kernel'].upper()})"),
        ("Hyperparameter", f"C = {best_cfg['C']}, gamma = {best_cfg['gamma']}, degree = {best_cfg['degree']}"),
        ("Total Support Vectors", final_model.total_support_vectors()),
        ("Representasi Fitur", "16 Fitur (4 Warna HSV + 4 Tekstur GLCM 4-Arah + 8 Bentuk HOG) — Tanpa PCA/LDA"),
        ("Dataset Total / Unik", f"{n_full} citra total ({n_uniq} citra unik)"),
        ("Tanggal Pelatihan", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    ]
    for idx, (k, v) in enumerate(info_rows, start=3):
        ws1.cell(idx, 1, k).font = Font(bold=True)
        ws1.cell(idx, 1).fill = blue
        ws1.cell(idx, 1).border = THIN_BORDER
        ws1.cell(idx, 2, v).border = THIN_BORDER
        ws1.merge_cells(start_row=idx, start_column=2, end_row=idx, end_column=5)

    # --- BLOK 1: CONFUSION MATRIX & METRIK 5-FOLD CV UNIK (EVALUASI UTAMA, 169 CITRA) ---
    # Kolom di 'OOF K-Fold Unik': B=kelas_aktual, L=pred_rbf_5f (kolom ke-12)
    ws1.cell(10, 1, "1. CONFUSION MATRIX — 5-FOLD CV DATASET UNIK (RUMUS LIVE COUNTIFS)")
    style_hdr(ws1, 10, 1, 5, SLATE)
    ws1.merge_cells("A10:E10")
    ws1.cell(11, 1, "Aktual \\ Prediksi")
    for j, cls in enumerate(CLASS_NAMES):
        ws1.cell(11, 2 + j, cls)
    ws1.cell(11, 5, "Total Aktual")
    style_hdr(ws1, 11, 1, 5)

    for i, cls_actual in enumerate(CLASS_NAMES):
        r = 12 + i
        ws1.cell(r, 1, cls_actual).font = Font(bold=True)
        ws1.cell(r, 1).fill = blue
        ws1.cell(r, 1).border = THIN_BORDER
        for j in range(3):
            c_l = get_column_letter(2 + j)
            c = ws1.cell(
                r, 2 + j,
                f"=COUNTIFS('OOF K-Fold Unik'!$B$2:$B${last_oof_u_row},$A{r},'OOF K-Fold Unik'!$V$2:$V${last_oof_u_row},{c_l}$11)",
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

    ws1.cell(15, 1, "Total Prediksi").font = Font(bold=True)
    ws1.cell(15, 1).fill = yellow
    ws1.cell(15, 1).border = THIN_BORDER
    for j in range(3):
        c_l = get_column_letter(2 + j)
        c = ws1.cell(15, 2 + j, f"=SUM({c_l}12:{c_l}14)")
        c.alignment = Alignment(horizontal="center")
        c.font = Font(bold=True)
        c.fill = yellow
        c.border = THIN_BORDER
    ca_u = ws1.cell(15, 5, "=SUM(B12:D14)")
    ca_u.alignment = Alignment(horizontal="center")
    ca_u.font = Font(bold=True)
    ca_u.fill = yellow
    ca_u.border = THIN_BORDER

    ws1.cell(17, 1, "2. METRIK PER KELAS — 5-FOLD CV UNIK (RUMUS MANUAL EXCEL)")
    style_hdr(ws1, 17, 1, 5, SLATE)
    ws1.merge_cells("A17:E17")
    for idx, h in enumerate(["Kelas", "Precision", "Recall", "F1-Score", "Support"], 1):
        ws1.cell(18, idx, h)
    style_hdr(ws1, 18, 1, 5)
    for i, cls in enumerate(CLASS_NAMES):
        r = 19 + i
        cm_r = 12 + i
        cm_col = get_column_letter(2 + i)
        ws1.cell(r, 1, cls).font = Font(bold=True)
        ws1.cell(r, 1).border = THIN_BORDER
        p_c = ws1.cell(r, 2, f"=IF({cm_col}15=0,0,{cm_col}{cm_r}/{cm_col}15)")
        r_c = ws1.cell(r, 3, f"=IF(E{cm_r}=0,0,{cm_col}{cm_r}/E{cm_r})")
        f_c = ws1.cell(r, 4, f"=IF((B{r}+C{r})=0,0,2*B{r}*C{r}/(B{r}+C{r}))")
        s_c = ws1.cell(r, 5, f"=E{cm_r}")
        for cell in (p_c, r_c, f_c):
            cell.number_format = "0.00%"
            cell.fill = green
            cell.border = THIN_BORDER
        s_c.number_format = "#,##0"
        s_c.border = THIN_BORDER

    ws1.cell(22, 1, "Akurasi 5-Fold CV Unik").font = Font(bold=True)
    ws1.cell(22, 1).fill = yellow
    ws1.cell(22, 1).border = THIN_BORDER
    ac_u = ws1.cell(22, 2, "=(B12+C13+D14)/E15")
    ac_u.number_format = "0.00%"
    ac_u.font = Font(bold=True)
    ac_u.fill = yellow
    ac_u.border = THIN_BORDER

    ws1.cell(23, 1, "Macro Average (Unik)").font = Font(bold=True)
    ws1.cell(23, 1).border = THIN_BORDER
    for col_i in (2, 3, 4):
        col_l = get_column_letter(col_i)
        c = ws1.cell(23, col_i, f"=AVERAGE({col_l}19:{col_l}21)")
        c.number_format = "0.00%"
        c.font = Font(bold=True)
        c.border = THIN_BORDER
    ws1.cell(23, 5, "=SUM(E19:E21)").border = THIN_BORDER

    # --- BLOK 2: CONFUSION MATRIX & METRIK HOLD-OUT 80/20 (40 CITRA UJI) ---
    ws1.cell(25, 1, "3. CONFUSION MATRIX — HOLD-OUT TEST 20% (RUMUS LIVE COUNTIFS)")
    style_hdr(ws1, 25, 1, 5, SLATE)
    ws1.merge_cells("A25:E25")
    ws1.cell(26, 1, "Aktual \\ Prediksi")
    for j, cls in enumerate(CLASS_NAMES):
        ws1.cell(26, 2 + j, cls)
    ws1.cell(26, 5, "Total Aktual")
    style_hdr(ws1, 26, 1, 5)

    for i, cls_actual in enumerate(CLASS_NAMES):
        r = 27 + i
        ws1.cell(r, 1, cls_actual).font = Font(bold=True)
        ws1.cell(r, 1).fill = blue
        ws1.cell(r, 1).border = THIN_BORDER
        for j in range(3):
            c_l = get_column_letter(2 + j)
            c = ws1.cell(
                r, 2 + j,
                f"=COUNTIFS('Prediksi Data Uji'!$B$2:$B${last_pred_row},$A{r},'Prediksi Data Uji'!$C$2:$C${last_pred_row},{c_l}$26)",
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

    ws1.cell(30, 1, "Total Prediksi").font = Font(bold=True)
    ws1.cell(30, 1).fill = yellow
    ws1.cell(30, 1).border = THIN_BORDER
    for j in range(3):
        c_l = get_column_letter(2 + j)
        c = ws1.cell(30, 2 + j, f"=SUM({c_l}27:{c_l}29)")
        c.alignment = Alignment(horizontal="center")
        c.font = Font(bold=True)
        c.fill = yellow
        c.border = THIN_BORDER
    ca_h = ws1.cell(30, 5, "=SUM(B27:D29)")
    ca_h.alignment = Alignment(horizontal="center")
    ca_h.font = Font(bold=True)
    ca_h.fill = yellow
    ca_h.border = THIN_BORDER

    ws1.cell(32, 1, "Akurasi Hold-Out 20%").font = Font(bold=True)
    ws1.cell(32, 1).fill = yellow
    ws1.cell(32, 1).border = THIN_BORDER
    ac_h = ws1.cell(32, 2, "=(B27+C28+D29)/E30")
    ac_h.number_format = "0.00%"
    ac_h.font = Font(bold=True)
    ac_h.fill = yellow
    ac_h.border = THIN_BORDER

    # --- BLOK 3: PERBANDINGAN 8 FITUR VS 16 FITUR (100% RUMUS EXCEL DARI SHEET OOF & PREDIKSI) ---
    ws1.cell(35, 1, "4. PERBANDINGAN AKURASI: 8 FITUR (UTS) VS 16 FITUR (+8 HOG) — RUMUS LIVE")
    style_hdr(ws1, 35, 1, 5, SLATE)
    ws1.merge_cells("A35:E35")
    for idx, h in enumerate(["Skema Pengujian", "8 Fitur (HSV + GLCM)", "16 Fitur (+8 HOG)", "Selisih Peningkatan"], 1):
        ws1.cell(36, idx, h)
    style_hdr(ws1, 36, 1, 4)

    comp_rows = [
        (
            "5-Fold CV (Dataset Unik)",
            f"=COUNTIF('OOF K-Fold Unik'!$E$2:$E${last_oof_u_row},\"Benar\")/COUNTA('OOF K-Fold Unik'!$E$2:$E${last_oof_u_row})",
            f"=COUNTIF('OOF K-Fold Unik'!$W$2:$W${last_oof_u_row},\"Benar\")/COUNTA('OOF K-Fold Unik'!$W$2:$W${last_oof_u_row})",
        ),
        (
            "5-Fold CV (Sampel Variasi)",
            f"=COUNTIFS('OOF K-Fold Unik'!$C$2:$C${last_oof_u_row},\"Variasi\",'OOF K-Fold Unik'!$E$2:$E${last_oof_u_row},\"Benar\")/COUNTIF('OOF K-Fold Unik'!$C$2:$C${last_oof_u_row},\"Variasi\")",
            f"=COUNTIFS('OOF K-Fold Unik'!$C$2:$C${last_oof_u_row},\"Variasi\",'OOF K-Fold Unik'!$W$2:$W${last_oof_u_row},\"Benar\")/COUNTIF('OOF K-Fold Unik'!$C$2:$C${last_oof_u_row},\"Variasi\")",
        ),
        (
            "Hold-Out Test 80/20",
            f"=COUNTIF('Prediksi Data Uji'!$F$2:$F${last_pred_row},\"Benar\")/COUNTA('Prediksi Data Uji'!$F$2:$F${last_pred_row})",
            f"=COUNTIF('Prediksi Data Uji'!$D$2:$D${last_pred_row},\"Benar\")/COUNTA('Prediksi Data Uji'!$D$2:$D${last_pred_row})",
        ),
    ]
    for idx_c, (sc_name, f8, f16) in enumerate(comp_rows, start=37):
        ws1.cell(idx_c, 1, sc_name).font = Font(bold=True)
        ws1.cell(idx_c, 1).border = THIN_BORDER
        c8 = ws1.cell(idx_c, 2, f8)
        c16 = ws1.cell(idx_c, 3, f16)
        cdiff = ws1.cell(idx_c, 4, f"=C{idx_c}-B{idx_c}")
        c8.number_format = "0.00%"
        c8.border = THIN_BORDER
        c16.number_format = "0.00%"
        c16.fill = green
        c16.font = Font(bold=True)
        c16.border = THIN_BORDER
        cdiff.number_format = "+0.00%"
        cdiff.fill = yellow
        cdiff.font = Font(bold=True)
        cdiff.border = THIN_BORDER

    for col_l, width in {"A": 34, "B": 22, "C": 22, "D": 22, "E": 16, "F": 4, "G": 14}.items():
        ws1.column_dimensions[col_l].width = width

    # --- GRAFIK ASLI EXCEL DI SHEET 1 (LANGSUNG TERIKAT KE SEL RUMUS!) ---
    # Grafik 1: Precision, Recall, F1 per Kelas (5-Fold CV Unik)
    ch_met = BarChart()
    ch_met.type = "col"
    ch_met.grouping = "clustered"
    ch_met.style = 10
    ch_met.title = "Metrik per Kelas — 5-Fold CV Unik (Rumus Excel)"
    ch_met.y_axis.title = "Persentase"
    ch_met.x_axis.title = "Kelas Ikan"
    ch_met.width = 18
    ch_met.height = 10
    ch_met.add_data(Reference(ws1, min_col=2, max_col=4, min_row=18, max_row=21), titles_from_data=True)
    ch_met.set_categories(Reference(ws1, min_col=1, min_row=19, max_row=21))
    ws1.add_chart(ch_met, "G3")

    # Grafik 2: Peningkatan Akurasi 8 Fitur vs 16 Fitur (+HOG)
    ch_comp = BarChart()
    ch_comp.type = "col"
    ch_comp.grouping = "clustered"
    ch_comp.style = 11
    ch_comp.title = "Perbandingan Akurasi: 8 Fitur (UTS) vs 16 Fitur (+8 HOG)"
    ch_comp.y_axis.title = "Akurasi"
    ch_comp.x_axis.title = "Skema Evaluasi"
    ch_comp.width = 18
    ch_comp.height = 10
    ch_comp.add_data(Reference(ws1, min_col=2, max_col=3, min_row=36, max_row=39), titles_from_data=True)
    ch_comp.set_categories(Reference(ws1, min_col=1, min_row=37, max_row=39))
    ws1.add_chart(ch_comp, "G22")

    # Grafik 3: Distribusi Confusion Matrix 5-Fold CV Unik
    ch_cm = BarChart()
    ch_cm.type = "col"
    ch_cm.grouping = "stacked"
    ch_cm.overlap = 100
    ch_cm.style = 12
    ch_cm.title = "Confusion Matrix 5-Fold CV Unik (Rumus COUNTIFS)"
    ch_cm.y_axis.title = "Jumlah Sampel"
    ch_cm.x_axis.title = "Kelas Aktual"
    ch_cm.width = 18
    ch_cm.height = 9
    ch_cm.add_data(Reference(ws1, min_col=2, max_col=4, min_row=11, max_row=14), titles_from_data=True)
    ch_cm.set_categories(Reference(ws1, min_col=1, min_row=12, max_row=14))
    ws1.add_chart(ch_cm, "G41")

    # ==================== SHEET 2: PERBANDINGAN KERNEL K-FOLD (100% RUMUS + GRAFIK EXCEL) ====================
    ws2 = wb.create_sheet("Perbandingan Kernel K-Fold")
    ws2.append([
        "Kernel", "K-Fold", "Parameter C", "Gamma", "Degree",
        "Benar (Unik)", "Akurasi (Unik)", "Benar (Total)", "Akurasi (Total)",
    ])
    style_hdr(ws2, 1, 1, 9)

    # Mapping kolom status 'Benar'/'Salah' di sheet 'OOF K-Fold Unik' & 'OOF K-Fold Total'
    # Urutan 9 eksperimen di kfold_table: (linear 3,4,5), (poly 3,4,5), (rbf 3,4,5)
    # Di OOF K-Fold Unik: kolom status eksperimen ke-idx (0..8) berada di kolom 7 + idx*2 (G, I, K, M, O, Q, S, U -> tunggu: D/E adalah baseline_8, lalu F/G .. V/W)
    for idx_k, item in enumerate(kfold_table):
        row_i = idx_k + 2
        st_col_u = get_column_letter(7 + idx_k * 2)  # G, I, K, M, O, Q, S, U, W -> tunggu: kita pastikan tepat di bawah!
        st_col_f = get_column_letter(5 + idx_k * 2)  # E, G, I, K, M, O, Q, S, U di sheet Total
        ws2.cell(row_i, 1, item["kernel"].upper()).font = Font(bold=(item["kernel"] == best_cfg["kernel"]))
        ws2.cell(row_i, 2, f"{item['k_fold']}-Fold")
        ws2.cell(row_i, 3, item["C"])
        ws2.cell(row_i, 4, item["gamma"])
        ws2.cell(row_i, 5, item["degree"])
        c_bu = ws2.cell(row_i, 6, f"=COUNTIF('OOF K-Fold Unik'!${st_col_u}$2:${st_col_u}${last_oof_u_row},\"Benar\")")
        c_au = ws2.cell(row_i, 7, f"=F{row_i}/COUNTA('OOF K-Fold Unik'!${st_col_u}$2:${st_col_u}${last_oof_u_row})")
        c_bf = ws2.cell(row_i, 8, f"=COUNTIF('OOF K-Fold Total'!${st_col_f}$2:${st_col_f}${last_oof_f_row},\"Benar\")")
        c_af = ws2.cell(row_i, 9, f"=H{row_i}/COUNTA('OOF K-Fold Total'!${st_col_f}$2:${st_col_f}${last_oof_f_row})")
        c_bu.number_format = "#,##0"
        c_bf.number_format = "#,##0"
        c_au.number_format = "0.00%"
        c_af.number_format = "0.00%"
        for c_i in range(1, 10):
            ws2.cell(row_i, c_i).border = THIN_BORDER
            if item["kernel"] == best_cfg["kernel"] and c_i in (1, 6, 7, 8, 9):
                ws2.cell(row_i, c_i).fill = green

    # Tabel Ringkas Matriks K-Fold x Kernel (dengan rumus referensi sel) sebagai sumber Grafik Excel
    ws2.cell(13, 1, "TABEL MATRIKS AKURASI DATASET UNIK (SUMBER GRAFIK EXCEL)")
    style_hdr(ws2, 13, 1, 4, SLATE)
    ws2.merge_cells("A13:D13")
    for ci, h in enumerate(["Lipatan K-Fold", "SVM Linear", "SVM Polynomial", "SVM RBF"], 1):
        ws2.cell(14, ci, h)
    style_hdr(ws2, 14, 1, 4)
    for f_i, fold_lbl in enumerate(["3-Fold", "4-Fold", "5-Fold"]):
        r = 15 + f_i
        ws2.cell(r, 1, fold_lbl).font = Font(bold=True)
        ws2.cell(r, 1).border = THIN_BORDER
        # Baris linear=2+f_i, poly=5+f_i, rbf=8+f_i pada kolom G (Akurasi Unik)
        for k_j, src_r in enumerate([2 + f_i, 5 + f_i, 8 + f_i], start=2):
            c = ws2.cell(r, k_j, f"=G{src_r}")
            c.number_format = "0.00%"
            c.border = THIN_BORDER
            if k_j == 4:
                c.fill = green
                c.font = Font(bold=True)

    ch_kf = BarChart()
    ch_kf.type = "col"
    ch_kf.grouping = "clustered"
    ch_kf.style = 10
    ch_kf.title = "Perbandingan Akurasi Kernel SVM pada 3, 4, dan 5-Fold CV (Dataset Unik)"
    ch_kf.y_axis.title = "Akurasi"
    ch_kf.x_axis.title = "Skema K-Fold"
    ch_kf.width = 20
    ch_kf.height = 11
    ch_kf.add_data(Reference(ws2, min_col=2, max_col=4, min_row=14, max_row=17), titles_from_data=True)
    ch_kf.set_categories(Reference(ws2, min_col=1, min_row=15, max_row=17))
    ws2.add_chart(ch_kf, "F13")

    for ci, w in enumerate([16, 12, 13, 12, 10, 14, 16, 14, 16], 1):
        ws2.column_dimensions[get_column_letter(ci)].width = w
    ws2.freeze_panes = "A2"

    # ==================== SHEET 3: OOF K-FOLD UNIK (SUMBER RUMUS UTAMA, 169 BARIS) ====================
    # Layout Kolom:
    # A: filename | B: kelas_aktual | C: kategori
    # D: pred_8fitur | E: status_8fitur
    # Lalu 9 pasangan (pred, status) sesuai urutan kfold_table:
    #   idx 0 (lin 3f): F, G
    #   idx 1 (lin 4f): H, I
    #   idx 2 (lin 5f): J, K
    #   idx 3 (poly 3f): L, M
    #   idx 4 (poly 4f): N, O
    #   idx 5 (poly 5f): P, Q
    #   idx 6 (rbf 3f): R, S
    #   idx 7 (rbf 4f): T, U  <-- HATI-HATI! rbf 5f ada di idx 8 -> kolom V (pred) dan W (status)!
    ws_oof_u = wb.create_sheet("OOF K-Fold Unik")
    oof_u_headers = ["filename", "kelas_aktual", "kategori", "pred_8fitur_5f", "status_8fitur_5f"]
    for item in kfold_table:
        tag = f"{item['kernel']}_{item['k_fold']}f"
        oof_u_headers.extend([f"pred_{tag}", f"status_{tag}"])
    ws_oof_u.append(oof_u_headers)
    style_hdr(ws_oof_u, 1, 1, len(oof_u_headers))

    for i_u, orig_i in enumerate(uniq_idx):
        r = i_u + 2
        kat = "Primer" if bool(is_orig[orig_i]) else "Variasi"
        p8 = str(oof8_uniq[i_u])
        row_vals = [
            str(filenames[orig_i]),
            str(labels[orig_i]),
            kat,
            p8,
            f'=IF(B{r}=D{r},"Benar","Salah")',
        ]
        for idx_k, item in enumerate(kfold_table):
            pred_col_letter = get_column_letter(6 + idx_k * 2)
            pk = str(oof_uniq_map[(item["kernel"], item["k_fold"])][i_u])
            row_vals.extend([pk, f'=IF(B{r}={pred_col_letter}{r},"Benar","Salah")'])
        ws_oof_u.append(row_vals)
        # Highlight status 8-fitur (E) dan status RBF 5-Fold (W = kolom 23)
        ws_oof_u.cell(r, 5).fill = green if p8 == str(labels[orig_i]) else red
        p_rbf5 = str(oof_uniq_map[("rbf", 5)][i_u])
        ws_oof_u.cell(r, 23).fill = green if p_rbf5 == str(labels[orig_i]) else red
    ws_oof_u.freeze_panes = "D2"
    ws_oof_u.column_dimensions["A"].width = 30
    ws_oof_u.column_dimensions["B"].width = 13
    ws_oof_u.column_dimensions["C"].width = 11

    # ==================== SHEET 4: OOF K-FOLD TOTAL (201 BARIS) ====================
    ws_oof_f = wb.create_sheet("OOF K-Fold Total")
    oof_f_headers = ["filename", "kelas_aktual", "kategori"]
    for item in kfold_table:
        tag = f"{item['kernel']}_{item['k_fold']}f"
        oof_f_headers.extend([f"pred_{tag}", f"status_{tag}"])
    ws_oof_f.append(oof_f_headers)
    style_hdr(ws_oof_f, 1, 1, len(oof_f_headers))
    for i_f in range(n_full):
        r = i_f + 2
        kat = "Primer" if bool(is_orig[i_f]) else "Variasi"
        row_vals = [str(filenames[i_f]), str(labels[i_f]), kat]
        for idx_k, item in enumerate(kfold_table):
            pred_col_letter = get_column_letter(4 + idx_k * 2)
            pk = str(oof_full_map[(item["kernel"], item["k_fold"])][i_f])
            row_vals.extend([pk, f'=IF(B{r}={pred_col_letter}{r},"Benar","Salah")'])
        ws_oof_f.append(row_vals)
    ws_oof_f.freeze_panes = "D2"
    ws_oof_f.column_dimensions["A"].width = 30

    # ==================== SHEET 5: PREDIKSI DATA UJI HOLD-OUT 20% ====================
    ws4 = wb.create_sheet("Prediksi Data Uji")
    ws4.append([
        "filename", "kelas_aktual", "prediksi_16fitur", "status_16fitur",
        "prediksi_8fitur", "status_8fitur", "prob_patin", "prob_gabus", "prob_lele",
    ])
    style_hdr(ws4, 1, 1, 9)
    for idx_i, orig_idx in enumerate(test_idx):
        r = idx_i + 2
        actual = str(labels[orig_idx])
        pred16 = str(test_preds_16[idx_i])
        pred8 = str(test_preds_8[idx_i])
        probs = test_probs[idx_i]
        ws4.append([
            str(filenames[orig_idx]), actual,
            pred16, f'=IF(B{r}=C{r},"Benar","Salah")',
            pred8, f'=IF(B{r}=E{r},"Benar","Salah")',
            float(probs[0]), float(probs[1]), float(probs[2]),
        ])
        ws4.cell(r, 4).fill = green if actual == pred16 else red
        ws4.cell(r, 6).fill = green if actual == pred8 else red
        ws4.cell(r, 4).alignment = Alignment(horizontal="center")
        ws4.cell(r, 6).alignment = Alignment(horizontal="center")
        for ci in (7, 8, 9):
            ws4.cell(r, ci).number_format = "0.00%"
        for ci in range(1, 10):
            ws4.cell(r, ci).border = THIN_BORDER
    sr = n_test + 3
    ws4.cell(sr, 1, "Akurasi Hold-Out 16 Fitur (Rumus)").font = Font(bold=True)
    ws4.cell(sr, 2, f'=COUNTIF(D2:D{last_pred_row},"Benar")/COUNTA(D2:D{last_pred_row})')
    ws4.cell(sr, 2).number_format = "0.00%"
    ws4.cell(sr, 2).font = Font(bold=True)
    ws4.cell(sr, 2).fill = green
    ws4.cell(sr + 1, 1, "Akurasi Hold-Out 8 Fitur (Rumus)").font = Font(bold=True)
    ws4.cell(sr + 1, 2, f'=COUNTIF(F2:F{last_pred_row},"Benar")/COUNTA(F2:F{last_pred_row})')
    ws4.cell(sr + 1, 2).number_format = "0.00%"
    ws4.cell(sr + 1, 2).font = Font(bold=True)
    ws4.cell(sr + 1, 2).fill = yellow
    for ci, w in enumerate([32, 14, 16, 14, 16, 14, 13, 13, 13], 1):
        ws4.column_dimensions[get_column_letter(ci)].width = w
    ws4.freeze_panes = "A2"

    # ==================== SHEET 6: STANDARDISASI Z-SCORE (201 x 16 RUMUS LIVE) ====================
    ws3 = wb.create_sheet("Standardisasi Z-Score")
    n_f = len(FEATURES_16_NAMES)
    z_headers = ["filename", "class", *(f"raw_{f}" for f in FEATURES_16_NAMES), *(f"z_{f}" for f in FEATURES_16_NAMES)]
    ws3.append(z_headers)
    style_hdr(ws3, 1, 1, len(z_headers))
    first_z, last_z = 4, 4 + n_full - 1
    ws3.cell(2, 1, "MEAN (mu)")
    ws3.cell(2, 2, "-")
    ws3.cell(3, 1, "STD (sigma)")
    ws3.cell(3, 2, "-")
    for j in range(n_f):
        rc = get_column_letter(3 + j)
        zc = get_column_letter(3 + n_f + j)
        ws3.cell(2, 3 + j, f"=AVERAGE({rc}{first_z}:{rc}{last_z})").number_format = "0.000000"
        ws3.cell(3, 3 + j, f"=STDEVP({rc}{first_z}:{rc}{last_z})").number_format = "0.000000"
        ws3.cell(2, 3 + n_f + j, f"=AVERAGE({zc}{first_z}:{zc}{last_z})").number_format = "0.000000"
        ws3.cell(3, 3 + n_f + j, f"=STDEVP({zc}{first_z}:{zc}{last_z})").number_format = "0.000000"
    for rs in (2, 3):
        for ci in range(1, len(z_headers) + 1):
            ws3.cell(rs, ci).fill = yellow
            ws3.cell(rs, ci).font = Font(bold=True)
            ws3.cell(rs, ci).border = THIN_BORDER
    for idx in range(n_full):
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

    # ==================== SHEET 7: SIMULASI PERHITUNGAN PENUH SVM RBF (100% RUMUS EXCEL) ====================
    ws5 = wb.create_sheet("Simulasi Kernel RBF SVM")
    ws5.cell(1, 1, "SIMULASI MANUAL LENGKAP KERNEL RBF & FUNGSI KEPUTUSAN SVM — 100% RUMUS EXCEL")
    style_hdr(ws5, 1, 1, 18, NAVY)
    ws5.merge_cells("A1:R1")
    ws5.cell(3, 1, "Parameter Gamma (γ)").font = Font(bold=True)
    ws5.cell(3, 2, float(best_cfg["gamma"])).fill = yellow
    ws5.cell(3, 2).border = THIN_BORDER

    sample_indices = [int(np.where(labels == cls)[0][0]) for cls in CLASS_NAMES]
    ws5.cell(5, 1, "1. Vektor 16 Fitur Terstandardisasi (Diambil Langsung dengan Rumus dari Sheet 'Standardisasi Z-Score')")
    style_hdr(ws5, 5, 1, 18, SLATE)
    ws5.merge_cells("A5:R5")
    ws5.cell(6, 1, "Sampel")
    ws5.cell(6, 2, "Kelas")
    for j, fn in enumerate(FEATURES_16_NAMES):
        ws5.cell(6, 3 + j, f"z_{fn}")
    style_hdr(ws5, 6, 1, 18)
    for si, oidx in enumerate(sample_indices):
        r = 7 + si
        z_row = first_z + oidx
        ws5.cell(r, 1, f"X{si+1} ({filenames[oidx]})").border = THIN_BORDER
        ws5.cell(r, 2, f"='Standardisasi Z-Score'!B{z_row}").border = THIN_BORDER
        for j in range(16):
            z_col = get_column_letter(3 + n_f + j)
            c = ws5.cell(r, 3 + j, f"='Standardisasi Z-Score'!{z_col}{z_row}")
            c.number_format = "0.000000"
            c.fill = yellow
            c.border = THIN_BORDER

    ws5.cell(11, 1, "2. Matriks Jarak Euclidean Kuadrat ||Xi - Xj||^2 (Rumus SUMXMY2)")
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

    # Bagian 4, 5, 6: Perhitungan Penuh Fungsi Keputusan f(x) untuk KETIGA Pasangan OvO pada Sampel Uji X3 (Lele)
    # Perbaikan bug sebelumnya: kolom S(19)=||SV-X3||^2, T(20)=K(SV,X3), U(21)=alpha*y*K tepat sejajar header sv_hdrs!
    pair_specs = [
        ("patin__vs__gabus", "patin", "gabus", "4"),
        ("patin__vs__lele", "patin", "lele", "5"),
        ("gabus__vs__lele", "gabus", "lele", "6"),
    ]
    pair_score_cells = {}
    cur_r = 24
    for pkey, cls_a, cls_b, sec_no in pair_specs:
        bin_clf = final_model.models_[pkey]
        sv_mat = bin_clf.support_vectors_
        dual_c = bin_clf.dual_coef_
        n_sv = len(dual_c)

        ws5.cell(
            cur_r, 1,
            f"{sec_no}. Simulasi Fungsi Keputusan Biner OvO ({cls_a.capitalize()} [+1] vs {cls_b.capitalize()} [-1], {n_sv} SV) pada Sampel Uji X3 (Lele)",
        )
        style_hdr(ws5, cur_r, 1, 21, SLATE)
        ws5.merge_cells(start_row=cur_r, start_column=1, end_row=cur_r, end_column=21)

        info_r = cur_r + 1
        hdr_r = cur_r + 2
        sv_first = cur_r + 3
        sv_last = sv_first + n_sv - 1

        ws5.cell(info_r, 1, "Bias (b)").font = Font(bold=True)
        ws5.cell(info_r, 2, float(bin_clf.b_)).fill = yellow
        ws5.cell(info_r, 2).number_format = "0.000000"
        ws5.cell(info_r, 2).border = THIN_BORDER

        ws5.cell(info_r, 3, "Platt A").font = Font(bold=True)
        ws5.cell(info_r, 4, float(bin_clf.platt_a_)).fill = yellow
        ws5.cell(info_r, 4).number_format = "0.000000"
        ws5.cell(info_r, 4).border = THIN_BORDER

        ws5.cell(info_r, 5, "Platt B").font = Font(bold=True)
        ws5.cell(info_r, 6, float(bin_clf.platt_b_)).fill = yellow
        ws5.cell(info_r, 6).number_format = "0.000000"
        ws5.cell(info_r, 6).border = THIN_BORDER

        ws5.cell(info_r, 7, "Skor f(X3) = SUM + b").font = Font(bold=True)
        c_fx = ws5.cell(info_r, 8, f"=SUM(U{sv_first}:U{sv_last})+B{info_r}")
        c_fx.font = Font(bold=True)
        c_fx.fill = green
        c_fx.number_format = "0.000000"
        c_fx.border = THIN_BORDER
        pair_score_cells[pkey] = f"H{info_r}"

        ws5.cell(info_r, 9, "Pemenang").font = Font(bold=True)
        c_dec = ws5.cell(info_r, 10, f'=IF(H{info_r}>=0,"{cls_a}","{cls_b}")')
        c_dec.font = Font(bold=True)
        c_dec.fill = green
        c_dec.alignment = Alignment(horizontal="center")
        c_dec.border = THIN_BORDER

        ws5.cell(info_r, 11, f"Platt P({cls_a})").font = Font(bold=True)
        c_pl = ws5.cell(info_r, 12, f"=1/(1+EXP(MAX(-30,MIN(30,D{info_r}*H{info_r}+F{info_r}))))")
        c_pl.font = Font(bold=True)
        c_pl.fill = green
        c_pl.number_format = "0.000000"
        c_pl.border = THIN_BORDER

        sv_hdrs = [
            "SV #", "alpha_i * y_i",
            *(f"sv_z_{fn}" for fn in FEATURES_16_NAMES),
            "||SV_i - X3||^2", "K(SV_i, X3)", "alpha_i*y_i*K",
        ]
        for ci, h in enumerate(sv_hdrs, 1):
            ws5.cell(hdr_r, ci, h)
        style_hdr(ws5, hdr_r, 1, len(sv_hdrs))

        for i_sv in range(n_sv):
            r = sv_first + i_sv
            ws5.cell(r, 1, f"SV-{i_sv + 1}").border = THIN_BORDER
            c_dc = ws5.cell(r, 2, float(dual_c[i_sv]))
            c_dc.number_format = "0.000000"
            c_dc.border = THIN_BORDER
            for j in range(16):
                c_sv = ws5.cell(r, 3 + j, float(sv_mat[i_sv, j]))
                c_sv.number_format = "0.000000"
                c_sv.border = THIN_BORDER
            # Kolom S (19): jarak kuadrat ke X3 (baris 9), Kolom T (20): Kernel RBF, Kolom U (21): kontribusi
            c_d2 = ws5.cell(r, 19, f"=SUMXMY2(C{r}:R{r},$C$9:$R$9)")
            c_kr = ws5.cell(r, 20, f"=EXP(-$B$3*S{r})")
            c_ct = ws5.cell(r, 21, f"=B{r}*T{r}")
            for cell in (c_d2, c_kr, c_ct):
                cell.number_format = "0.000000"
                cell.border = THIN_BORDER
            c_ct.fill = green

        cur_r = sv_last + 2

    # Bagian 7: Rekap Voting One-vs-One & Prediksi Akhir Sampel X3
    ws5.cell(cur_r, 1, "7. Rekap Voting One-vs-One 3 Kelas & Keputusan Akhir Sampel Uji X3 (Rumus Live)")
    style_hdr(ws5, cur_r, 1, 7, NAVY)
    ws5.merge_cells(start_row=cur_r, start_column=1, end_row=cur_r, end_column=7)
    vhdr_r = cur_r + 1
    for ci, h in enumerate(["Kelas", "Suara Voting", "Margin Tie-Breaker", "Skor Akhir OvO", "Aktual X3", "Prediksi Akhir", "Status"], 1):
        ws5.cell(vhdr_r, ci, h)
    style_hdr(ws5, vhdr_r, 1, 7, SLATE)

    f_pg = pair_score_cells["patin__vs__gabus"]
    f_pl = pair_score_cells["patin__vs__lele"]
    f_gl = pair_score_cells["gabus__vs__lele"]
    v_r0 = vhdr_r + 1
    for idx_v, (cls, fv, fm) in enumerate([
        ("patin", f"=IF({f_pg}>=0,1,0)+IF({f_pl}>=0,1,0)", f"={f_pg}+{f_pl}"),
        ("gabus", f"=IF({f_pg}<0,1,0)+IF({f_gl}>=0,1,0)", f"=-{f_pg}+{f_gl}"),
        ("lele",  f"=IF({f_pl}<0,1,0)+IF({f_gl}<0,1,0)",  f"=-{f_pl}-{f_gl}"),
    ]):
        rr = v_r0 + idx_v
        ws5.cell(rr, 1, cls).font = Font(bold=True)
        ws5.cell(rr, 1).fill = blue
        ws5.cell(rr, 2, fv).alignment = Alignment(horizontal="center")
        ws5.cell(rr, 3, fm).number_format = "0.000000"
        ws5.cell(rr, 4, f"=B{rr}+0.0001*TANH(C{rr})").number_format = "0.000000"
        for ci in range(1, 5):
            ws5.cell(rr, ci).border = THIN_BORDER

    ws5.cell(v_r0, 5, "=B9").alignment = Alignment(horizontal="center")
    ws5.cell(v_r0, 5).fill = yellow
    ws5.cell(v_r0, 5).font = Font(bold=True)
    ws5.cell(v_r0, 6, f"=INDEX(A{v_r0}:A{v_r0+2},MATCH(MAX(D{v_r0}:D{v_r0+2}),D{v_r0}:D{v_r0+2},0))").alignment = Alignment(horizontal="center")
    ws5.cell(v_r0, 6).fill = green
    ws5.cell(v_r0, 6).font = Font(bold=True)
    ws5.cell(v_r0, 7, f'=IF(F{v_r0}=E{v_r0},"BENAR","SALAH")').alignment = Alignment(horizontal="center")
    ws5.cell(v_r0, 7).fill = green
    ws5.cell(v_r0, 7).font = Font(bold=True)
    for cm in (5, 6, 7):
        ws5.merge_cells(start_row=v_r0, start_column=cm, end_row=v_r0 + 2, end_column=cm)
        for rr in range(v_r0, v_r0 + 3):
            ws5.cell(rr, cm).border = THIN_BORDER

    ws5.column_dimensions["A"].width = 28
    ws5.column_dimensions["B"].width = 15
    for ci in range(3, 22):
        ws5.column_dimensions[get_column_letter(ci)].width = 14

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
    te_preds_8 = clf8_ho.predict(X8[te_idx])
    acc8_ho = float(np.mean(te_preds_8 == labels[te_idx]))

    print("\n[2/5] Evaluasi K-Fold Cross Validation (3-Fold, 4-Fold, 5-Fold)...")
    kfold_table = []
    oof_uniq_map = {}
    oof_full_map = {}
    best_cv5_uniq_metrics = None
    for kname in ("linear", "poly", "rbf"):
        cfg = best_per_kernel[kname]
        for kf in (3, 4, 5):
            m_full, oof_f = evaluate_kfold(X16, labels, k=kf, kernel=cfg["kernel"], C=cfg["C"], gamma=cfg["gamma"], degree=cfg["degree"])
            m_uniq, oof_u = evaluate_kfold(X16_u, y_u, k=kf, kernel=cfg["kernel"], C=cfg["C"], gamma=cfg["gamma"], degree=cfg["degree"])
            oof_uniq_map[(kname, kf)] = oof_u
            oof_full_map[(kname, kf)] = oof_f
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
        filenames, labels, is_orig, X16, uniq_idx,
        te_idx, te_preds, te_preds_8, te_probs,
        oof_uniq_map, oof_full_map, oof8_u,
        kfold_table, best_cfg, final_model, EVAL_EXCEL_PATH,
    )
    manual_res = build_manual_calculation_excel(
        filenames, labels, X16, final_model, out_path=MANUAL_EXCEL_PATH,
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

    print(f"  Excel 16 Fitur   : {FEAT16_EXCEL_PATH}")
    print(f"  Excel Manual SVM : {manual_res['path']} (sampel: {manual_res['sample_filename']})")
    print(f"  Laporan Evaluasi : {EVAL_EXCEL_PATH}")
    print(f"  Grafik Evaluasi  : {EVAL_DIR}")
    print("\nSELESAI!")
    return summary


if __name__ == "__main__":
    train_and_evaluate()
