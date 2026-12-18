# Aplikasi desktop klasifikasi citra ikan air tawar berbasis SVM (16 fitur)

from collections import deque
import csv
import ctypes
from datetime import datetime
from pathlib import Path
import time
import tkinter as tk
import tkinter.font as tkfont
from tkinter import filedialog, messagebox, ttk
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

from p07_fish_features import (
    CLASS_NAMES,
    extract_16_features_from_bgr_mask,
    extract_features_from_bgr_mask,
    resize_longest_side,
    segment_fish_smart,
)
from p09_svm_core import MultiClassSVM

# Aktifkan rendering HiDPI Windows agar tipografi tampil tajam
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "svm_fish_model.json"
CAPTURE_DIR = PROJECT_DIR / "hasil" / "tangkapan_kamera"
FONTS_DIR = PROJECT_DIR / "assets" / "fonts"


def _register_custom_fonts():
    # Daftarkan berkas font lokal (.ttf/.otf) ke sesi Windows GDI saat aplikasi dibuka
    if not FONTS_DIR.exists():
        return
    try:
        gdi32 = ctypes.windll.gdi32
        for fp in sorted(FONTS_DIR.iterdir()):
            if fp.suffix.lower() in {".ttf", ".otf"}:
                gdi32.AddFontResourceExW(str(fp), 0x10, 0)
    except Exception:
        pass


_register_custom_fonts()

# Palet Minimalis Editorial Putih-Hitam (terinspirasi lembar spesifikasi arsitektural)
BG_PAGE = "#FFFFFF"
BG_STAGE = "#F2F2EE"
BG_CELL_ALT = "#F8F8F6"
BG_HOVER = "#EAEAE4"

INK = "#111111"
INK_HOVER = "#27272A"
TEXT_BODY = "#27272A"
TEXT_MUTED = "#71717A"
BORDER_STRONG = "#18181B"
BORDER_LIGHT = "#D4D4D0"

DANGER_BG = "#DC2626"
DANGER_HOVER = "#B91C1C"

# Default sebelum resolusi dinamis di Tk
FONT_DISPLAY = "Alte Haas Grotesk"
FONT_SANS = "General Sans"
FONT_MONO = "General Sans"

FISH_INFO = {
    "patin": {
        "display": "Ikan Patin",
        "latin": "Pangasius hypophthalmus",
        "taxonomy": "Ikan Air Tawar  ·  Famili Pangasiidae",
        "accent": "#1D4ED8",
        "bgr": (216, 78, 29),
        "description": (
            "Ikan air tawar konsumsi bertubuh agak pipih memanjang tanpa sisik dengan kepala "
            "relatif kecil, mulut terletak agak di bawah, dan ekor bercagak dua yang simetris."
        ),
        "distinction": (
            "Pembeda dari Gabus & Lele: memiliki kontras warna paling mencolok antara punggung "
            "kelabu kebiruan dan perut putih keperakan yang cerah (Mean V & Std V tertinggi), "
            "permukaan kulit paling mulus seragam (korelasi GLCM ~0,95), serta profil tubuh tengah lebih lebar."
        ),
    },
    "gabus": {
        "display": "Ikan Gabus",
        "latin": "Channa striata",
        "taxonomy": "Ikan Air Tawar  ·  Famili Channidae",
        "accent": "#D97706",
        "bgr": (6, 119, 217),
        "description": (
            "Ikan predator air tawar bertubuh silindris memanjang dengan kepala agak pipih "
            "menyerupai kepala ular (snakehead), bersisik besar kasar, dan sirip ekor membulat."
        ),
        "distinction": (
            "Pembeda dari Patin & Lele: kulitnya bersisik kasar dengan pola bercak gelap menyerupai "
            "belang/batik di sepanjang sisi tubuh sehingga menghasilkan kejenuhan warna tertinggi "
            "(Mean S ~52,5) dan nilai korelasi tekstur paling rendah (~0,74)."
        ),
    },
    "lele": {
        "display": "Ikan Lele",
        "latin": "Clarias gariepinus",
        "taxonomy": "Ikan Air Tawar  ·  Famili Clariidae",
        "accent": "#047857",
        "bgr": (87, 120, 4),
        "description": (
            "Ikan air tawar nokturnal berkulit licin berlendir tanpa sisik dengan kepala pipih "
            "bertulang keras, tubuh memanjang, dan empat pasang kumis peraba (barbel) di sekitar mulut."
        ),
        "distinction": (
            "Pembeda dari Patin & Gabus: warna kulit kelabu gelap hingga kehitaman yang merata tanpa "
            "perut perak maupun corak sisik (nilai Mean Hue tertinggi ~95,9), serta sirip punggung "
            "dan sirip dubur memanjang hampir menyatu hingga pangkal ekor."
        ),
    },
}

CORE_METRICS = [
    ("mean_h", "Mean Hue (H)", "{:.2f}"),
    ("mean_s", "Mean Saturation (S)", "{:.2f}"),
    ("mean_v", "Mean Value (V)", "{:.2f}"),
    ("std_v", "Std Value (V)", "{:.2f}"),
    ("glcm_contrast", "GLCM Contrast", "{:.4f}"),
    ("glcm_dissimilarity", "GLCM Dissimilarity", "{:.4f}"),
    ("glcm_homogeneity", "GLCM Homogeneity", "{:.4f}"),
    ("glcm_correlation", "GLCM Correlation", "{:.4f}"),
]


def short_name(text, max_len=36):
    return text if len(text) <= max_len else text[: max_len - 3] + "..."


class CleanButton(tk.Button):
    # Tombol kotak tegas bergaya editorial (hitam solid atau putih bergaris tepi 1px)
    def __init__(self, master, text, command, variant="outline", padx=14, pady=6, font_size=8):
        self._apply_palette(variant)
        super().__init__(
            master,
            text=text,
            command=command,
            bg=self._bg,
            fg=self._fg,
            activebackground=self._hover,
            activeforeground=self._fg,
            relief=tk.FLAT,
            bd=0,
            highlightthickness=1,
            highlightbackground=self._bd,
            highlightcolor=self._bd,
            cursor="hand2",
            font=(FONT_DISPLAY, font_size, "bold"),
            padx=padx,
            pady=pady,
        )
        self.bind("<Enter>", lambda _e: self._on_hover(True))
        self.bind("<Leave>", lambda _e: self._on_hover(False))

    def _apply_palette(self, variant):
        if variant == "primary":
            self._bg, self._hover, self._fg, self._bd = INK, INK_HOVER, "#FFFFFF", INK
        elif variant == "danger":
            self._bg, self._hover, self._fg, self._bd = DANGER_BG, DANGER_HOVER, "#FFFFFF", DANGER_BG
        else:
            self._bg, self._hover, self._fg, self._bd = BG_PAGE, BG_HOVER, INK, BORDER_STRONG

    def set_variant(self, variant, text=None):
        self._apply_palette(variant)
        cfg = {
            "bg": self._bg,
            "fg": self._fg,
            "activebackground": self._hover,
            "activeforeground": self._fg,
            "highlightbackground": self._bd,
        }
        if text is not None:
            cfg["text"] = text
        self.config(**cfg)

    def _on_hover(self, hovering):
        if str(self["state"]) == tk.DISABLED:
            return
        self.config(bg=self._hover if hovering else self._bg)


class FishDetectorApp:
    def __init__(self, root):
        global FONT_DISPLAY, FONT_SANS, FONT_MONO
        self.root = root
        self.root.title("Klasifikasi Citra Ikan — SVM")
        self.root.configure(bg=BG_PAGE)
        self.root.geometry("1320x800")
        self.root.minsize(1100, 700)

        # Resolusi otomatis font Alte Haas Grotesk & General Sans yang tersedia
        avail = set(tkfont.families(self.root))
        FONT_DISPLAY = "Alte Haas Grotesk" if "Alte Haas Grotesk" in avail else "Segoe UI"
        FONT_SANS = "General Sans" if "General Sans" in avail else FONT_DISPLAY
        FONT_MONO = "General Sans Medium" if "General Sans Medium" in avail else FONT_SANS

        bold_ttf = FONTS_DIR / "AlteHaasGroteskBold.ttf"
        self._pil_badge_font = (
            ImageFont.truetype(str(bold_ttf), 15) if bold_ttf.exists() else ImageFont.load_default()
        )

        self._configure_ttk_styles()

        self.model = None
        self.feature_version = "hsv_glcm_hog_16"
        self.cap = None
        self.camera_running = False
        self.camera_index_var = tk.IntVar(value=0)

        self.current_raw_bgr = None
        self.current_alpha_mask = None
        self.current_annotated_bgr = None
        self.current_source_name = "Belum ada citra"
        self.prob_history = deque(maxlen=5)
        self.detection_log = []
        self.last_fps_time = time.time()
        self.frame_counter = 0

        self.display_photo = None
        self.img_transform = (0, 0, 1.0, 1.0)
        self.roi_start = None
        self.roi_rect_id = None

        self._load_or_train_model()
        self._build_ui()
        self._update_header_specs()
        self._draw_welcome_canvas()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _configure_ttk_styles(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "Clean.TCombobox",
            fieldbackground=BG_PAGE,
            background=BG_PAGE,
            foreground=INK,
            bordercolor=BORDER_STRONG,
            arrowcolor=INK,
            lightcolor=BG_PAGE,
            darkcolor=BG_PAGE,
            padding=4,
        )
        style.map(
            "Clean.TCombobox",
            fieldbackground=[("readonly", BG_PAGE)],
            foreground=[("readonly", INK)],
        )

    def _load_or_train_model(self):
        if not MODEL_PATH.exists():
            import p10_train_svm_model

            train_svm_model.train_and_evaluate()
        self.model = MultiClassSVM.load_json(MODEL_PATH)
        meta = self.model.metadata_ or {}
        self.feature_version = meta.get("feature_version", "baseline_8")

    def _build_ui(self):
        # ==================== HEADER EDITORIAL (Tanpa Nama Ikan di Kiri Atas) ====================
        header = tk.Frame(self.root, bg=BG_PAGE, padx=26, pady=14)
        header.pack(fill=tk.X, side=tk.TOP)

        # Kiri: Kotak Monogram Tegas + Judul Utama Serif Bersih
        brand = tk.Frame(header, bg=BG_PAGE)
        brand.pack(side=tk.LEFT)

        mark = tk.Label(
            brand,
            text="SVM",
            font=(FONT_DISPLAY, 10, "bold"),
            fg="#FFFFFF",
            bg=INK,
            padx=9,
            pady=4,
        )
        mark.pack(side=tk.LEFT, padx=(0, 12))

        tk.Label(
            brand,
            text="Klasifikasi Citra Ikan",
            font=(FONT_DISPLAY, 18, "bold"),
            fg=INK,
            bg=BG_PAGE,
        ).pack(side=tk.LEFT)

        # Kanan: Kolom Spesifikasi Ringkas ala Datasheet Kettal
        specs = tk.Frame(header, bg=BG_PAGE)
        specs.pack(side=tk.RIGHT)

        self.lbl_spec_algo = self._make_header_spec(specs, "Algoritma", "SVM Kernel RBF")
        self.lbl_spec_feat = self._make_header_spec(specs, "Ekstraksi", "16 Fitur (HSV · GLCM · HOG)")
        self.lbl_spec_cv = self._make_header_spec(specs, "Validasi 5-Fold", "98,82%", last=True)

        tk.Frame(self.root, bg=BORDER_STRONG, height=1).pack(fill=tk.X)

        # ==================== WORKSPACE 2 KOLOM ====================
        body = tk.Frame(self.root, bg=BG_PAGE, padx=26, pady=18)
        body.pack(fill=tk.BOTH, expand=True)
        body.grid_columnconfigure(0, weight=13, minsize=640)
        body.grid_columnconfigure(1, weight=9, minsize=430)
        body.grid_rowconfigure(0, weight=1)

        # -------------------- KOLOM KIRI: PANGGUNG CITRA & TOMBOL BERSIH --------------------
        left = tk.Frame(body, bg=BG_PAGE)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 20))

        stage_frame = tk.Frame(
            left, bg=BG_PAGE, highlightthickness=1, highlightbackground=BORDER_STRONG
        )
        stage_frame.pack(fill=tk.BOTH, expand=True)

        # Baris info sumber citra
        stage_top = tk.Frame(stage_frame, bg=BG_PAGE, padx=14, pady=8)
        stage_top.pack(fill=tk.X)
        self.lbl_source = tk.Label(
            stage_top,
            text="SUMBER CITRA  —  Belum ada input",
            font=(FONT_SANS, 8, "bold"),
            fg=TEXT_BODY,
            bg=BG_PAGE,
            anchor="w",
        )
        self.lbl_source.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.lbl_status = tk.Label(
            stage_top,
            text="Segmentasi Otomatis Aktif",
            font=(FONT_MONO, 8),
            fg=TEXT_MUTED,
            bg=BG_PAGE,
            anchor="e",
        )
        self.lbl_status.pack(side=tk.RIGHT)

        tk.Frame(stage_frame, bg=BORDER_LIGHT, height=1).pack(fill=tk.X)

        self.canvas = tk.Canvas(
            stage_frame,
            bg=BG_STAGE,
            highlightthickness=0,
            cursor="crosshair",
        )
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=14, pady=14)
        self.canvas.bind("<ButtonPress-1>", self._on_roi_press)
        self.canvas.bind("<B1-Motion>", self._on_roi_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_roi_release)
        self.canvas.bind("<Configure>", self._on_canvas_resize)

        # Baris kontrol bawah yang rapi & ringkas (1 baris, tanpa mode/checkbox berlebih)
        ctrl = tk.Frame(left, bg=BG_PAGE)
        ctrl.pack(fill=tk.X, pady=(12, 0))

        CleanButton(
            ctrl, "UPLOAD CITRA", self.upload_image, variant="primary", padx=18, pady=7
        ).pack(side=tk.LEFT, padx=(0, 8))

        self.btn_camera = CleanButton(
            ctrl, "MULAI KAMERA", self.toggle_camera, variant="outline", padx=14, pady=7
        )
        self.btn_camera.pack(side=tk.LEFT, padx=(0, 8))

        CleanButton(
            ctrl, "TANGKAP FRAME", self.capture_frame, variant="outline", padx=14, pady=7
        ).pack(side=tk.LEFT, padx=(0, 14))

        tk.Label(
            ctrl, text="Kamera:", font=(FONT_SANS, 8), fg=TEXT_MUTED, bg=BG_PAGE
        ).pack(side=tk.LEFT, padx=(0, 5))

        cam_box = ttk.Combobox(
            ctrl,
            textvariable=self.camera_index_var,
            values=[0, 1, 2],
            width=3,
            state="readonly",
            style="Clean.TCombobox",
            font=(FONT_MONO, 8),
        )
        cam_box.pack(side=tk.LEFT)

        CleanButton(
            ctrl, "SIMPAN HASIL", self.save_snapshot, variant="outline", padx=14, pady=7
        ).pack(side=tk.RIGHT)

        # -------------------- KOLOM KANAN: LEMBAR SPESIFIKASI & DESKRIPSI IKAN --------------------
        right = tk.Frame(
            body, bg=BG_PAGE, highlightthickness=1, highlightbackground=BORDER_STRONG
        )
        right.grid(row=0, column=1, sticky="nsew")

        # 1. Header Berwarna Dinamis (ala Standard Equipment)
        self.pred_banner = tk.Frame(right, bg=INK, padx=14, pady=7)
        self.pred_banner.pack(fill=tk.X)
        tk.Label(
            self.pred_banner,
            text="HASIL IDENTIFIKASI SPESIES",
            font=(FONT_SANS, 8, "bold"),
            fg="#FFFFFF",
            bg=INK,
        ).pack(side=tk.LEFT)
        self.lbl_pred_conf = tk.Label(
            self.pred_banner,
            text="MENUNGGU CITRA",
            font=(FONT_MONO, 8, "bold"),
            fg="#FFFFFF",
            bg=INK,
        )
        self.lbl_pred_conf.pack(side=tk.RIGHT)
        self._banner_widgets = [self.pred_banner, self.pred_banner.winfo_children()[0], self.lbl_pred_conf]

        # 2. Identitas Ilmiah + Deskripsi Ikan Air Tawar & Ciri Pembeda
        ident_box = tk.Frame(right, bg=BG_PAGE, padx=16, pady=12)
        ident_box.pack(fill=tk.X)

        self.lbl_pred_title = tk.Label(
            ident_box,
            text="Belum Ada Citra",
            font=(FONT_DISPLAY, 20, "bold"),
            fg=INK,
            bg=BG_PAGE,
            anchor="w",
        )
        self.lbl_pred_title.pack(fill=tk.X)

        latin_row = tk.Frame(ident_box, bg=BG_PAGE)
        latin_row.pack(fill=tk.X, pady=(1, 8))
        self.lbl_pred_latin = tk.Label(
            latin_row,
            text="Silakan unggah foto ikan atau aktifkan kamera",
            font=(FONT_SANS, 10, "italic"),
            fg=TEXT_BODY,
            bg=BG_PAGE,
            anchor="w",
        )
        self.lbl_pred_latin.pack(side=tk.LEFT)
        self.lbl_pred_tax = tk.Label(
            latin_row,
            text="",
            font=(FONT_SANS, 8),
            fg=TEXT_MUTED,
            bg=BG_PAGE,
            anchor="w",
        )
        self.lbl_pred_tax.pack(side=tk.LEFT, padx=(6, 0))

        self.lbl_desc = tk.Label(
            ident_box,
            text=(
                "Sistem akan memisahkan objek ikan dari latar belakang secara otomatis, "
                "mengekstrak 16 fitur (warna HSV, tekstur GLCM, dan bentuk HOG), lalu "
                "menampilkan profil biologis serta ciri pembeda spesies ikan air tawar yang terdeteksi."
            ),
            font=(FONT_SANS, 9),
            fg=TEXT_BODY,
            bg=BG_PAGE,
            justify=tk.LEFT,
            anchor="w",
            wraplength=400,
        )
        self.lbl_desc.pack(fill=tk.X, pady=(0, 8))

        self.diff_frame = tk.Frame(
            ident_box, bg=BG_CELL_ALT, highlightthickness=1, highlightbackground=BORDER_LIGHT, padx=10, pady=7
        )
        self.diff_frame.pack(fill=tk.X)
        self.lbl_diff = tk.Label(
            self.diff_frame,
            text="Ciri pembeda antarspesies akan tampil di sini setelah citra dianalisis.",
            font=(FONT_SANS, 8),
            fg=TEXT_MUTED,
            bg=BG_CELL_ALT,
            justify=tk.LEFT,
            anchor="w",
            wraplength=378,
        )
        self.lbl_diff.pack(fill=tk.X)
        ident_box.bind("<Configure>", self._update_wraplength)

        # 3. Tabel Probabilitas Kelas (Grid 1px)
        tk.Frame(right, bg=BORDER_LIGHT, height=1).pack(fill=tk.X)
        prob_wrap = tk.Frame(right, bg=BG_PAGE, padx=16, pady=8)
        prob_wrap.pack(fill=tk.X)

        self.prob_bars = {}
        self.prob_labels = {}
        for cls in CLASS_NAMES:
            row = tk.Frame(prob_wrap, bg=BG_PAGE, pady=2)
            row.pack(fill=tk.X)
            tk.Label(
                row,
                text=FISH_INFO[cls]["display"],
                width=11,
                anchor="w",
                font=(FONT_SANS, 8, "bold"),
                fg=INK,
                bg=BG_PAGE,
            ).pack(side=tk.LEFT)
            bar = tk.Canvas(row, height=7, bg=BG_STAGE, highlightthickness=1, highlightbackground=BORDER_LIGHT)
            bar.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=10)
            val_lbl = tk.Label(
                row,
                text="0.0%",
                width=6,
                anchor="e",
                font=(FONT_MONO, 8),
                fg=INK,
                bg=BG_PAGE,
            )
            val_lbl.pack(side=tk.RIGHT)
            self.prob_bars[cls] = bar
            self.prob_labels[cls] = val_lbl

        # 4. Bar Hitam: Spesifikasi 16 Fitur (Grid Tabel 1px ala Standard Equipment)
        sec_feat = tk.Frame(right, bg=INK, padx=14, pady=5)
        sec_feat.pack(fill=tk.X)
        tk.Label(
            sec_feat,
            text="SPESIFIKASI 16 FITUR  (HSV · GLCM · HOG)",
            font=(FONT_SANS, 8, "bold"),
            fg="#FFFFFF",
            bg=INK,
        ).pack(side=tk.LEFT)
        self.lbl_hog_peak = tk.Label(
            sec_feat,
            text="HOG —",
            font=(FONT_MONO, 8),
            fg="#D4D4D8",
            bg=INK,
        )
        self.lbl_hog_peak.pack(side=tk.RIGHT)

        feat_table = tk.Frame(right, bg=BORDER_LIGHT)
        feat_table.pack(fill=tk.X)
        feat_table.grid_columnconfigure(0, weight=1)
        feat_table.grid_columnconfigure(1, weight=1)

        self.feat_value_labels = {}
        for idx, (key, title, _fmt) in enumerate(CORE_METRICS):
            r_i, c_i = divmod(idx, 2)
            cell_bg = BG_PAGE if r_i % 2 == 0 else BG_CELL_ALT
            cell = tk.Frame(feat_table, bg=cell_bg, padx=10, pady=4)
            cell.grid(
                row=r_i,
                column=c_i,
                sticky="nsew",
                padx=(0, 1 if c_i == 0 else 0),
                pady=(0, 1),
            )
            tk.Label(cell, text=title, font=(FONT_SANS, 8), fg=TEXT_MUTED, bg=cell_bg).pack(side=tk.LEFT)
            lbl = tk.Label(cell, text="—", font=(FONT_MONO, 8, "bold"), fg=INK, bg=cell_bg)
            lbl.pack(side=tk.RIGHT)
            self.feat_value_labels[key] = lbl

        hog_wrap = tk.Frame(right, bg=BG_PAGE, padx=14, pady=7)
        hog_wrap.pack(fill=tk.X)
        self.hog_canvas = tk.Canvas(
            hog_wrap, height=26, bg=BG_STAGE, highlightthickness=1, highlightbackground=BORDER_LIGHT
        )
        self.hog_canvas.pack(fill=tk.X)

        # 5. Bar Hitam: Riwayat Pengujian + Export CSV
        sec_log = tk.Frame(right, bg=INK, padx=14, pady=5)
        sec_log.pack(fill=tk.X)
        tk.Label(
            sec_log,
            text="RIWAYAT PENGUJIAN",
            font=(FONT_SANS, 8, "bold"),
            fg="#FFFFFF",
            bg=INK,
        ).pack(side=tk.LEFT)
        tk.Button(
            sec_log,
            text="EXPORT CSV ▸",
            command=self.export_history_csv,
            bg=INK,
            fg="#FFFFFF",
            activebackground=INK_HOVER,
            activeforeground="#FFFFFF",
            relief=tk.FLAT,
            bd=0,
            cursor="hand2",
            font=(FONT_SANS, 8, "bold"),
        ).pack(side=tk.RIGHT)

        self.log_listbox = tk.Listbox(
            right,
            bg=BG_PAGE,
            fg=TEXT_BODY,
            font=(FONT_MONO, 8),
            selectbackground=BG_STAGE,
            selectforeground=INK,
            highlightthickness=0,
            borderwidth=0,
            height=4,
        )
        self.log_listbox.pack(fill=tk.BOTH, expand=True, padx=12, pady=6)

    def _make_header_spec(self, parent, title, value, last=False):
        col = tk.Frame(parent, bg=BG_PAGE, padx=(0 if last else 18))
        col.pack(side=tk.LEFT)
        tk.Label(col, text=title, font=(FONT_SANS, 8), fg=TEXT_MUTED, bg=BG_PAGE, anchor="w").pack(anchor="w")
        lbl = tk.Label(col, text=value, font=(FONT_SANS, 9, "bold"), fg=INK, bg=BG_PAGE, anchor="w")
        lbl.pack(anchor="w")
        return lbl

    def _update_wraplength(self, event):
        w = max(280, event.width - 36)
        self.lbl_desc.config(wraplength=w)
        self.lbl_diff.config(wraplength=max(260, w - 22))

    def _update_header_specs(self):
        if self.model is None:
            return
        meta = self.model.metadata_ or {}
        n_feat = meta.get("num_features", 16)
        sv = self.model.total_support_vectors()
        cv_uniq = meta.get("cv5_unique_accuracy", 0.9882) * 100.0
        self.lbl_spec_algo.config(text=f"SVM {self.model.kernel.upper()} (SV {sv})")
        self.lbl_spec_feat.config(text=f"{n_feat} Fitur (HSV · GLCM · HOG)")
        self.lbl_spec_cv.config(text=f"{cv_uniq:.2f}%")

    def _set_banner_color(self, color_hex):
        for w in self._banner_widgets:
            w.config(bg=color_hex)

    def _draw_welcome_canvas(self):
        self.canvas.delete("all")
        w = max(self.canvas.winfo_width(), 600)
        h = max(self.canvas.winfo_height(), 420)
        self.canvas.create_text(
            w // 2,
            h // 2 - 14,
            text="Unggah Citra Ikan atau Aktifkan Kamera",
            fill=INK,
            font=(FONT_DISPLAY, 16, "bold"),
        )
        self.canvas.create_text(
            w // 2,
            h // 2 + 16,
            text="Segmentasi objek bekerja otomatis  ·  Tarik kotak mouse pada ikan bila latar sangat ramai",
            fill=TEXT_MUTED,
            font=(FONT_SANS, 9),
        )

    # ==================== KONTROL KAMERA & UPLOAD CITRA ====================
    def toggle_camera(self):
        if self.camera_running:
            self.stop_camera()
        else:
            self.start_camera()

    def start_camera(self):
        idx = int(self.camera_index_var.get())
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            messagebox.showwarning(
                "Kamera Tidak Tersedia",
                f"Kamera #{idx} tidak dapat dibuka.\nSilakan pilih nomor kamera lain atau gunakan tombol 'UPLOAD CITRA'.",
            )
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
        self.cap = cap
        self.camera_running = True
        self.current_alpha_mask = None
        self.prob_history.clear()
        self.frame_counter = 0
        self.last_fps_time = time.time()
        self.btn_camera.set_variant("danger", text="STOP KAMERA")
        self.lbl_source.config(text=f"SUMBER CITRA  —  Kamera Live #{idx}")
        self._camera_loop()

    def stop_camera(self):
        self.camera_running = False
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        self.btn_camera.set_variant("outline", text="MULAI KAMERA")
        self.lbl_status.config(text="Kamera Berhenti")

    def _camera_loop(self):
        if not self.camera_running or self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok or frame is None:
            self.stop_camera()
            return

        self.current_raw_bgr = frame.copy()
        self.current_source_name = f"Kamera #{self.camera_index_var.get()}"
        self.frame_counter += 1

        now = time.time()
        dt = now - self.last_fps_time
        if dt >= 0.4:
            fps = self.frame_counter / dt
            self.frame_counter = 0
            self.last_fps_time = now
            self.lbl_status.config(text=f"Live · {fps:.1f} FPS")

        self._analyze_and_display(frame, is_live=True)
        self.root.after(25, self._camera_loop)

    def capture_frame(self):
        if self.current_raw_bgr is None:
            messagebox.showinfo("Tangkap Frame", "Belum ada frame kamera atau citra aktif.")
            return
        frame = self.current_raw_bgr.copy()
        if self.camera_running:
            self.stop_camera()
        self.current_alpha_mask = None
        self.prob_history.clear()
        self.lbl_source.config(text="SUMBER CITRA  —  Tangkapan Kamera")
        self.lbl_status.config(text="Segmentasi Presisi Selesai")
        self._analyze_and_display(frame, is_live=False, record_log=True)

    def upload_image(self):
        path = filedialog.askopenfilename(
            title="Pilih Citra Ikan",
            filetypes=[("Berkas Gambar", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Semua Berkas", "*.*")],
        )
        if path:
            self.load_image_file(Path(path))

    def load_image_file(self, image_path: Path):
        if self.camera_running:
            self.stop_camera()
        raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            messagebox.showerror("Gagal Membaca", f"Citra tidak dapat dibuka:\n{image_path}")
            return

        self.prob_history.clear()
        self.current_source_name = image_path.name

        # Cek otomatis apakah citra berupa PNG transparan (memiliki piksel alpha == 0)
        if raw.ndim == 3 and raw.shape[2] == 4 and np.any(raw[:, :, 3] < 250) and np.any(raw[:, :, 3] > 0):
            bgr = resize_longest_side(raw[:, :, :3], 1200)
            alpha = cv2.resize(raw[:, :, 3], (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
            self.current_raw_bgr = bgr
            self.current_alpha_mask = alpha > 0
            self.lbl_source.config(text=f"SUMBER CITRA  —  {short_name(image_path.name)}")
            self.lbl_status.config(text="Objek Transparan Terdeteksi")
            self._analyze_and_display(bgr, alpha_mask=self.current_alpha_mask, is_live=False, record_log=True)
        else:
            bgr = raw[:, :, :3] if (raw.ndim == 3 and raw.shape[2] == 4) else (
                raw if raw.ndim == 3 else cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
            )
            bgr = resize_longest_side(bgr, 1200)
            self.current_raw_bgr = bgr
            self.current_alpha_mask = None
            self.lbl_source.config(text=f"SUMBER CITRA  —  {short_name(image_path.name)}")
            self.lbl_status.config(text="Segmentasi Otomatis Selesai")
            self._analyze_and_display(bgr, is_live=False, record_log=True)

    # ==================== SEGMENTASI OTOMATIS TUNGGAL & PREDIKSI SVM ====================
    def _extract_model_features(self, bgr, mask):
        if self.feature_version == "hsv_glcm_hog_16":
            return extract_16_features_from_bgr_mask(bgr, mask)
        return extract_features_from_bgr_mask(bgr, mask)

    def _analyze_and_display(self, bgr, roi=None, alpha_mask=None, is_live=False, record_log=False):
        mask, bbox = segment_fish_smart(bgr, roi=roi, alpha_mask=alpha_mask, is_live=is_live)

        # Latar studio abu-abu terang bersih untuk PNG transparan
        if alpha_mask is not None:
            vis = np.full_like(bgr, (238, 242, 242))
            vis[alpha_mask] = bgr[alpha_mask]
        else:
            vis = bgr.copy()

        if mask is None or int(np.sum(mask)) < 400:
            self._render_no_fish()
            self.current_annotated_bgr = vis
            self._show_bgr_on_canvas(vis)
            return None

        extracted = self._extract_model_features(bgr, mask)
        feats_dict = extracted["features"]
        result = self.model.predict_detailed(extracted["vector"])

        if is_live:
            self.prob_history.append(
                np.array([result["probabilities"][c] for c in CLASS_NAMES], dtype=np.float64)
            )
            avg_probs = np.mean(self.prob_history, axis=0)
            probs = {c: float(avg_probs[i]) for i, c in enumerate(CLASS_NAMES)}
            pred_label = max(probs, key=probs.get)
            conf = probs[pred_label]
        else:
            probs = result["probabilities"]
            pred_label = result["label"]
            conf = result["confidence"]

        info = FISH_INFO[pred_label]
        norm_dist = result["normalized_distance"]

        # Kontur halus & siku arsitektural minimalis pada objek ikan
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, info["bgr"], 2, cv2.LINE_AA)

        if bbox is not None:
            x, y, bw, bh = bbox
            corner = max(14, min(bw, bh) // 7)
            c_col = (17, 17, 17)
            for cx, cy, dx, dy in [
                (x, y, 1, 1),
                (x + bw, y, -1, 1),
                (x, y + bh, 1, -1),
                (x + bw, y + bh, -1, -1),
            ]:
                cv2.line(vis, (cx, cy), (cx + dx * corner, cy), c_col, 2, cv2.LINE_AA)
                cv2.line(vis, (cx, cy), (cx, cy + dy * corner), c_col, 2, cv2.LINE_AA)

            # Label bersih hitam-putih di sudut kiri atas objek (font Alte Haas Grotesk Bold)
            tag = f"{info['display'].upper()}   {conf * 100:.1f}%"
            pil_vis = Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil_vis)
            tb = draw.textbbox((0, 0), tag, font=self._pil_badge_font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            by1 = max(6, y - th - 18)
            by2 = by1 + th + 12
            bx2 = min(vis.shape[1] - 6, x + tw + 26)
            acc_rgb = (info["bgr"][2], info["bgr"][1], info["bgr"][0])
            draw.rectangle([x, by1, bx2, by2], fill=(17, 17, 17))
            draw.rectangle([x, by1, x + 6, by2], fill=acc_rgb)
            draw.text((x + 14, by1 + 6 - tb[1]), tag, font=self._pil_badge_font, fill=(255, 255, 255))
            vis = cv2.cvtColor(np.array(pil_vis), cv2.COLOR_RGB2BGR)

        self.current_annotated_bgr = vis
        self._show_bgr_on_canvas(vis)
        self._update_prediction_panel(pred_label, conf, probs, feats_dict, norm_dist)

        if record_log:
            self._append_log(self.current_source_name, pred_label, conf, feats_dict)

        return {"label": pred_label, "confidence": conf, "probabilities": probs, "features": feats_dict}

    def _render_no_fish(self):
        self._set_banner_color(INK)
        self.lbl_pred_title.config(text="Objek Tidak Terdeteksi", fg=INK)
        self.lbl_pred_latin.config(text="Arahkan kamera ke ikan atau tarik kotak mouse di sekeliling ikan")
        self.lbl_pred_tax.config(text="")
        self.lbl_pred_conf.config(text="KEYAKINAN —")
        self.lbl_desc.config(text="Pastikan objek ikan terlihat jelas dan kontras terhadap alas/latar belakang.")
        self.lbl_diff.config(text="—", fg=TEXT_MUTED)
        for cls in CLASS_NAMES:
            self._set_prob_bar(cls, 0.0)
        for key, _t, _f in CORE_METRICS:
            self.feat_value_labels[key].config(text="—")
        self.hog_canvas.delete("all")
        self.lbl_hog_peak.config(text="HOG —")

    def _update_prediction_panel(self, pred_label, conf, probs, features, norm_dist):
        info = FISH_INFO[pred_label]
        self._set_banner_color(info["accent"])

        if conf >= 0.75 and norm_dist < 2.6:
            status = "TINGGI"
        elif conf >= 0.50:
            status = "SEDANG"
        else:
            status = "RENDAH"

        self.lbl_pred_title.config(text=info["display"], fg=INK)
        self.lbl_pred_latin.config(text=info["latin"])
        self.lbl_pred_tax.config(text=f"·  {info['taxonomy']}")
        self.lbl_pred_conf.config(text=f"KEYAKINAN {conf * 100:.1f}% ({status})")

        self.lbl_desc.config(text=info["description"])
        self.lbl_diff.config(text=info["distinction"], fg=INK)

        for cls in CLASS_NAMES:
            self._set_prob_bar(cls, probs.get(cls, 0.0))

        for key, _title, fmt in CORE_METRICS:
            val = features.get(key)
            if val is None and key.startswith("glcm_"):
                val = features.get(key.replace("glcm_", ""))
            self.feat_value_labels[key].config(text=fmt.format(val) if val is not None else "—")

        hog_vals = [float(features.get(f"hog_{i}", 0.0)) for i in range(8)]
        self._draw_hog_bars(hog_vals, info["accent"])

    def _set_prob_bar(self, cls, prob):
        bar = self.prob_bars[cls]
        bar.delete("all")
        w = max(bar.winfo_width(), 140)
        h = max(bar.winfo_height(), 7)
        fill_w = int(round(w * max(0.0, min(1.0, prob))))
        if fill_w > 0:
            bar.create_rectangle(0, 0, fill_w, h, fill=FISH_INFO[cls]["accent"], width=0)
        self.prob_labels[cls].config(text=f"{prob * 100:5.1f}%")

    def _draw_hog_bars(self, vals, accent):
        c = self.hog_canvas
        c.delete("all")
        w = max(c.winfo_width(), 260)
        h = max(c.winfo_height(), 26)
        vmax = max(vals) if any(vals) else 1.0
        peak_bin = int(np.argmax(vals))
        self.lbl_hog_peak.config(text=f"PUNCAK HOG: BIN {peak_bin} ({peak_bin * 22.5:.0f}°)")
        pad = 6
        slot = (w - 2 * pad) / 8.0
        for i, v in enumerate(vals):
            bh = max(2, int(round((v / vmax) * (h - 8))))
            x1 = pad + i * slot + 3
            x2 = pad + (i + 1) * slot - 3
            color = accent if i == peak_bin else "#A1A1AA"
            c.create_rectangle(x1, h - 3 - bh, x2, h - 3, fill=color, width=0)

    def _show_bgr_on_canvas(self, bgr):
        cw = max(self.canvas.winfo_width(), 600)
        ch = max(self.canvas.winfo_height(), 420)
        ih, iw = bgr.shape[:2]
        scale = min(cw / float(iw), ch / float(ih))
        nw = max(1, int(round(iw * scale)))
        nh = max(1, int(round(ih * scale)))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        self.display_photo = ImageTk.PhotoImage(Image.fromarray(rgb))

        ox = (cw - nw) // 2
        oy = (ch - nh) // 2
        self.img_transform = (ox, oy, iw / float(nw), ih / float(nh))
        self.canvas.delete("all")
        self.canvas.create_image(ox, oy, anchor=tk.NW, image=self.display_photo)

    # ==================== SELEKSI ROI MANUAL (OPSIONAL DENGAN DRAG MOUSE) ====================
    def _on_roi_press(self, event):
        if self.camera_running or self.current_raw_bgr is None:
            return
        self.roi_start = (event.x, event.y)
        if self.roi_rect_id is not None:
            self.canvas.delete(self.roi_rect_id)
            self.roi_rect_id = None

    def _on_roi_drag(self, event):
        if self.roi_start is None:
            return
        if self.roi_rect_id is not None:
            self.canvas.delete(self.roi_rect_id)
        x0, y0 = self.roi_start
        self.roi_rect_id = self.canvas.create_rectangle(
            x0, y0, event.x, event.y, outline=INK, width=2, dash=(5, 3)
        )

    def _on_roi_release(self, event):
        if self.roi_start is None or self.current_raw_bgr is None:
            return
        x0, y0 = self.roi_start
        x1, y1 = event.x, event.y
        self.roi_start = None
        if abs(x1 - x0) < 16 or abs(y1 - y0) < 16:
            return

        ox, oy, sx, sy = self.img_transform
        ih, iw = self.current_raw_bgr.shape[:2]
        ix1 = int(np.clip((min(x0, x1) - ox) * sx, 0, iw - 2))
        iy1 = int(np.clip((min(y0, y1) - oy) * sy, 0, ih - 2))
        ix2 = int(np.clip((max(x0, x1) - ox) * sx, ix1 + 4, iw - 1))
        iy2 = int(np.clip((max(y0, y1) - oy) * sy, iy1 + 4, ih - 1))

        roi = (ix1, iy1, ix2 - ix1, iy2 - iy1)
        self.current_alpha_mask = None
        self.lbl_status.config(text=f"Area Manual {roi[2]}×{roi[3]} px")
        self._analyze_and_display(self.current_raw_bgr, roi=roi, is_live=False, record_log=True)

    def _on_canvas_resize(self, _event):
        if self.current_annotated_bgr is not None and not self.camera_running:
            self._show_bgr_on_canvas(self.current_annotated_bgr)
        elif self.current_raw_bgr is None:
            self._draw_welcome_canvas()

    # ==================== RIWAYAT, SIMPAN CITRA & EKSPOR CSV ====================
    def _append_log(self, source, label, conf, features):
        ts = datetime.now().strftime("%H:%M:%S")
        entry = {
            "waktu": ts,
            "sumber": source,
            "prediksi": label,
            "keyakinan": round(conf * 100.0, 2),
            **{k: round(float(features.get(k, 0.0)), 6) for k, _, _ in CORE_METRICS},
        }
        self.detection_log.append(entry)
        self.log_listbox.insert(
            0, f"{ts}   {label.upper():5s}   {conf * 100:5.1f}%   {short_name(source, 20)}"
        )

    def save_snapshot(self):
        if self.current_annotated_bgr is None:
            messagebox.showinfo("Simpan Hasil", "Belum ada hasil klasifikasi untuk disimpan.")
            return
        CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = CAPTURE_DIR / f"klasifikasi_{stamp}.png"
        cv2.imwrite(str(out_path), self.current_annotated_bgr)
        self.lbl_status.config(text="Hasil Tersimpan")
        messagebox.showinfo("Berhasil Disimpan", f"Hasil disimpan ke:\n{out_path}")

    def export_history_csv(self):
        if not self.detection_log:
            messagebox.showinfo("Export CSV", "Belum ada riwayat pengujian.")
            return
        CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_csv = CAPTURE_DIR / f"riwayat_pengujian_{stamp}.csv"
        fieldnames = ["waktu", "sumber", "prediksi", "keyakinan", *(k for k, _, _ in CORE_METRICS)]
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.detection_log)
        messagebox.showinfo("Export Berhasil", f"Riwayat diekspor ke:\n{out_csv}")

    def _on_close(self):
        self.stop_camera()
        self.root.destroy()


def main():
    root = tk.Tk()
    FishDetectorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
