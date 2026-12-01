# Aplikasi desktop deteksi dan klasifikasi ikan patin, gabus, dan lele (SVM 16 fitur)

from collections import deque
import csv
import ctypes
from datetime import datetime
from pathlib import Path
import random
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
import numpy as np
from PIL import Image, ImageTk

from fish_features import (
    CLASS_NAMES,
    extract_16_features_from_bgr_mask,
    extract_features_from_bgr_mask,
    resize_longest_side,
    segment_fish_background_diff,
    segment_fish_fast_auto,
    segment_fish_grabcut,
)
from svm_core import MultiClassSVM

# Aktifkan rendering HiDPI Windows agar font tampil tajam
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "svm_fish_model.json"
CAPTURE_DIR = PROJECT_DIR / "hasil" / "tangkapan_kamera"
DATASET_RAW_DIR = PROJECT_DIR / "dataset"
DATASET_SAM_DIR = PROJECT_DIR / "dataset_sam_compressed"

# Minimalist Obsidian / Zinc Palette
BG_APP = "#0C0F14"
BG_SURFACE = "#131720"
BG_ELEVATED = "#1A202C"
BG_HOVER = "#232B3A"
BG_INPUT = "#0E1218"
BORDER = "#1F2633"
BORDER_SUBTLE = "#19202C"

TEXT_MAIN = "#F1F5F9"
TEXT_SEC = "#94A3B8"
TEXT_DIM = "#64748B"

PRIMARY_BG = "#F8FAFC"
PRIMARY_HOVER = "#E2E8F0"
PRIMARY_FG = "#0C0F14"

DANGER_BG = "#DC2626"
DANGER_HOVER = "#EF4444"

ACCENT_SKY = "#38BDF8"
ACCENT_AMBER = "#F59E0B"
ACCENT_EMERALD = "#10B981"

# Typography (Windows 11 Fluent / Modern Sans + Mono)
FONT_DISPLAY = "Segoe UI Variable Display"
FONT_UI = "Segoe UI Variable Text"
FONT_MONO = "Cascadia Mono"

FISH_INFO = {
    "patin": {
        "display": "Ikan Patin",
        "latin": "Pangasius hypophthalmus",
        "color": ACCENT_SKY,
        "bgr": (248, 189, 56),
    },
    "gabus": {
        "display": "Ikan Gabus",
        "latin": "Channa striata",
        "color": ACCENT_AMBER,
        "bgr": (11, 158, 245),
    },
    "lele": {
        "display": "Ikan Lele",
        "latin": "Clarias gariepinus",
        "color": ACCENT_EMERALD,
        "bgr": (129, 185, 16),
    },
}

CORE_METRICS = [
    ("mean_h", "Mean H", "{:.1f}"),
    ("mean_s", "Mean S", "{:.1f}"),
    ("mean_v", "Mean V", "{:.1f}"),
    ("std_v", "Std V", "{:.1f}"),
    ("glcm_contrast", "Contrast", "{:.4f}"),
    ("glcm_dissimilarity", "Dissimilarity", "{:.4f}"),
    ("glcm_homogeneity", "Homogeneity", "{:.4f}"),
    ("glcm_correlation", "Correlation", "{:.4f}"),
]


def short_name(text, max_len=40):
    return text if len(text) <= max_len else text[: max_len - 3] + "..."


class MinimalButton(tk.Button):
    """Clean flat minimalist button with smooth hover highlight."""

    def __init__(self, master, text, command, variant="secondary", padx=12, pady=6, font_size=9):
        if variant == "primary":
            self._bg = PRIMARY_BG
            self._hover = PRIMARY_HOVER
            self._fg = PRIMARY_FG
            self._bd_color = PRIMARY_BG
        elif variant == "danger":
            self._bg = DANGER_BG
            self._hover = DANGER_HOVER
            self._fg = "#FFFFFF"
            self._bd_color = DANGER_BG
        elif variant == "ghost":
            self._bg = BG_SURFACE
            self._hover = BG_ELEVATED
            self._fg = TEXT_SEC
            self._bd_color = BORDER
        else:
            self._bg = BG_ELEVATED
            self._hover = BG_HOVER
            self._fg = TEXT_MAIN
            self._bd_color = BORDER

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
            highlightbackground=self._bd_color,
            highlightcolor=self._bd_color,
            cursor="hand2",
            font=(FONT_UI, font_size, "bold" if variant in ("primary", "danger") else "normal"),
            padx=padx,
            pady=pady,
        )
        self.bind("<Enter>", lambda _e: self._set_hover(True))
        self.bind("<Leave>", lambda _e: self._set_hover(False))

    def set_variant(self, variant, text=None):
        if variant == "primary":
            self._bg, self._hover, self._fg, self._bd_color = PRIMARY_BG, PRIMARY_HOVER, PRIMARY_FG, PRIMARY_BG
            weight = "bold"
        elif variant == "danger":
            self._bg, self._hover, self._fg, self._bd_color = DANGER_BG, DANGER_HOVER, "#FFFFFF", DANGER_BG
            weight = "bold"
        else:
            self._bg, self._hover, self._fg, self._bd_color = BG_ELEVATED, BG_HOVER, TEXT_MAIN, BORDER
            weight = "normal"
        cfg = {
            "bg": self._bg,
            "fg": self._fg,
            "activebackground": self._hover,
            "activeforeground": self._fg,
            "highlightbackground": self._bd_color,
            "font": (FONT_UI, 9, weight),
        }
        if text is not None:
            cfg["text"] = text
        self.config(**cfg)

    def _set_hover(self, hovering):
        if str(self["state"]) == tk.DISABLED:
            return
        self.config(bg=self._hover if hovering else self._bg)


class FishDetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Klasifikasi Ikan Air Tawar — SVM")
        self.root.configure(bg=BG_APP)
        self.root.geometry("1280x760")
        self.root.minsize(1060, 660)

        self._configure_ttk_styles()

        # Model & runtime state
        self.model = None
        self.feature_version = "hsv_glcm_hog_16"
        self.cap = None
        self.camera_running = False
        self.camera_index_var = tk.IntVar(value=0)
        self.seg_mode_var = tk.StringVar(value="auto")
        self.show_mask_var = tk.BooleanVar(value=True)
        self.mirror_cam_var = tk.BooleanVar(value=False)

        self.bg_frame = None
        self.current_raw_bgr = None
        self.current_alpha_mask = None
        self.current_annotated_bgr = None
        self.current_source_name = "Belum ada input"
        self.prob_history = deque(maxlen=5)
        self.detection_log = []
        self.last_fps_time = time.time()
        self.fps_value = 0.0
        self.frame_counter = 0

        self.display_photo = None
        self.img_transform = (0, 0, 1.0, 1.0)
        self.roi_start = None
        self.roi_rect_id = None
        self.mode_buttons = {}

        self._load_or_train_model()
        self._build_ui()
        self._update_model_badge()
        self._sync_mode_pills()
        self._draw_welcome_canvas()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _configure_ttk_styles(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "Minimal.TCombobox",
            fieldbackground=BG_ELEVATED,
            background=BG_ELEVATED,
            foreground=TEXT_MAIN,
            bordercolor=BORDER,
            arrowcolor=TEXT_SEC,
            lightcolor=BG_ELEVATED,
            darkcolor=BG_ELEVATED,
            padding=4,
        )
        style.map(
            "Minimal.TCombobox",
            fieldbackground=[("readonly", BG_ELEVATED)],
            foreground=[("readonly", TEXT_MAIN)],
        )

    def _load_or_train_model(self):
        if not MODEL_PATH.exists():
            import train_svm_model

            train_svm_model.train_and_evaluate()
        self.model = MultiClassSVM.load_json(MODEL_PATH)
        meta = self.model.metadata_ or {}
        self.feature_version = meta.get("feature_version", "baseline_8")

    def _build_ui(self):
        # ---------- Minimalist Top Bar ----------
        topbar = tk.Frame(self.root, bg=BG_APP, height=54, padx=20)
        topbar.pack(fill=tk.X, side=tk.TOP)
        topbar.pack_propagate(False)

        brand = tk.Frame(topbar, bg=BG_APP)
        brand.pack(side=tk.LEFT, fill=tk.Y)
        tk.Label(
            brand,
            text="Klasifikasi Ikan SVM",
            font=(FONT_DISPLAY, 14, "bold"),
            fg=TEXT_MAIN,
            bg=BG_APP,
        ).pack(side=tk.LEFT, pady=12)
        tk.Label(
            brand,
            text="·  Patin · Gabus · Lele",
            font=(FONT_UI, 9),
            fg=TEXT_DIM,
            bg=BG_APP,
            padx=8,
        ).pack(side=tk.LEFT, pady=14)

        self.badge_model = tk.Label(
            topbar,
            text="16 Fitur · SVM RBF",
            font=(FONT_MONO, 8),
            fg=TEXT_SEC,
            bg=BG_SURFACE,
            padx=12,
            pady=5,
            highlightthickness=1,
            highlightbackground=BORDER,
        )
        self.badge_model.pack(side=tk.RIGHT, pady=12)

        # Hairline divider
        tk.Frame(self.root, bg=BORDER, height=1).pack(fill=tk.X)

        # ---------- Main 2-Column Workspace ----------
        main = tk.Frame(self.root, bg=BG_APP, padx=20, pady=16)
        main.pack(fill=tk.BOTH, expand=True)
        main.grid_columnconfigure(0, weight=7, minsize=680)
        main.grid_columnconfigure(1, weight=3, minsize=340)
        main.grid_rowconfigure(0, weight=1)

        # ===== LEFT: Clean Viewport + Minimal Toolbar =====
        left = tk.Frame(main, bg=BG_APP)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 16))

        vp_frame = tk.Frame(
            left, bg=BG_SURFACE, highlightthickness=1, highlightbackground=BORDER
        )
        vp_frame.pack(fill=tk.BOTH, expand=True)

        vp_bar = tk.Frame(vp_frame, bg=BG_SURFACE, padx=14, pady=9)
        vp_bar.pack(fill=tk.X)
        self.lbl_source = tk.Label(
            vp_bar,
            text="Belum ada sumber aktif",
            font=(FONT_UI, 9),
            fg=TEXT_SEC,
            bg=BG_SURFACE,
            anchor="w",
        )
        self.lbl_source.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.lbl_fps = tk.Label(
            vp_bar,
            text="Siap",
            font=(FONT_MONO, 8),
            fg=TEXT_DIM,
            bg=BG_SURFACE,
            anchor="e",
        )
        self.lbl_fps.pack(side=tk.RIGHT, padx=(10, 0))

        tk.Frame(vp_frame, bg=BORDER_SUBTLE, height=1).pack(fill=tk.X)

        self.canvas = tk.Canvas(
            vp_frame,
            bg="#080A0E",
            highlightthickness=0,
            cursor="crosshair",
        )
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.canvas.bind("<ButtonPress-1>", self._on_roi_press)
        self.canvas.bind("<B1-Motion>", self._on_roi_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_roi_release)
        self.canvas.bind("<Configure>", self._on_canvas_resize)

        # Minimal bottom controls bar (clean surface card)
        ctrl = tk.Frame(
            left, bg=BG_SURFACE, highlightthickness=1, highlightbackground=BORDER, padx=14, pady=11
        )
        ctrl.pack(fill=tk.X, pady=(12, 0))

        row_actions = tk.Frame(ctrl, bg=BG_SURFACE)
        row_actions.pack(fill=tk.X)

        self.btn_camera = MinimalButton(
            row_actions, "●  Mulai Kamera", self.toggle_camera, variant="primary", padx=15, pady=6
        )
        self.btn_camera.pack(side=tk.LEFT, padx=(0, 8))

        MinimalButton(row_actions, "Tangkap", self.capture_and_grabcut).pack(side=tk.LEFT, padx=3)
        MinimalButton(row_actions, "Set BG", self.calibrate_background).pack(side=tk.LEFT, padx=3)
        MinimalButton(row_actions, "Upload Foto", self.upload_image).pack(side=tk.LEFT, padx=3)
        MinimalButton(row_actions, "Tes Acak", self.test_random_dataset).pack(side=tk.LEFT, padx=3)
        MinimalButton(row_actions, "Simpan", self.save_snapshot, variant="ghost").pack(side=tk.RIGHT)

        tk.Frame(ctrl, bg=BORDER_SUBTLE, height=1).pack(fill=tk.X, pady=9)

        row_opts = tk.Frame(ctrl, bg=BG_SURFACE)
        row_opts.pack(fill=tk.X)

        tk.Label(
            row_opts, text="Kamera", font=(FONT_UI, 8), fg=TEXT_DIM, bg=BG_SURFACE
        ).pack(side=tk.LEFT, padx=(0, 6))
        cam_box = ttk.Combobox(
            row_opts,
            textvariable=self.camera_index_var,
            values=[0, 1, 2],
            width=3,
            state="readonly",
            style="Minimal.TCombobox",
            font=(FONT_MONO, 8),
        )
        cam_box.pack(side=tk.LEFT, padx=(0, 14))

        tk.Label(
            row_opts, text="Segmentasi", font=(FONT_UI, 8), fg=TEXT_DIM, bg=BG_SURFACE
        ).pack(side=tk.LEFT, padx=(0, 8))

        # Segmented pill buttons for mode selection
        pill_wrap = tk.Frame(row_opts, bg=BG_INPUT, highlightthickness=1, highlightbackground=BORDER)
        pill_wrap.pack(side=tk.LEFT)
        for label, val in [
            ("Auto", "auto"),
            ("BG Diff", "bg_diff"),
            ("GrabCut", "grabcut"),
            ("Alpha", "full"),
        ]:
            btn = tk.Button(
                pill_wrap,
                text=label,
                command=lambda v=val: self._select_mode(v),
                relief=tk.FLAT,
                bd=0,
                cursor="hand2",
                font=(FONT_UI, 8),
                padx=10,
                pady=3,
            )
            btn.pack(side=tk.LEFT)
            self.mode_buttons[val] = btn

        tk.Checkbutton(
            row_opts,
            text="Mask",
            variable=self.show_mask_var,
            command=self._reprocess_static_if_needed,
            bg=BG_SURFACE,
            fg=TEXT_SEC,
            selectcolor=BG_INPUT,
            activebackground=BG_SURFACE,
            activeforeground=TEXT_MAIN,
            font=(FONT_UI, 8),
        ).pack(side=tk.RIGHT, padx=(8, 0))

        tk.Checkbutton(
            row_opts,
            text="Mirror",
            variable=self.mirror_cam_var,
            bg=BG_SURFACE,
            fg=TEXT_SEC,
            selectcolor=BG_INPUT,
            activebackground=BG_SURFACE,
            activeforeground=TEXT_MAIN,
            font=(FONT_UI, 8),
        ).pack(side=tk.RIGHT)

        # ===== RIGHT: Single Unified Minimalist Sidebar Card =====
        sidebar = tk.Frame(
            main, bg=BG_SURFACE, highlightthickness=1, highlightbackground=BORDER, padx=18, pady=16
        )
        sidebar.grid(row=0, column=1, sticky="nsew")

        # --- Section 1: Prediction ---
        tk.Label(
            sidebar, text="PREDIKSI", font=(FONT_UI, 8, "bold"), fg=TEXT_DIM, bg=BG_SURFACE
        ).pack(anchor="w")

        self.lbl_pred_title = tk.Label(
            sidebar,
            text="Siap Mendeteksi",
            font=(FONT_DISPLAY, 20, "bold"),
            fg=TEXT_MAIN,
            bg=BG_SURFACE,
            anchor="w",
        )
        self.lbl_pred_title.pack(anchor="w", fill=tk.X, pady=(2, 0))

        self.lbl_pred_latin = tk.Label(
            sidebar,
            text="Nyalakan kamera atau upload foto ikan",
            font=(FONT_UI, 9, "italic"),
            fg=TEXT_DIM,
            bg=BG_SURFACE,
            anchor="w",
        )
        self.lbl_pred_latin.pack(anchor="w", fill=tk.X)

        self.lbl_pred_conf = tk.Label(
            sidebar,
            text="Keyakinan —",
            font=(FONT_MONO, 9),
            fg=TEXT_SEC,
            bg=BG_SURFACE,
            anchor="w",
        )
        self.lbl_pred_conf.pack(anchor="w", fill=tk.X, pady=(6, 10))

        # Sleek thin 6px probability bars
        self.prob_bars = {}
        self.prob_labels = {}
        for cls in CLASS_NAMES:
            row = tk.Frame(sidebar, bg=BG_SURFACE)
            row.pack(fill=tk.X, pady=3)
            tk.Label(
                row,
                text=cls.capitalize(),
                width=6,
                anchor="w",
                font=(FONT_UI, 9),
                fg=TEXT_SEC,
                bg=BG_SURFACE,
            ).pack(side=tk.LEFT)
            bar = tk.Canvas(row, height=6, bg=BG_INPUT, highlightthickness=0)
            bar.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=10)
            val_lbl = tk.Label(
                row,
                text="0.0%",
                width=6,
                anchor="e",
                font=(FONT_MONO, 8),
                fg=TEXT_MAIN,
                bg=BG_SURFACE,
            )
            val_lbl.pack(side=tk.RIGHT)
            self.prob_bars[cls] = bar
            self.prob_labels[cls] = val_lbl

        tk.Frame(sidebar, bg=BORDER, height=1).pack(fill=tk.X, pady=14)

        # --- Section 2: Clean Feature Readout (HSV + GLCM + 8-Bin HOG Sparkline) ---
        tk.Label(
            sidebar,
            text="EKSTRAKSI FITUR (HSV · GLCM · HOG)",
            font=(FONT_UI, 8, "bold"),
            fg=TEXT_DIM,
            bg=BG_SURFACE,
        ).pack(anchor="w", pady=(0, 8))

        grid = tk.Frame(sidebar, bg=BG_SURFACE)
        grid.pack(fill=tk.X)
        grid.grid_columnconfigure(0, weight=1)
        grid.grid_columnconfigure(1, weight=1)
        self.feat_value_labels = {}
        for idx, (key, title, _fmt) in enumerate(CORE_METRICS):
            r_i, c_i = divmod(idx, 2)
            row = tk.Frame(grid, bg=BG_SURFACE, pady=2)
            row.grid(row=r_i, column=c_i, sticky="ew", padx=(0 if c_i == 0 else 10, 0))
            tk.Label(row, text=title, font=(FONT_UI, 8), fg=TEXT_DIM, bg=BG_SURFACE).pack(side=tk.LEFT)
            lbl = tk.Label(row, text="—", font=(FONT_MONO, 8), fg=TEXT_MAIN, bg=BG_SURFACE)
            lbl.pack(side=tk.RIGHT)
            self.feat_value_labels[key] = lbl

        # Minimalist 8-bin HOG orientation mini-bars
        hog_hdr = tk.Frame(sidebar, bg=BG_SURFACE)
        hog_hdr.pack(fill=tk.X, pady=(10, 3))
        tk.Label(
            hog_hdr, text="HOG Bentuk (8 arah gradien)", font=(FONT_UI, 8), fg=TEXT_DIM, bg=BG_SURFACE
        ).pack(side=tk.LEFT)
        self.lbl_hog_peak = tk.Label(
            hog_hdr, text="—", font=(FONT_MONO, 8), fg=TEXT_SEC, bg=BG_SURFACE
        )
        self.lbl_hog_peak.pack(side=tk.RIGHT)

        self.hog_canvas = tk.Canvas(
            sidebar, height=34, bg=BG_INPUT, highlightthickness=1, highlightbackground=BORDER_SUBTLE
        )
        self.hog_canvas.pack(fill=tk.X)

        tk.Frame(sidebar, bg=BORDER, height=1).pack(fill=tk.X, pady=14)

        # --- Section 3: Minimal History & Utilities ---
        log_hdr = tk.Frame(sidebar, bg=BG_SURFACE)
        log_hdr.pack(fill=tk.X, pady=(0, 6))
        tk.Label(
            log_hdr, text="RIWAYAT", font=(FONT_UI, 8, "bold"), fg=TEXT_DIM, bg=BG_SURFACE
        ).pack(side=tk.LEFT)
        tk.Button(
            log_hdr,
            text="Export CSV",
            command=self.export_history_csv,
            bg=BG_SURFACE,
            fg=TEXT_SEC,
            activebackground=BG_SURFACE,
            activeforeground=TEXT_MAIN,
            relief=tk.FLAT,
            bd=0,
            cursor="hand2",
            font=(FONT_UI, 8),
        ).pack(side=tk.RIGHT)

        self.log_listbox = tk.Listbox(
            sidebar,
            bg=BG_INPUT,
            fg=TEXT_SEC,
            font=(FONT_MONO, 8),
            selectbackground=BG_ELEVATED,
            selectforeground=TEXT_MAIN,
            highlightthickness=1,
            highlightbackground=BORDER_SUBTLE,
            borderwidth=0,
            height=5,
        )
        self.log_listbox.pack(fill=tk.BOTH, expand=True)

        self.btn_retrain = MinimalButton(
            sidebar,
            "Latih Ulang Model dari Dataset",
            self.retrain_model_async,
            variant="ghost",
            pady=6,
            font_size=8,
        )
        self.btn_retrain.pack(fill=tk.X, pady=(10, 0))

    def _select_mode(self, val):
        self.seg_mode_var.set(val)
        self._sync_mode_pills()
        self._on_mode_change()

    def _sync_mode_pills(self):
        cur = self.seg_mode_var.get()
        for val, btn in self.mode_buttons.items():
            if val == cur:
                btn.config(bg=BG_HOVER, fg=TEXT_MAIN, font=(FONT_UI, 8, "bold"))
            else:
                btn.config(bg=BG_INPUT, fg=TEXT_DIM, font=(FONT_UI, 8, "normal"))

    def _update_model_badge(self):
        if self.model is None:
            return
        meta = self.model.metadata_ or {}
        cv_acc = meta.get("cv5_full_accuracy", 0.0) * 100.0
        n_feat = meta.get("num_features", 16)
        sv = self.model.total_support_vectors()
        self.badge_model.config(
            text=f"{n_feat} Fitur · SVM {self.model.kernel.upper()} (SV {sv}) · CV {cv_acc:.1f}%"
        )

    def _draw_welcome_canvas(self):
        self.canvas.delete("all")
        w = max(self.canvas.winfo_width(), 640)
        h = max(self.canvas.winfo_height(), 420)
        self.canvas.create_text(
            w // 2,
            h // 2 - 14,
            text="Arahkan kamera ke ikan atau upload foto",
            fill=TEXT_MAIN,
            font=(FONT_DISPLAY, 14, "bold"),
        )
        self.canvas.create_text(
            w // 2,
            h // 2 + 16,
            text="Seret mouse pada foto untuk memilih area ikan secara presisi (GrabCut)",
            fill=TEXT_DIM,
            font=(FONT_UI, 9),
        )

    # ---------- Camera Controls ----------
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
                f"Kamera #{idx} tidak dapat dibuka.\n"
                "Coba pilih nomor kamera lain atau gunakan tombol 'Upload Foto' / 'Tes Acak'.",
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
        self.btn_camera.set_variant("danger", text="■  Stop Kamera")
        self.lbl_source.config(text=f"Live Kamera #{idx}")
        self._camera_loop()

    def stop_camera(self):
        self.camera_running = False
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        self.btn_camera.set_variant("primary", text="●  Mulai Kamera")
        self.lbl_fps.config(text="Berhenti")

    def _camera_loop(self):
        if not self.camera_running or self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok or frame is None:
            self.stop_camera()
            return

        if self.mirror_cam_var.get():
            frame = cv2.flip(frame, 1)

        self.current_raw_bgr = frame.copy()
        self.current_source_name = f"Kamera #{self.camera_index_var.get()}"
        self.frame_counter += 1

        now = time.time()
        dt = now - self.last_fps_time
        if dt >= 0.4:
            self.fps_value = self.frame_counter / dt
            self.frame_counter = 0
            self.last_fps_time = now
            self.lbl_fps.config(text=f"{self.fps_value:.1f} FPS")

        live_mode = self.seg_mode_var.get()
        if live_mode == "grabcut":
            live_mode = "auto"

        self._analyze_and_display(frame, mode=live_mode, is_live=True)
        self.root.after(25, self._camera_loop)

    def calibrate_background(self):
        if self.current_raw_bgr is None:
            messagebox.showinfo(
                "Kalibrasi Background",
                "Nyalakan kamera pada alas/meja kosong dulu, lalu klik 'Set BG'.",
            )
            return
        self.bg_frame = self.current_raw_bgr.copy()
        self._select_mode("bg_diff")
        self.lbl_fps.config(text="BG Tersimpan")

    def capture_and_grabcut(self):
        if self.current_raw_bgr is None:
            messagebox.showinfo("Info", "Belum ada frame kamera atau gambar untuk ditangkap.")
            return
        frame = self.current_raw_bgr.copy()
        if self.camera_running:
            self.stop_camera()
        self.current_alpha_mask = None
        self.prob_history.clear()
        self.seg_mode_var.set("grabcut")
        self._sync_mode_pills()
        self.lbl_source.config(text="Tangkapan Kamera · GrabCut")
        self._analyze_and_display(frame, mode="grabcut", is_live=False, record_log=True)

    # ---------- Static Image Upload & Dataset Demo ----------
    def upload_image(self):
        path = filedialog.askopenfilename(
            title="Pilih Foto Ikan",
            filetypes=[("Gambar", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Semua File", "*.*")],
        )
        if path:
            self.load_image_file(Path(path))

    def test_random_dataset(self):
        candidates = []
        target_dir = DATASET_SAM_DIR if DATASET_SAM_DIR.exists() else DATASET_RAW_DIR
        if target_dir.exists():
            for cls in CLASS_NAMES:
                cls_dir = target_dir / cls
                if cls_dir.exists():
                    candidates.extend(
                        p for p in cls_dir.glob("*")
                        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
                    )
        if not candidates:
            messagebox.showwarning("Dataset Kosong", "Tidak ditemukan foto di folder dataset.")
            return
        self.load_image_file(random.choice(candidates))

    def load_image_file(self, image_path: Path):
        if self.camera_running:
            self.stop_camera()
        raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            messagebox.showerror("Gagal Membaca", f"File tidak dapat dibuka:\n{image_path}")
            return

        self.prob_history.clear()
        self.current_source_name = image_path.name

        if raw.ndim == 3 and raw.shape[2] == 4:
            bgr = resize_longest_side(raw[:, :, :3], 1200)
            alpha = cv2.resize(raw[:, :, 3], (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
            self.current_raw_bgr = bgr
            self.current_alpha_mask = alpha > 0
            self.seg_mode_var.set("full")
            self._sync_mode_pills()
            self.lbl_source.config(text=f"{short_name(image_path.name)} · PNG Alpha")
            self.lbl_fps.config(text="Alpha Mask")
            self._analyze_and_display(
                bgr, mode="full", alpha_mask=self.current_alpha_mask, is_live=False, record_log=True
            )
        else:
            bgr = raw if raw.ndim == 3 else cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
            bgr = resize_longest_side(bgr, 1200)
            self.current_raw_bgr = bgr
            self.current_alpha_mask = None
            self.seg_mode_var.set("grabcut")
            self._sync_mode_pills()
            self.lbl_source.config(text=f"{short_name(image_path.name)} · GrabCut")
            self.lbl_fps.config(text="GrabCut")
            self._analyze_and_display(bgr, mode="grabcut", is_live=False, record_log=True)

    # ---------- Core Segmentation + 16-Feature SVM Inference ----------
    def _segment_frame(self, bgr, mode, roi=None, alpha_mask=None):
        h, w = bgr.shape[:2]
        if alpha_mask is not None and np.any(alpha_mask):
            ys, xs = np.where(alpha_mask)
            return alpha_mask, (
                int(xs.min()),
                int(ys.min()),
                int(xs.max() - xs.min() + 1),
                int(ys.max() - ys.min() + 1),
            )

        if mode == "full":
            if roi is not None:
                rx, ry, rw, rh = roi
                mask = np.zeros((h, w), dtype=bool)
                mask[ry : ry + rh, rx : rx + rw] = True
                return mask, roi
            mask = np.any(bgr > 8, axis=2)
            if not np.any(mask):
                mask = np.ones((h, w), dtype=bool)
            return mask, (0, 0, w, h)

        if mode == "bg_diff" and self.bg_frame is not None and self.bg_frame.shape == bgr.shape:
            return segment_fish_background_diff(bgr, self.bg_frame)
        if mode == "grabcut":
            return segment_fish_grabcut(bgr, roi=roi, iterations=4)
        return segment_fish_fast_auto(bgr, roi=roi)

    def _extract_model_features(self, bgr, mask):
        if self.feature_version == "hsv_glcm_hog_16":
            return extract_16_features_from_bgr_mask(bgr, mask)
        return extract_features_from_bgr_mask(bgr, mask)

    def _analyze_and_display(
        self, bgr, mode="auto", roi=None, alpha_mask=None, is_live=False, record_log=False
    ):
        mask, bbox = self._segment_frame(bgr, mode=mode, roi=roi, alpha_mask=alpha_mask)
        vis = bgr.copy()

        if alpha_mask is not None:
            vis = np.full_like(bgr, (20, 15, 12))
            vis[alpha_mask] = bgr[alpha_mask]

        if mask is None or int(np.sum(mask)) < 400:
            self._render_no_fish(vis, mode)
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

        if self.show_mask_var.get():
            overlay = vis.copy()
            overlay[mask] = (
                0.78 * overlay[mask].astype(np.float32)
                + 0.22 * np.array(info["bgr"], dtype=np.float32)
            ).astype(np.uint8)
            vis = overlay
            contours, _ = cv2.findContours(
                mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(vis, contours, -1, info["bgr"], 2, cv2.LINE_AA)

        if bbox is not None:
            x, y, bw, bh = bbox
            cv2.rectangle(vis, (x, y), (x + bw, y + bh), info["bgr"], 2, cv2.LINE_AA)
            badge = f"{info['display'].upper()}  {conf * 100:.1f}%"
            (tw, th), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
            by1 = max(0, y - th - 14)
            by2 = by1 + th + 12
            bx2 = min(vis.shape[1] - 1, x + tw + 18)
            cv2.rectangle(vis, (x, by1), (bx2, by2), info["bgr"], -1)
            cv2.putText(
                vis, badge, (x + 9, by2 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (12, 15, 20), 2, cv2.LINE_AA
            )

        self.current_annotated_bgr = vis
        self._show_bgr_on_canvas(vis)
        self._update_prediction_panel(pred_label, conf, probs, feats_dict, norm_dist)

        if record_log:
            self._append_log(self.current_source_name, pred_label, conf, feats_dict)

        return {"label": pred_label, "confidence": conf, "probabilities": probs, "features": feats_dict}

    def _render_no_fish(self, vis, mode):
        self.lbl_pred_title.config(text="Tidak Terdeteksi", fg=TEXT_SEC)
        self.lbl_pred_latin.config(
            text="Letakkan ikan di depan alas kosong" if mode == "bg_diff" else "Posisikan ikan di tengah frame"
        )
        self.lbl_pred_conf.config(text="Keyakinan —", fg=TEXT_DIM)
        for cls in CLASS_NAMES:
            self._set_prob_bar(cls, 0.0)
        for key, _t, _f in CORE_METRICS:
            self.feat_value_labels[key].config(text="—")
        self.hog_canvas.delete("all")
        self.lbl_hog_peak.config(text="—")

    def _update_prediction_panel(self, pred_label, conf, probs, features, norm_dist):
        info = FISH_INFO[pred_label]
        self.lbl_pred_title.config(text=info["display"], fg=info["color"])
        self.lbl_pred_latin.config(text=info["latin"])

        if conf >= 0.75 and norm_dist < 2.6:
            status, fg_c = "Tinggi", ACCENT_EMERALD
        elif conf >= 0.50:
            status, fg_c = "Sedang", ACCENT_AMBER
        else:
            status, fg_c = "Rendah", "#F87171"

        self.lbl_pred_conf.config(text=f"{conf * 100:.1f}%  ·  {status}", fg=fg_c)

        for cls in CLASS_NAMES:
            self._set_prob_bar(cls, probs.get(cls, 0.0))

        for key, _title, fmt in CORE_METRICS:
            val = features.get(key)
            if val is None and key.startswith("glcm_"):
                val = features.get(key.replace("glcm_", ""))
            self.feat_value_labels[key].config(text=fmt.format(val) if val is not None else "—")

        # Draw minimalist 8-bar HOG sparkline
        hog_vals = [float(features.get(f"hog_{i}", 0.0)) for i in range(8)]
        self._draw_hog_bars(hog_vals, info["color"])

    def _set_prob_bar(self, cls, prob):
        bar = self.prob_bars[cls]
        bar.delete("all")
        w = max(bar.winfo_width(), 120)
        h = max(bar.winfo_height(), 6)
        fill_w = int(round(w * max(0.0, min(1.0, prob))))
        if fill_w > 0:
            bar.create_rectangle(0, 0, fill_w, h, fill=FISH_INFO[cls]["color"], width=0)
        self.prob_labels[cls].config(text=f"{prob * 100:5.1f}%")

    def _draw_hog_bars(self, vals, accent):
        c = self.hog_canvas
        c.delete("all")
        w = max(c.winfo_width(), 240)
        h = max(c.winfo_height(), 34)
        vmax = max(vals) if any(vals) else 1.0
        peak_bin = int(np.argmax(vals))
        self.lbl_hog_peak.config(text=f"Bin {peak_bin} ({peak_bin * 22.5:.0f}°)")
        pad = 8
        slot = (w - 2 * pad) / 8.0
        for i, v in enumerate(vals):
            bh = max(2, int(round((v / vmax) * (h - 10))))
            x1 = pad + i * slot + 3
            x2 = pad + (i + 1) * slot - 3
            color = accent if i == peak_bin else "#334155"
            c.create_rectangle(x1, h - 4 - bh, x2, h - 4, fill=color, width=0)

    def _show_bgr_on_canvas(self, bgr):
        cw = max(self.canvas.winfo_width(), 640)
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

    # ---------- Mouse ROI Selection ----------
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
            x0, y0, event.x, event.y, outline="#F8FAFC", width=2, dash=(5, 3)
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
        self.seg_mode_var.set("grabcut")
        self._sync_mode_pills()
        self.lbl_fps.config(text=f"ROI {roi[2]}×{roi[3]}")
        self._analyze_and_display(
            self.current_raw_bgr, mode="grabcut", roi=roi, is_live=False, record_log=True
        )

    def _on_canvas_resize(self, _event):
        if self.current_annotated_bgr is not None and not self.camera_running:
            self._show_bgr_on_canvas(self.current_annotated_bgr)
        elif self.current_raw_bgr is None:
            self._draw_welcome_canvas()

    def _on_mode_change(self):
        if self.seg_mode_var.get() == "bg_diff" and self.bg_frame is None:
            self.lbl_fps.config(text="Set BG dulu")
        self._reprocess_static_if_needed()

    def _reprocess_static_if_needed(self):
        if not self.camera_running and self.current_raw_bgr is not None:
            self._analyze_and_display(
                self.current_raw_bgr,
                mode=self.seg_mode_var.get(),
                alpha_mask=self.current_alpha_mask if self.seg_mode_var.get() == "full" else None,
                is_live=False,
                record_log=False,
            )

    # ---------- Logging, Export & Retrain ----------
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
            0, f"{ts}  {label.upper():5s} {conf*100:5.1f}%  {short_name(source, 16)}"
        )

    def save_snapshot(self):
        if self.current_annotated_bgr is None:
            messagebox.showinfo("Simpan Hasil", "Belum ada hasil deteksi untuk disimpan.")
            return
        CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = CAPTURE_DIR / f"deteksi_{stamp}.png"
        cv2.imwrite(str(out_path), self.current_annotated_bgr)
        self.lbl_fps.config(text="Tersimpan")
        messagebox.showinfo("Berhasil Disimpan", f"Hasil disimpan ke:\n{out_path}")

    def export_history_csv(self):
        if not self.detection_log:
            messagebox.showinfo("Export CSV", "Belum ada riwayat deteksi.")
            return
        CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_csv = CAPTURE_DIR / f"riwayat_deteksi_{stamp}.csv"
        fieldnames = ["waktu", "sumber", "prediksi", "keyakinan", *(k for k, _, _ in CORE_METRICS)]
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.detection_log)
        messagebox.showinfo("Export Berhasil", f"Riwayat diekspor ke:\n{out_csv}")

    def retrain_model_async(self):
        self.btn_retrain.config(state=tk.DISABLED, text="Melatih ulang model SVM (16 fitur)...")

        def worker():
            try:
                import extract_hsv_glcm_8fitur
                import train_svm_model

                extract_hsv_glcm_8fitur.main()
                summary = train_svm_model.train_and_evaluate()
                self.model = MultiClassSVM.load_json(MODEL_PATH)
                self.feature_version = (self.model.metadata_ or {}).get("feature_version", "hsv_glcm_hog_16")
                acc = summary["best_config"]["cv5_full_acc"] * 100.0
                self.root.after(
                    0,
                    lambda: (
                        self._update_model_badge(),
                        self.btn_retrain.config(
                            state=tk.NORMAL, text="Latih Ulang Model dari Dataset"
                        ),
                        messagebox.showinfo(
                            "Pelatihan Selesai",
                            f"Model SVM 16-Fitur berhasil dilatih ulang!\n5-Fold CV: {acc:.2f}%",
                        ),
                    ),
                )
            except Exception as exc:
                self.root.after(
                    0,
                    lambda e=exc: (
                        self.btn_retrain.config(
                            state=tk.NORMAL, text="Latih Ulang Model dari Dataset"
                        ),
                        messagebox.showerror("Gagal Melatih", str(e)),
                    ),
                )

        threading.Thread(target=worker, daemon=True).start()

    def _on_close(self):
        self.stop_camera()
        self.root.destroy()


def main():
    root = tk.Tk()
    FishDetectorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
