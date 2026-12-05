# Pengecekan library inti sesuai requirements.txt (tanpa ketergantungan pandas/sklearn)

import cv2
import matplotlib
import numpy
import openpyxl
import PIL
from PIL import Image

print("Semua library inti project berhasil diimpor:")
print("  NumPy      :", numpy.__version__)
print("  OpenCV     :", cv2.__version__)
print("  OpenPyXL   :", openpyxl.__version__)
print("  Pillow     :", PIL.__version__)
print("  Matplotlib :", matplotlib.__version__)
try:
    import tkinter as tk
    print("  Tkinter    : tersedia (Tcl/Tk", tk.TclVersion, ")")
except Exception as exc:
    print("  Tkinter    : tidak tersedia (", exc, ")")
