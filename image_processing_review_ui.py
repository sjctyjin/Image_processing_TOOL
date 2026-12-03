#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interactive image-processing review UI for ROI/training images.

Features:
- Choose an image folder and browse images frame-by-frame.
- Preview original and processed images side-by-side.
- Tune threshold, Canny, Sobel, curvature, and grayscale level parameters.
- Save the current processed preview as a PNG.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from advanced_processing import ADVANCED_MODES, CONTROLS, advanced_processing, validate_advanced, PROCESSING_HELP

try:
    import cv2
except Exception as exc:  # pragma: no cover - depends on local OpenCV install.
    print("Could not import OpenCV (cv2).", file=sys.stderr)
    print(f"Reason: {exc}", file=sys.stderr)
    print("Try reinstalling it with:", file=sys.stderr)
    print("  python -m pip uninstall -y opencv-python opencv-contrib-python", file=sys.stderr)
    print("  python -m pip install opencv-python numpy", file=sys.stderr)
    raise SystemExit(1) from exc

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
except Exception as exc:  # pragma: no cover - depends on local Tk install.
    print("Could not import tkinter.", file=sys.stderr)
    print(f"Reason: {exc}", file=sys.stderr)
    raise SystemExit(1) from exc


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MODES = [
    "Original",
    "Grayscale",
    "Enhanced Grayscale",
    "Binary",
    "Otsu",
    "Adaptive Threshold",
    "Canny",
    "Sobel Magnitude",
    "Sobel X",
    "Sobel Y",
    "Laplacian",
    "Gradient Magnitude",
    "Gaussian Curvature",
    "Mean Curvature",
    "Gray Level Steps",
]

MODE_LABELS = {
    "Original": "原圖",
    "Grayscale": "灰階",
    "Enhanced Grayscale": "增強灰階",
    "Binary": "二值化",
    "Otsu": "Otsu 自動二值化",
    "Adaptive Threshold": "自適應二值化",
    "Canny": "Canny 邊緣",
    "Sobel Magnitude": "Sobel 強度",
    "Sobel X": "Sobel X",
    "Sobel Y": "Sobel Y",
    "Laplacian": "Laplacian",
    "Gradient Magnitude": "梯度強度",
    "Gaussian Curvature": "高斯曲率",
    "Mean Curvature": "平均曲率",
    "Gray Level Steps": "灰階階梯圖",
}
MODES.extend(ADVANCED_MODES)
MODE_LABELS.update(ADVANCED_MODES)
MODES.append('HSV Filter')
MODE_LABELS['HSV Filter']='HSV 色彩篩選'
MODES.append('Custom RGB')
MODE_LABELS['Custom RGB']='自訂 RGB 通道合成'
DISPLAY_MODES = [MODE_LABELS[mode] for mode in MODES]
MODE_FROM_LABEL = {label: mode for mode, label in MODE_LABELS.items()}

GRAY_MORPHOLOGY_OPTIONS = [
    "Defect Detail (Both)",
    "Dark Defects",
    "Bright Defects",
    "Erode",
    "Dilate",
    "None",
]
GRAY_MORPHOLOGY_LABELS = {
    "Defect Detail (Both)": "明暗瑕疵（建議）",
    "Dark Defects": "暗色瑕疵",
    "Bright Defects": "亮色瑕疵",
    "Erode": "侵蝕",
    "Dilate": "膨脹",
    "None": "關閉",
}
GRAY_MORPHOLOGY_FROM_LABEL = {label: mode for mode, label in GRAY_MORPHOLOGY_LABELS.items()}


@dataclass
class ProcessingParams:
    rgb_json: str = ""
    pin_band_sigma: float = 12.0
    pin_band_min: int = 60
    pin_margin: int = 7
    pin_smooth: float = 1.0
    pin_background: int = 31
    pin_abs: float = 12.0
    pin_relative: float = 0.15
    pin_area_min: int = 15
    pin_area_max: int = 250
    pin_circularity: float = 0.3
    pin_aspect: float = 2.0
    pin_output: int = 0
    pipeline_json: str = ""
    mode: str = "Binary"
    brightness: int = 0
    contrast: float = 1.0
    gamma: float = 1.0
    clahe_clip: float = 0.0
    clahe_tile: int = 8
    sharpen: float = 0.0
    blur: int = 0
    threshold: int = 128
    invert: bool = False
    adaptive_block: int = 31
    adaptive_c: int = 5
    canny_low: int = 50
    canny_high: int = 150
    sobel_ksize: int = 3
    sobel_gain: float = 1.0
    curvature_gain: float = 1.0
    gray_levels: int = 8
    gray_morphology: str = "Defect Detail (Both)"
    gray_morph_kernel: int = 9
    gray_morph_iterations: int = 1
    gray_morph_strength: float = 0.6
    feature_sigma: float = 1.0
    capped_mad: float = 2.0
    illum_sigma_x: float = 14.0
    illum_sigma_y: float = 48.0
    feature_sigma_max: float = 3.0
    tensor_rho: float = 4.0
    feature_energy: float = 2.0
    edge_left: int = 0
    edge_right: int = 100
    edge_top: int = 44
    edge_bottom: int = 48
    edge_min_gradient: float = 0.1
    edge_axis: int = 0
    edge_polarity: int = 0
    edge_inlier: float = 3.0
    edge_tolerance: float = 3.0


def odd_at_least(value: int, minimum: int = 1) -> int:
    value = max(minimum, int(value))
    if value % 2 == 0:
        value += 1
    return value


def cv_imread(path: Path) -> Optional[np.ndarray]:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    if Path(path).suffix.lower() in ('.tif','.tiff','.png'):
        raw=cv2.imdecode(data,cv2.IMREAD_UNCHANGED)
        if raw is not None and raw.dtype==np.uint16:
            from mono12_processing import decode12
            return decode12(raw)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def cv_imwrite(path: Path, image_bgr: np.ndarray) -> bool:
    ext = path.suffix or ".png"
    from mono12_processing import display8
    ok, encoded = cv2.imencode(ext, display8(image_bgr))
    if not ok:
        return False
    encoded.tofile(str(path))
    return True


def scan_images(folder: Path, recursive: bool) -> list[Path]:
    iterator = folder.rglob("*") if recursive else folder.glob("*")
    files = [p for p in iterator if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    return sorted(files, key=lambda p: str(p).lower())


def apply_enhancement(image_bgr: np.ndarray, params: ProcessingParams) -> np.ndarray:
    enhanced = image_bgr.copy()

    if abs(params.contrast - 1.0) > 1e-6 or params.brightness != 0:
        enhanced = cv2.convertScaleAbs(enhanced, alpha=float(params.contrast), beta=int(params.brightness))

    if abs(params.gamma - 1.0) > 1e-6:
        inv_gamma = 1.0 / max(float(params.gamma), 0.01)
        table = np.array([((i / 255.0) ** inv_gamma) * 255.0 for i in range(256)], dtype=np.uint8)
        enhanced = cv2.LUT(enhanced, table)

    if params.clahe_clip > 0:
        lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        tile = max(2, int(params.clahe_tile))
        clahe = cv2.createCLAHE(clipLimit=float(params.clahe_clip), tileGridSize=(tile, tile))
        l_channel = clahe.apply(l_channel)
        enhanced = cv2.cvtColor(cv2.merge((l_channel, a_channel, b_channel)), cv2.COLOR_LAB2BGR)

    if params.sharpen > 0:
        amount = float(params.sharpen)
        blurred = cv2.GaussianBlur(enhanced, (0, 0), 1.0)
        enhanced = cv2.addWeighted(enhanced, 1.0 + amount, blurred, -amount, 0)

    return enhanced


def preprocess_gray(image_bgr: np.ndarray, blur: int) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur = int(blur)
    if blur > 0:
        gray = cv2.GaussianBlur(gray, (odd_at_least(blur), odd_at_least(blur)), 0)
    return gray


def enhanced_grayscale(gray: np.ndarray, params: ProcessingParams) -> np.ndarray:
    """Enhance surface defects while retaining a natural grayscale appearance."""
    result = gray.copy()

    # Give this mode a useful, restrained default even when the general CLAHE
    # slider is zero. If CLAHE was explicitly enabled, it has already been
    # applied in LAB by apply_enhancement(), so do not apply it a second time.
    if params.clahe_clip <= 0:
        tile = max(2, int(params.clahe_tile))
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(tile, tile))
        result = clahe.apply(result)

    # Likewise, add only a mild default unsharp mask. The main sharpen slider
    # remains in full control whenever the user moves it above zero.
    if params.sharpen <= 0:
        smooth = cv2.GaussianBlur(result, (0, 0), 1.0)
        result = cv2.addWeighted(result, 1.25, smooth, -0.25, 0)

    operation = params.gray_morphology
    strength = max(0.0, float(params.gray_morph_strength))
    iterations = max(0, int(params.gray_morph_iterations))
    if operation == "None" or strength <= 0 or iterations <= 0:
        return result

    kernel_size = odd_at_least(params.gray_morph_kernel, 3)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    source = result

    if operation in {"Defect Detail (Both)", "Dark Defects", "Bright Defects"}:
        bright_detail = cv2.morphologyEx(
            source, cv2.MORPH_TOPHAT, kernel, iterations=iterations
        ).astype(np.float32)
        dark_detail = cv2.morphologyEx(
            source, cv2.MORPH_BLACKHAT, kernel, iterations=iterations
        ).astype(np.float32)
        values = source.astype(np.float32)
        if operation in {"Defect Detail (Both)", "Bright Defects"}:
            values += strength * bright_detail
        if operation in {"Defect Detail (Both)", "Dark Defects"}:
            values -= strength * dark_detail
        return np.clip(values, 0, 255).astype(np.uint8)

    morph_code = cv2.MORPH_ERODE if operation == "Erode" else cv2.MORPH_DILATE
    transformed = cv2.morphologyEx(source, morph_code, kernel, iterations=iterations)
    blend = min(strength, 1.0)
    return cv2.addWeighted(source, 1.0 - blend, transformed, blend, 0)


def to_bgr(gray: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def normalize_abs(values: np.ndarray, gain: float = 1.0) -> np.ndarray:
    values = np.abs(values.astype(np.float32)) * float(gain)
    max_value = float(np.percentile(values, 99.0))
    if max_value <= 1e-9:
        return np.zeros(values.shape, dtype=np.uint8)
    return np.clip(values * (255.0 / max_value), 0, 255).astype(np.uint8)


def visualize_signed(values: np.ndarray, gain: float = 1.0) -> np.ndarray:
    values = values.astype(np.float32) * float(gain)
    clip = float(np.percentile(np.abs(values), 99.0))
    if clip <= 1e-9:
        mapped = np.full(values.shape, 128, dtype=np.uint8)
    else:
        mapped = np.clip((values / clip) * 127.0 + 128.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(mapped, cv2.COLORMAP_TURBO)


def apply_processing(image_bgr: np.ndarray, params: ProcessingParams) -> np.ndarray:
    if params.pipeline_json:
        from dataclasses import replace
        from processing_layers import apply_layers
        from image_review_workspace import read_params
        import json
        if isinstance(json.loads(params.pipeline_json),dict):
            return apply_layers(image_bgr,params.pipeline_json,read_params,apply_processing,original=image_bgr)
        first=apply_processing(image_bgr,replace(params,pipeline_json=''))
        return apply_layers(first,params.pipeline_json,read_params,apply_processing,original=image_bgr)
    mode = params.mode
    if mode=='Custom RGB':
        from custom_rgb import process
        from image_review_workspace import read_params
        return process(image_bgr,params.rgb_json,read_params,apply_processing)
    if image_bgr.dtype==np.uint16:
        from mono12_processing import process12
        return process12(image_bgr,params)
    enhanced = apply_enhancement(image_bgr, params)
    gray = preprocess_gray(enhanced, params.blur)

    if mode in ADVANCED_MODES:
        return advanced_processing(gray, params)

    if mode == "Original":
        return enhanced
    if mode == "Grayscale":
        return to_bgr(gray)
    if mode == "Enhanced Grayscale":
        return to_bgr(enhanced_grayscale(gray, params))

    if mode == "Binary":
        flag = cv2.THRESH_BINARY_INV if params.invert else cv2.THRESH_BINARY
        _, result = cv2.threshold(gray, int(params.threshold), 255, flag)
        return to_bgr(result)

    if mode == "Otsu":
        flag = cv2.THRESH_BINARY_INV if params.invert else cv2.THRESH_BINARY
        _, result = cv2.threshold(gray, 0, 255, flag | cv2.THRESH_OTSU)
        return to_bgr(result)

    if mode == "Adaptive Threshold":
        block = odd_at_least(params.adaptive_block, 3)
        flag = cv2.THRESH_BINARY_INV if params.invert else cv2.THRESH_BINARY
        result = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            flag,
            block,
            int(params.adaptive_c),
        )
        return to_bgr(result)

    if mode == "Canny":
        edges = cv2.Canny(gray, int(params.canny_low), int(params.canny_high))
        return to_bgr(edges)

    sobel_ksize = odd_at_least(params.sobel_ksize, 1)
    sobel_ksize = min(sobel_ksize, 7)

    if mode in {"Sobel Magnitude", "Sobel X", "Sobel Y", "Gradient Magnitude"}:
        dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=sobel_ksize)
        dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=sobel_ksize)
        if mode == "Sobel X":
            return to_bgr(normalize_abs(dx, params.sobel_gain))
        if mode == "Sobel Y":
            return to_bgr(normalize_abs(dy, params.sobel_gain))
        magnitude = cv2.magnitude(dx, dy)
        return to_bgr(normalize_abs(magnitude, params.sobel_gain))

    if mode == "Laplacian":
        laplacian = cv2.Laplacian(gray, cv2.CV_32F, ksize=sobel_ksize)
        return to_bgr(normalize_abs(laplacian, params.sobel_gain))

    if mode == "Gray Level Steps":
        levels = max(2, int(params.gray_levels))
        step = 256.0 / float(levels)
        quantized = (np.floor(gray.astype(np.float32) / step) * step + step * 0.5)
        return to_bgr(np.clip(quantized, 0, 255).astype(np.uint8))

    if mode in {"Gaussian Curvature", "Mean Curvature"}:
        surface = gray.astype(np.float32) / 255.0
        fx = cv2.Sobel(surface, cv2.CV_32F, 1, 0, ksize=sobel_ksize)
        fy = cv2.Sobel(surface, cv2.CV_32F, 0, 1, ksize=sobel_ksize)
        fxx = cv2.Sobel(surface, cv2.CV_32F, 2, 0, ksize=sobel_ksize)
        fyy = cv2.Sobel(surface, cv2.CV_32F, 0, 2, ksize=sobel_ksize)
        fxy = cv2.Sobel(surface, cv2.CV_32F, 1, 1, ksize=sobel_ksize)
        denom = 1.0 + fx * fx + fy * fy
        if mode == "Gaussian Curvature":
            curvature = (fxx * fyy - fxy * fxy) / np.maximum(denom * denom, 1e-9)
        else:
            curvature = (
                (1.0 + fx * fx) * fyy
                - 2.0 * fx * fy * fxy
                + (1.0 + fy * fy) * fxx
            ) / np.maximum(2.0 * np.power(denom, 1.5), 1e-9)
        return visualize_signed(curvature, params.curvature_gain)

    return image_bgr.copy()


def fit_image(image_bgr: np.ndarray, max_width: int, max_height: int, zoom: float = 1.0) -> np.ndarray:
    height, width = image_bgr.shape[:2]
    scale = min(max_width / width, max_height / height, 1.0) * max(float(zoom), 0.05)
    if abs(scale - 1.0) < 1e-6:
        return image_bgr
    new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_NEAREST
    return cv2.resize(image_bgr, new_size, interpolation=interpolation)


def photo_from_bgr(image_bgr: np.ndarray) -> tk.PhotoImage:
    from mono12_processing import display8
    image_bgr=display8(image_bgr)
    ok, encoded = cv2.imencode(".png", image_bgr)
    if not ok:
        raise RuntimeError("Could not encode preview image.")
    data = base64.b64encode(encoded.tobytes()).decode("ascii")
    return tk.PhotoImage(data=data)


class ImageProcessingReviewUI:
    def __init__(self, root: tk.Tk, start_folder: Path):
        self.root = root
        self.root.title("影像處理參數檢視工具")
        self.root.geometry("1320x860")
        self.root.minsize(1040, 680)

        self.folder_var = tk.StringVar(value=str(start_folder))
        self.recursive_var = tk.BooleanVar(value=False)
        # Start in enhanced grayscale so the processed preview immediately
        # shows the natural-looking defect enhancement requested by the user.
        self.mode_var = tk.StringVar(value=MODE_LABELS["Enhanced Grayscale"])
        self.brightness_var = tk.IntVar(value=0)
        self.contrast_var = tk.DoubleVar(value=1.0)
        self.gamma_var = tk.DoubleVar(value=1.0)
        self.clahe_clip_var = tk.DoubleVar(value=0.0)
        self.clahe_tile_var = tk.IntVar(value=8)
        self.sharpen_var = tk.DoubleVar(value=0.0)
        self.blur_var = tk.IntVar(value=0)
        self.threshold_var = tk.IntVar(value=128)
        self.invert_var = tk.BooleanVar(value=False)
        self.adaptive_block_var = tk.IntVar(value=31)
        self.adaptive_c_var = tk.IntVar(value=5)
        self.canny_low_var = tk.IntVar(value=50)
        self.canny_high_var = tk.IntVar(value=150)
        self.sobel_ksize_var = tk.IntVar(value=3)
        self.sobel_gain_var = tk.DoubleVar(value=1.0)
        self.curvature_gain_var = tk.DoubleVar(value=1.0)
        self.gray_levels_var = tk.IntVar(value=8)
        self.gray_morphology_var = tk.StringVar(
            value=GRAY_MORPHOLOGY_LABELS["Defect Detail (Both)"]
        )
        self.gray_morph_kernel_var = tk.IntVar(value=9)
        self.gray_morph_iterations_var = tk.IntVar(value=1)
        self.gray_morph_strength_var = tk.DoubleVar(value=0.6)
        self.pipeline_json_var = tk.StringVar(value='')
        self.rgb_json_var = tk.StringVar(value='')
        for _label, key, default, _lo, _hi in CONTROLS:
            variable = tk.IntVar(value=default) if isinstance(default, int) else tk.DoubleVar(value=default)
            setattr(self, key + "_var", variable)
        self.zoom_var = tk.DoubleVar(value=1.0)

        self.images: list[Path] = []
        self.current_index = -1
        self.current_bgr: Optional[np.ndarray] = None
        self.current_processed_bgr: Optional[np.ndarray] = None
        self.update_after_id: Optional[str] = None
        self.original_photo: Optional[tk.PhotoImage] = None
        self.processed_photo: Optional[tk.PhotoImage] = None
        self.original_canvas: Optional[tk.Canvas] = None
        self.processed_canvas: Optional[tk.Canvas] = None
        self.zoom_anchor: Optional[dict[str, object]] = None

        self._build_ui()
        self._bind_events()
        self.reload_folder()

    def _build_ui(self) -> None:
        top = ttk.Frame(self.root, padding=8)
        top.pack(fill="x")

        ttk.Label(top, text="資料夾").pack(side="left")
        ttk.Entry(top, textvariable=self.folder_var).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(top, text="選擇", command=self.choose_folder).pack(side="left")
        ttk.Checkbutton(top, text="包含子資料夾", variable=self.recursive_var, command=self.reload_folder).pack(
            side="left", padx=8
        )
        ttk.Button(top, text="重新載入", command=self.reload_folder).pack(side="left")

        main = ttk.PanedWindow(self.root, orient="horizontal")
        main.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        left = ttk.Frame(main, padding=6)
        main.add(left, weight=1)
        center = ttk.Frame(main, padding=6)
        main.add(center, weight=5)
        right = ttk.Frame(main, padding=6)
        main.add(right, weight=2)
        right_content = self._make_scrollable_panel(right)

        ttk.Label(left, text="圖片清單").pack(anchor="w")
        list_frame = ttk.Frame(left)
        list_frame.pack(fill="both", expand=True)
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical")
        self.image_listbox = tk.Listbox(list_frame, exportselection=False)
        self.image_listbox.configure(yscrollcommand=scrollbar.set)
        scrollbar.configure(command=self.image_listbox.yview)
        self.image_listbox.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        nav = ttk.Frame(left)
        nav.pack(fill="x", pady=(8, 0))
        ttk.Button(nav, text="上一張", command=self.prev_image).pack(side="left", fill="x", expand=True)
        ttk.Button(nav, text="下一張", command=self.next_image).pack(side="left", fill="x", expand=True, padx=(6, 0))

        self.status_var = tk.StringVar(value="")
        ttk.Label(left, textvariable=self.status_var, wraplength=260).pack(anchor="w", pady=(8, 0))

        preview_header = ttk.Frame(center)
        preview_header.pack(fill="x")
        ttk.Label(preview_header, text="原圖").pack(side="left", expand=True)
        ttk.Label(preview_header, text="處理結果").pack(side="left", expand=True)

        preview = ttk.Frame(center)
        preview.pack(fill="both", expand=True, pady=(6, 0))
        self.original_canvas = self._make_image_canvas(preview)
        self.original_canvas.master.pack(side="left", fill="both", expand=True, padx=(0, 4))
        self.processed_canvas = self._make_image_canvas(preview)
        self.processed_canvas.master.pack(side="left", fill="both", expand=True, padx=(4, 0))

        ttk.Label(right_content, text="影像處理").pack(anchor="w")
        self.mode_combobox = ttk.Combobox(
            right_content,
            textvariable=self.mode_var,
            values=DISPLAY_MODES,
            state="readonly",
            height=len(DISPLAY_MODES),
        )
        self.mode_combobox.pack(fill="x", pady=(4, 8))
        self.mode_combobox.bind("<<ComboboxSelected>>", lambda _event: self.schedule_update(delay_ms=1))

        ttk.Label(right_content, text="影像強化").pack(anchor="w", pady=(4, 0))
        self._add_slider(right_content, "亮度", self.brightness_var, -100, 100)
        self._add_slider(right_content, "對比", self.contrast_var, 0.1, 3.0, resolution=0.05)
        self._add_slider(right_content, "Gamma", self.gamma_var, 0.2, 3.0, resolution=0.05)
        self._add_slider(right_content, "CLAHE 局部對比", self.clahe_clip_var, 0.0, 8.0, resolution=0.1)
        self._add_slider(right_content, "CLAHE 區塊", self.clahe_tile_var, 2, 32)
        self._add_slider(right_content, "銳化", self.sharpen_var, 0.0, 3.0, resolution=0.05)

        ttk.Label(right_content, text="增強灰階瑕疵強化").pack(anchor="w", pady=(8, 0))
        ttk.Combobox(
            right_content,
            textvariable=self.gray_morphology_var,
            values=[GRAY_MORPHOLOGY_LABELS[item] for item in GRAY_MORPHOLOGY_OPTIONS],
            state="readonly",
        ).pack(fill="x", pady=(4, 4))
        self._add_slider(right_content, "形態學核心", self.gray_morph_kernel_var, 3, 31)
        self._add_slider(right_content, "處理次數", self.gray_morph_iterations_var, 0, 4)
        self._add_slider(
            right_content, "瑕疵強度", self.gray_morph_strength_var, 0.0, 2.0, resolution=0.05
        )

        ttk.Label(right_content, text="處理參數").pack(anchor="w", pady=(8, 0))
        self._add_slider(right_content, "高斯模糊", self.blur_var, 0, 31)
        self._add_slider(right_content, "二值化門檻", self.threshold_var, 0, 255)
        ttk.Checkbutton(right_content, text="二值化反相", variable=self.invert_var, command=self.schedule_update).pack(
            anchor="w", pady=(0, 8)
        )
        self._add_slider(right_content, "自適應區塊", self.adaptive_block_var, 3, 101)
        self._add_slider(right_content, "自適應 C 值", self.adaptive_c_var, -30, 30)
        self._add_slider(right_content, "Canny 低門檻", self.canny_low_var, 0, 255)
        self._add_slider(right_content, "Canny 高門檻", self.canny_high_var, 0, 255)
        self._add_slider(right_content, "Sobel Kernel", self.sobel_ksize_var, 1, 7)
        self._add_slider(right_content, "Sobel 增益", self.sobel_gain_var, 0.1, 10.0, resolution=0.1)
        self._add_slider(right_content, "曲率增益", self.curvature_gain_var, 0.1, 20.0, resolution=0.1)
        self._add_slider(right_content, "灰階階數", self.gray_levels_var, 2, 32)
        self._add_slider(right_content, "預覽縮放", self.zoom_var, 0.25, 8.0, resolution=0.05)

        ttk.Label(right_content, text="幾何特徵／邊界 ROI（百分比）").pack(anchor="w", pady=(8, 0))
        for label, key, default, lo, hi in CONTROLS:
            self._add_slider(right_content, label, getattr(self, key + "_var"), lo, hi, resolution=1 if isinstance(default, int) else .1)
        ttk.Label(right_content, text=PROCESSING_HELP + '\nRANSAC 紅點僅表示偏離；診斷圖不宜當訓練圖。', wraplength=260).pack(fill="x")
        actions = ttk.Frame(right_content)
        actions.pack(fill="x", pady=(10, 0))
        ttk.Button(actions, text="儲存處理後 PNG", command=self.save_processed).pack(fill="x")
        ttk.Button(actions, text="儲存參數 JSON", command=self.save_params).pack(fill="x", pady=(6, 0))

        hint = (
            "操作：左右鍵切換圖片，Ctrl+S 儲存處理圖。"
            "滑鼠在圖片上滾輪可放大/縮小，左鍵按住可拖曳平移。"
            "曲率模式會用顏色表示正負值。"
        )
        ttk.Label(right_content, text=hint, wraplength=260).pack(anchor="w", pady=(10, 0))

    def _make_scrollable_panel(self, parent: ttk.Frame) -> ttk.Frame:
        canvas = tk.Canvas(parent, highlightthickness=0)
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        content = ttk.Frame(canvas)
        window_id = canvas.create_window((0, 0), window=content, anchor="nw")

        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        def update_scrollregion(_event: tk.Event) -> None:
            canvas.configure(scrollregion=canvas.bbox("all"))

        def update_width(event: tk.Event) -> None:
            canvas.itemconfigure(window_id, width=event.width)

        content.bind("<Configure>", update_scrollregion)
        canvas.bind("<Configure>", update_width)
        return content

    def _make_image_canvas(self, parent: ttk.Frame) -> tk.Canvas:
        frame = ttk.Frame(parent)
        canvas = tk.Canvas(frame, background="#1f1f1f", highlightthickness=0)
        x_scrollbar = ttk.Scrollbar(frame, orient="horizontal", command=canvas.xview)
        y_scrollbar = ttk.Scrollbar(frame, orient="vertical", command=canvas.yview)
        canvas.configure(xscrollcommand=x_scrollbar.set, yscrollcommand=y_scrollbar.set)
        canvas.grid(row=0, column=0, sticky="nsew")
        y_scrollbar.grid(row=0, column=1, sticky="ns")
        x_scrollbar.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        self._bind_canvas_mouse(canvas)
        return canvas

    def _bind_canvas_mouse(self, canvas: tk.Canvas) -> None:
        canvas.bind("<ButtonPress-1>", self.on_canvas_press)
        canvas.bind("<B1-Motion>", self.on_canvas_drag)
        canvas.bind("<MouseWheel>", self.on_canvas_wheel)
        canvas.bind("<Button-4>", self.on_canvas_wheel)
        canvas.bind("<Button-5>", self.on_canvas_wheel)
        canvas.configure(cursor="fleur")

    def _add_slider(
        self,
        parent: ttk.Frame,
        label: str,
        variable: tk.Variable,
        from_: float,
        to: float,
        resolution: float = 1.0,
    ) -> None:
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=3)
        ttk.Label(row, text=label).pack(side="left")
        ttk.Label(row, textvariable=variable, width=7, anchor="e").pack(side="right")
        scale = ttk.Scale(row, variable=variable, from_=from_, to=to, command=lambda _value: self.schedule_update())
        scale.pack(fill="x", pady=(2, 0))
        if resolution != 1.0:
            variable.trace_add("write", lambda *_args: self.schedule_update())

    def _bind_events(self) -> None:
        self.image_listbox.bind("<<ListboxSelect>>", self.on_list_select)
        self.mode_var.trace_add("write", lambda *_args: self.schedule_update())
        self.gray_morphology_var.trace_add("write", lambda *_args: self.schedule_update())
        self.invert_var.trace_add("write", lambda *_args: self.schedule_update())
        self.root.bind("<Left>", lambda _event: self.prev_image())
        self.root.bind("<Right>", lambda _event: self.next_image())
        self.root.bind("<Control-s>", lambda _event: self.save_processed())
        self.root.bind("<Configure>", lambda _event: self.schedule_update(delay_ms=250))

    def params(self) -> ProcessingParams:
        mode = MODE_FROM_LABEL.get(self.mode_var.get(), self.mode_var.get())
        return ProcessingParams(
            **{key:type(default)(getattr(self,key+'_var').get()) for _,key,default,_,_ in CONTROLS if key.startswith('pin_')},
            pipeline_json=self.pipeline_json_var.get(),
            rgb_json=self.rgb_json_var.get(),
            mode=mode,
            brightness=int(self.brightness_var.get()),
            contrast=float(self.contrast_var.get()),
            gamma=float(self.gamma_var.get()),
            clahe_clip=float(self.clahe_clip_var.get()),
            clahe_tile=int(self.clahe_tile_var.get()),
            sharpen=float(self.sharpen_var.get()),
            blur=int(self.blur_var.get()),
            threshold=int(self.threshold_var.get()),
            invert=bool(self.invert_var.get()),
            adaptive_block=odd_at_least(int(self.adaptive_block_var.get()), 3),
            adaptive_c=int(self.adaptive_c_var.get()),
            canny_low=int(self.canny_low_var.get()),
            canny_high=int(self.canny_high_var.get()),
            sobel_ksize=odd_at_least(int(self.sobel_ksize_var.get()), 1),
            sobel_gain=float(self.sobel_gain_var.get()),
            curvature_gain=float(self.curvature_gain_var.get()),
            gray_levels=int(self.gray_levels_var.get()),
            feature_sigma=float(self.feature_sigma_var.get()),
            capped_mad=float(self.capped_mad_var.get()),
            illum_sigma_x=float(self.illum_sigma_x_var.get()),
            illum_sigma_y=float(self.illum_sigma_y_var.get()),
            feature_sigma_max=float(self.feature_sigma_max_var.get()),
            tensor_rho=float(self.tensor_rho_var.get()),
            feature_energy=float(self.feature_energy_var.get()),
            edge_left=int(self.edge_left_var.get()),
            edge_right=int(self.edge_right_var.get()),
            edge_top=int(self.edge_top_var.get()),
            edge_min_gradient=float(self.edge_min_gradient_var.get()),
            edge_bottom=int(self.edge_bottom_var.get()),
            edge_axis=int(self.edge_axis_var.get()),
            edge_polarity=int(self.edge_polarity_var.get()),
            edge_inlier=float(self.edge_inlier_var.get()),
            edge_tolerance=float(self.edge_tolerance_var.get()),
            gray_morphology=GRAY_MORPHOLOGY_FROM_LABEL.get(
                self.gray_morphology_var.get(), self.gray_morphology_var.get()
            ),
            gray_morph_kernel=odd_at_least(int(self.gray_morph_kernel_var.get()), 3),
            gray_morph_iterations=int(self.gray_morph_iterations_var.get()),
            gray_morph_strength=float(self.gray_morph_strength_var.get()),
        )

    def choose_folder(self) -> None:
        selected = filedialog.askdirectory(initialdir=self.folder_var.get() or str(Path.cwd()))
        if selected:
            self.folder_var.set(selected)
            self.reload_folder()

    def reload_folder(self) -> None:
        folder = Path(self.folder_var.get()).expanduser()
        if not folder.exists() or not folder.is_dir():
            self.status_var.set(f"找不到資料夾：{folder}")
            return

        self.images = scan_images(folder, self.recursive_var.get())
        self.image_listbox.delete(0, tk.END)
        for path in self.images:
            label = path.name if path.parent == folder else str(path.relative_to(folder))
            self.image_listbox.insert(tk.END, label)

        if not self.images:
            self.current_index = -1
            self.current_bgr = None
            self.status_var.set("找不到圖片檔。")
            self._clear_canvas(self.original_canvas)
            self._clear_canvas(self.processed_canvas)
            return

        self.current_index = 0
        self.image_listbox.selection_set(0)
        self.image_listbox.activate(0)
        self.load_current_image()

    def on_list_select(self, _event: tk.Event) -> None:
        selection = self.image_listbox.curselection()
        if not selection:
            return
        self.current_index = int(selection[0])
        self.load_current_image()

    def prev_image(self) -> None:
        if not self.images:
            return
        self.current_index = max(0, self.current_index - 1)
        self.select_current_in_list()
        self.load_current_image()

    def next_image(self) -> None:
        if not self.images:
            return
        self.current_index = min(len(self.images) - 1, self.current_index + 1)
        self.select_current_in_list()
        self.load_current_image()

    def select_current_in_list(self) -> None:
        self.image_listbox.selection_clear(0, tk.END)
        self.image_listbox.selection_set(self.current_index)
        self.image_listbox.activate(self.current_index)
        self.image_listbox.see(self.current_index)

    def load_current_image(self) -> None:
        if self.current_index < 0 or self.current_index >= len(self.images):
            return
        path = self.images[self.current_index]
        image = cv_imread(path)
        if image is None:
            self.status_var.set(f"無法讀取：{path.name}")
            return
        self.current_bgr = image
        h, w = image.shape[:2]
        self.status_var.set(f"{self.current_index + 1}/{len(self.images)}  {path.name}  {w}x{h}")
        self.schedule_update(delay_ms=1)

    def schedule_update(self, delay_ms: int = 80) -> None:
        if self.update_after_id is not None:
            self.root.after_cancel(self.update_after_id)
        self.update_after_id = self.root.after(delay_ms, self.update_preview)

    def update_preview(self) -> None:
        self.update_after_id = None
        if self.current_bgr is None:
            return
        try:
            processed = apply_processing(self.current_bgr, self.params())
        except Exception as exc:
            self.status_var.set(f"處理錯誤：{exc}")
            return
        self.current_processed_bgr = processed

        zoom = float(self.zoom_var.get())
        original_fit = self._fit_for_canvas(self.current_bgr, self.original_canvas, zoom)
        processed_fit = self._fit_for_canvas(processed, self.processed_canvas, zoom)
        self.original_photo = photo_from_bgr(original_fit)
        self.processed_photo = photo_from_bgr(processed_fit)
        self._draw_on_canvas(self.original_canvas, self.original_photo)
        self._draw_on_canvas(self.processed_canvas, self.processed_photo)
        self._apply_zoom_anchor()

    def _fit_for_canvas(self, image_bgr: np.ndarray, canvas: Optional[tk.Canvas], zoom: float) -> np.ndarray:
        if canvas is None:
            return fit_image(image_bgr, 560, 620, zoom)
        width = max(canvas.winfo_width() - 4, 120)
        height = max(canvas.winfo_height() - 4, 120)
        return fit_image(image_bgr, width, height, zoom)

    def _draw_on_canvas(self, canvas: Optional[tk.Canvas], photo: tk.PhotoImage) -> None:
        if canvas is None:
            return
        canvas.delete("all")
        canvas.create_image(0, 0, image=photo, anchor="nw")
        canvas.configure(scrollregion=(0, 0, photo.width(), photo.height()))

    def _apply_zoom_anchor(self) -> None:
        if self.zoom_anchor is None:
            return
        canvas = self.zoom_anchor.get("canvas")
        if not isinstance(canvas, tk.Canvas):
            self.zoom_anchor = None
            return
        photo = self.original_photo if canvas is self.original_canvas else self.processed_photo
        if photo is None:
            self.zoom_anchor = None
            return

        old_w = max(float(self.zoom_anchor.get("old_w", 1.0)), 1.0)
        old_h = max(float(self.zoom_anchor.get("old_h", 1.0)), 1.0)
        img_x = float(self.zoom_anchor.get("img_x", 0.0))
        img_y = float(self.zoom_anchor.get("img_y", 0.0))
        pointer_x = float(self.zoom_anchor.get("pointer_x", 0.0))
        pointer_y = float(self.zoom_anchor.get("pointer_y", 0.0))
        new_w = max(float(photo.width()), 1.0)
        new_h = max(float(photo.height()), 1.0)

        target_x = img_x * (new_w / old_w) - pointer_x
        target_y = img_y * (new_h / old_h) - pointer_y
        canvas.xview_moveto(max(0.0, min(target_x / new_w, 1.0)))
        canvas.yview_moveto(max(0.0, min(target_y / new_h, 1.0)))
        self.zoom_anchor = None

    def _clear_canvas(self, canvas: Optional[tk.Canvas]) -> None:
        if canvas is None:
            return
        canvas.delete("all")
        canvas.configure(scrollregion=(0, 0, 0, 0))

    def on_canvas_press(self, event: tk.Event) -> None:
        canvas = event.widget
        if isinstance(canvas, tk.Canvas):
            canvas.scan_mark(event.x, event.y)

    def on_canvas_drag(self, event: tk.Event) -> None:
        canvas = event.widget
        if isinstance(canvas, tk.Canvas):
            canvas.scan_dragto(event.x, event.y, gain=1)

    def on_canvas_wheel(self, event: tk.Event) -> str:
        canvas = event.widget
        if not isinstance(canvas, tk.Canvas):
            return "break"

        current_photo = self.original_photo if canvas is self.original_canvas else self.processed_photo
        if current_photo is not None:
            self.zoom_anchor = {
                "canvas": canvas,
                "pointer_x": event.x,
                "pointer_y": event.y,
                "img_x": canvas.canvasx(event.x),
                "img_y": canvas.canvasy(event.y),
                "old_w": current_photo.width(),
                "old_h": current_photo.height(),
            }

        delta = getattr(event, "delta", 0)
        if delta > 0 or getattr(event, "num", None) == 4:
            factor = 1.15
        else:
            factor = 1.0 / 1.15
        new_zoom = max(0.25, min(8.0, float(self.zoom_var.get()) * factor))
        self.zoom_var.set(round(new_zoom, 3))
        self.schedule_update(delay_ms=1)
        return "break"

    def save_processed(self) -> None:
        if self.current_processed_bgr is None or not self.images:
            messagebox.showinfo("儲存", "目前沒有可儲存的處理結果。")
            return
        source = self.images[self.current_index]
        default_name = f"{source.stem}_{safe_filename(self.mode_var.get())}.png"
        path = filedialog.asksaveasfilename(
            initialdir=str(source.parent),
            initialfile=default_name,
            defaultextension=".png",
            filetypes=[("PNG 圖片", "*.png"), ("所有檔案", "*.*")],
        )
        if not path:
            return
        ok = cv_imwrite(Path(path), self.current_processed_bgr)
        if ok:
            self.status_var.set(f"已儲存：{path}")
        else:
            messagebox.showerror("儲存失敗", f"無法儲存：{path}")

    def save_params(self) -> None:
        if not self.images:
            return
        source = self.images[self.current_index]
        default_name = f"{source.stem}_{safe_filename(self.mode_var.get())}_params.json"
        path = filedialog.asksaveasfilename(
            initialdir=str(source.parent),
            initialfile=default_name,
            defaultextension=".json",
            filetypes=[("JSON", "*.json"), ("所有檔案", "*.*")],
        )
        if not path:
            return
        data = asdict(self.params())
        data["source_image"] = str(source)
        data["display_mode"] = self.mode_var.get()
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
        self.status_var.set(f"已儲存參數：{path}")


def safe_filename(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in text).strip("_")


def run_self_test(image_path: Path) -> int:
    image = cv_imread(image_path)
    if image is None:
        print(f"Could not read image: {image_path}", file=sys.stderr)
        return 2
    for mode in MODES:
        params = ProcessingParams(mode=mode)
        output = apply_processing(image, params)
        if output.shape[:2] != image.shape[:2]:
            print(f"Shape mismatch in mode {mode}", file=sys.stderr)
            return 1
    print(f"Self-test OK: {len(MODES)} modes processed.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Interactive image processing review UI.")
    default_folder = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
    parser.add_argument("--folder", type=Path, default=default_folder)
    parser.add_argument("--verify-package", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--self-test", type=Path, help="Run processing modes on one image and exit.")
    args = parser.parse_args()

    if args.verify_package:
        from image_review_workspace import verify_packaged_app
        return verify_packaged_app(args.verify_package)

    if args.self_test:
        return run_self_test(args.self_test)

    root = tk.Tk()
    from image_review_workspace import ReviewUI
    ReviewUI(root, args.folder.resolve())
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
