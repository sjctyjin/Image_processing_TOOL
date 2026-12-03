"""Directional background subtraction for review layers."""
import cv2
import numpy as np

KERNEL_LEN = 27
KERNEL_SIGMA = 9.0
PRE_SMOOTH_SIGMA = 0.8
HP_BLUR_SIGMA = 3.0
COH_THRESHOLD = 0.15
LOG_FLOOR = 30.0
METAL_MASK_FLOOR = 200.0
EDGE_REJECT_MULT = 9.0
BG_GATE_LO = 60.0
BG_GATE_SPAN = 100.0
DISPLAY_SPAN = 0.22

def clean_1d_alongsub(g12: np.ndarray, *, native12=False) -> tuple[np.ndarray, float, float, bool]:
    """Suppress directional hairline grain in log space while keeping defects."""
    h, w = g12.shape
    log_g = np.log(np.maximum(g12, LOG_FLOOR))
    log_sm = cv2.GaussianBlur(log_g, (0, 0), PRE_SMOOTH_SIGMA)

    half = cv2.resize(log_sm, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
    hp = half - cv2.GaussianBlur(half, (0, 0), HP_BLUR_SIGMA)
    ix = cv2.Sobel(hp, cv2.CV_32F, 1, 0, ksize=3)
    iy = cv2.Sobel(hp, cv2.CV_32F, 0, 1, ksize=3)

    mask_m = half > np.log(METAL_MASK_FLOOR)
    if int(mask_m.sum()) > 200:
        gmag2 = ix * ix + iy * iy
        med_e = float(np.median(gmag2[mask_m]))
        grain_m = mask_m & (gmag2 <= med_e * EDGE_REJECT_MULT)
        if int(grain_m.sum()) < 200:
            grain_m = mask_m
        sxx = float((ix[grain_m] ** 2).mean())
        syy = float((iy[grain_m] ** 2).mean())
        sxy = float((ix[grain_m] * iy[grain_m]).mean())
        energy = sxx + syy
        coh = float(np.sqrt((sxx - syy) ** 2 + 4.0 * sxy * sxy) / max(energy, 1e-12))
        grad_ang = 0.5 * np.arctan2(2.0 * sxy, sxx - syy)
        theta_s = grad_ang + np.pi / 2.0
    else:
        coh = 0.0
        theta_s = np.pi / 2.0

    if coh >= COH_THRESHOLD:
        half_len = KERNEL_LEN // 2
        t_vals = np.linspace(-half_len, half_len, KERNEL_LEN)
        w1d = np.exp(-0.5 * (t_vals / KERNEL_SIGMA) ** 2)
        kern = np.zeros((KERNEL_LEN, KERNEL_LEN), dtype=np.float32)
        c = half_len
        cos_t = np.cos(theta_s)
        sin_t = np.sin(theta_s)
        for dt, wt in zip(t_vals, w1d):
            fx = c + dt * cos_t
            fy = c + dt * sin_t
            x0, y0 = int(np.floor(fx)), int(np.floor(fy))
            dx, dy = fx - x0, fy - y0
            for oy, wy in ((0, 1.0 - dy), (1, dy)):
                for ox, wx in ((0, 1.0 - dx), (1, dx)):
                    xx, yy = x0 + ox, y0 + oy
                    if 0 <= xx < KERNEL_LEN and 0 <= yy < KERNEL_LEN:
                        kern[yy, xx] += float(wt * wx * wy)
        kern /= float(kern.sum())
        bg = cv2.filter2D(log_sm, cv2.CV_32F, kern, borderType=cv2.BORDER_REFLECT)
        used_1d = True
    else:
        bg = cv2.GaussianBlur(log_sm, (0, 0), KERNEL_SIGMA)
        used_1d = False

    w_bg = np.clip((g12 - BG_GATE_LO) / BG_GATE_SPAN, 0.0, 1.0)
    clean = w_bg * (log_sm - bg)
    out = np.clip(np.rint((clean / DISPLAY_SPAN + 1.0) * 127.5), 0, 255).astype(np.uint8)
    if native12:out=np.clip(np.rint((clean/DISPLAY_SPAN+1)*2047.5),0,4095).astype(np.uint16)
    return out, float(np.degrees(theta_s)), coh, used_1d
