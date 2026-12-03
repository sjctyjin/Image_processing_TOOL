import cv2
import numpy as np


def _make_1d_kernel(theta: float, length: int, sigma: float) -> np.ndarray:
    c = length // 2
    t = np.linspace(-c, c, length)
    w1d = np.exp(-0.5 * (t / sigma) ** 2)
    kern = np.zeros((length, length), dtype=np.float32)
    ct, st = np.cos(theta), np.sin(theta)
    for dt, wt in zip(t, w1d, strict=True):
        fx, fy = c + dt * ct, c + dt * st
        x0, y0 = int(np.floor(fx)), int(np.floor(fy))
        dx, dy = fx - x0, fy - y0
        for oy, wy in ((0, 1.0 - dy), (1, dy)):
            for ox, wx in ((0, 1.0 - dx), (1, dx)):
                xx, yy = x0 + ox, y0 + oy
                if 0 <= xx < length and 0 <= yy < length:
                    kern[yy, xx] += float(wt * wx * wy)
    kern /= float(kern.sum())
    return kern


def capped_1d_alongsub(
    g12: np.ndarray,
    *,
    illum_sigma_x: float = 14.0,
    illum_sigma_y: float = 48.0,
    cap_mad: float = 2.0,
    kernel_len: int = 27,
    kernel_sigma: float = 9.0,
    pre_smooth_sigma: float = 0.8,
    hp_blur_sigma: float = 3.0,
    coh_threshold: float = 0.15,
    log_floor: float = 30.0,
    metal_mask_floor: float = 200.0,
    edge_reject_mult: float = 9.0,
    bg_gate_lo: float = 60.0,
    bg_gate_span: float = 100.0,
    display_span: float = 0.22,
    native12: bool = False,
) -> tuple[np.ndarray, float, float, float, bool]:
    """g12: 2D float32 (0..4095) -> (uint8_out, theta_deg, coherence, mad, used_1d)."""
    h, w = g12.shape
    log_sm = cv2.GaussianBlur(np.log(np.maximum(g12, log_floor)), (0, 0), pre_smooth_sigma)

    # 1. 半解析度高通結構張量估算髮絲方向與一致性
    half = cv2.resize(log_sm, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
    hp = half - cv2.GaussianBlur(half, (0, 0), hp_blur_sigma)
    ix = cv2.Sobel(hp, cv2.CV_32F, 1, 0, ksize=3)
    iy = cv2.Sobel(hp, cv2.CV_32F, 0, 1, ksize=3)
    mask_m = half > np.log(metal_mask_floor)
    if int(mask_m.sum()) > 200:
        gmag2 = ix * ix + iy * iy
        grain_m = mask_m & (gmag2 <= float(np.median(gmag2[mask_m])) * edge_reject_mult)
        if int(grain_m.sum()) < 200:
            grain_m = mask_m
        sxx, syy = float((ix[grain_m] ** 2).mean()), float((iy[grain_m] ** 2).mean())
        sxy = float((ix[grain_m] * iy[grain_m]).mean())
        coh = float(np.hypot(sxx - syy, 2.0 * sxy) / max(sxx + syy, 1e-12))
        theta_s = 0.5 * np.arctan2(2.0 * sxy, sxx - syy) + np.pi / 2.0
    else:
        coh, theta_s = 0.0, np.pi / 2.0

    # 2. 先用 1/4 縮圖大尺度非等向模糊扣掉垂直亮燈帶
    small = cv2.resize(log_sm, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    bg_small = cv2.GaussianBlur(small, (0, 0), sigmaX=illum_sigma_x / 4.0, sigmaY=illum_sigma_y / 4.0)
    bg_illum = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    flat = log_sm - bg_illum

    # 3. 沿髮絲方向估算平行成分（低一致性時退回等向）
    if coh >= coh_threshold:
        k_along = _make_1d_kernel(theta_s, kernel_len, kernel_sigma)
        hairline = cv2.filter2D(flat, cv2.CV_32F, k_along, borderType=cv2.BORDER_REFLECT)
        used_1d = True
    else:
        hairline = cv2.GaussianBlur(flat, (0, 0), kernel_sigma)
        used_1d = False

    # 4. 以金屬區 MAD 設扣除上限：正常髮絲全扣掉，同方向深刮痕超過上限的部分保留
    metal_h = hairline[g12 > metal_mask_floor]
    mad = (
        float(np.median(np.abs(metal_h - np.median(metal_h)))) * 1.4826
        if metal_h.size > 100
        else 0.05
    )
    cap = max(mad * cap_mad, 1e-4)
    w_bg = np.clip((g12 - bg_gate_lo) / bg_gate_span, 0.0, 1.0)
    clean = w_bg * (flat - np.clip(hairline, -cap, cap))
    out = np.clip(np.rint((clean / display_span + 1.0) * 127.5), 0, 255).astype(np.uint8)
    if native12:out=np.clip(np.rint((clean/display_span+1)*2047.5),0,4095).astype(np.uint16)
    return out, float(np.degrees(theta_s)), coh, mad, used_1d
