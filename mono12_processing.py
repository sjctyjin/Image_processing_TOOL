"""Right-aligned Mono12 in uint16 containers; visualization is a separate boundary."""
import os
from copy import copy
import numpy as np
import cv2

def decode12(raw):
    if raw.ndim!=2:raise ValueError('目前高位深輸入僅支援單通道 Mono12')
    align=os.getenv('IMAGE_REVIEW_MONO12_ALIGNMENT','auto').lower()
    if align not in ('auto','msb','lsb'):raise ValueError('Mono12 alignment: auto/msb/lsb')
    peak=int(raw.max())
    if align=='msb' or (align=='auto' and peak>4095):
        if np.any(raw & 15):raise ValueError('輸入不是左對齊 Mono12，請確認位深')
        raw=raw>>4
    elif peak>4095:raise ValueError('右對齊 Mono12 數值不可超過 4095')
    return cv2.cvtColor(raw,cv2.COLOR_GRAY2BGR)

def display8(a):
    return np.rint(a.astype(np.float32)*(255/4095)).clip(0,255).astype(np.uint8) if a.dtype==np.uint16 else a

def u12(a):return np.rint(a).clip(0,4095).astype(np.uint16)
def clahe(a,p,clip):
    c=cv2.createCLAHE(clip,(p.clahe_tile,p.clahe_tile))
    return c.apply(a<<4)>>4

def morph(result,params):
    from image_processing_review_ui import odd_at_least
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
        return np.clip(values, 0, 4095).astype(np.uint16)

    morph_code = cv2.MORPH_ERODE if operation == "Erode" else cv2.MORPH_DILATE
    transformed = cv2.morphologyEx(source, morph_code, kernel, iterations=iterations)
    blend = min(strength, 1.0)
    return cv2.addWeighted(source, 1.0 - blend, transformed, blend, 0)



def process12(image_bgr,params):
    from image_processing_review_ui import odd_at_least,to_bgr,visualize_signed
    from advanced_processing import advanced_processing,ADVANCED_MODES
    p=params;mode=p.mode
    # Native gray stages and original reset; uint16 RGB composites are also supported.
    v=image_bgr
    if p.contrast!=1 or p.brightness:v=u12(v.astype(np.float32)*p.contrast+p.brightness*(4095/255))
    if p.gamma!=1:v=u12(4095*(v.astype(np.float32)/4095)**(1/p.gamma))
    if p.clahe_clip>0:v=cv2.merge([clahe(c,p,p.clahe_clip) for c in cv2.split(v)])
    if p.sharpen>0:v=u12(cv2.addWeighted(v,1+p.sharpen,cv2.GaussianBlur(v,(0,0),1),-p.sharpen,0))
    if mode=='Original':return v
    gray=cv2.cvtColor(v,cv2.COLOR_BGR2GRAY)
    if p.blur:
        k=odd_at_least(p.blur);gray=cv2.GaussianBlur(gray,(k,k),0)
    if mode=='Grayscale':return to_bgr(gray)
    if mode=='Enhanced Grayscale':
        if p.clahe_clip<=0:gray=clahe(gray,p,1.5)
        if p.sharpen<=0:gray=u12(cv2.addWeighted(gray,1.25,cv2.GaussianBlur(gray,(0,0),1),-.25,0))
        return to_bgr(morph(gray,p))
    if mode=='Clean 1D AlongSub':
        from clean_alongsub import clean_1d_alongsub
        return to_bgr(clean_1d_alongsub(gray.astype(np.float32),native12=True)[0])
    if mode=='Capped 1D AlongSub':
        from capped_alongsub import capped_1d_alongsub
        return to_bgr(capped_1d_alongsub(gray.astype(np.float32),illum_sigma_x=p.illum_sigma_x,illum_sigma_y=p.illum_sigma_y,cap_mad=p.capped_mad,native12=True)[0])
    f=gray.astype(np.float32)*(255/4095)
    if mode=='Feature Stack':
        planes=[]
        for name in ('Structure Disruption','Hessian Dark Blobs'):
            q=copy(p);q.mode=name;planes.append(u12(advanced_processing(f,q,raw_response=True)*16*(4095/255)))
        return cv2.merge([*planes,gray])
    if mode in ADVANCED_MODES:
        out=advanced_processing(f,p)
        return u12(out*(4095/255)) if out.dtype==np.float32 else out
    if mode in ('Binary','Otsu'):
        flag=cv2.THRESH_BINARY_INV if p.invert else cv2.THRESH_BINARY
        return to_bgr(cv2.threshold(gray,p.threshold*(4095/255),4095,flag|(cv2.THRESH_OTSU if mode=='Otsu' else 0))[1])
    if mode=='Adaptive Threshold':
        k=odd_at_least(p.adaptive_block,3);bg=cv2.GaussianBlur(f,(k,k),0,borderType=cv2.BORDER_REPLICATE)
        hit=f>bg-p.adaptive_c
        return to_bgr((~hit if p.invert else hit).astype(np.uint8)*255)
    if mode=='Canny':
        dx=cv2.Sobel(f,cv2.CV_32F,1,0);dy=cv2.Sobel(f,cv2.CV_32F,0,1)
        return to_bgr(cv2.Canny(np.rint(dx*16).astype(np.int16),np.rint(dy*16).astype(np.int16),p.canny_low*16,p.canny_high*16))
    def normalize_abs(z,gain):
        z=np.abs(z)*gain;peak=np.percentile(z,99);return u12(z*(4095/max(peak,1e-9)))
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
        step = 4096.0 / float(levels)
        quantized = (np.floor(gray.astype(np.float32) / step) * step + step * 0.5)
        return to_bgr(np.clip(quantized, 0, 4095).astype(np.uint16))

    if mode in {"Gaussian Curvature", "Mean Curvature"}:
        surface = gray.astype(np.float32) / 4095.0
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


    raise ValueError('未支援 Mono12 模式：'+mode)
