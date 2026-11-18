"""Optional CUDA backend; same scales, float32 math and symmetric borders as CPU."""
from functools import lru_cache
import numpy as np
import torch
import torch.nn.functional as F


@lru_cache(maxsize=64)
def kernels(sigma, order):
    radius = int(4 * sigma + .5)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    g = np.exp(-.5 * (x / sigma)**2)
    g /= g.sum()
    if order == 1:
        g = x * g / sigma**2
    elif order == 2:
        g = (x*x / sigma**4 - 1 / sigma**2) * g
    return torch.as_tensor(g, dtype=torch.float32, device='cuda')


@lru_cache(maxsize=64)
def symmetric_indices(size, radius):
    # OpenCV BORDER_REFLECT repeats endpoint pixels, unlike torch reflect padding.
    index = torch.arange(-radius, size + radius, device='cuda') % (2 * size)
    return torch.where(index < size, index, 2 * size - 1 - index)


def gaussian(src, sigma, order=(0, 0)):
    kx, ky = kernels(float(sigma), order[1]), kernels(float(sigma), order[0])
    radius = kx.numel() // 2
    out = F.conv2d(src.index_select(3, symmetric_indices(src.shape[3], radius)), kx[None,None,None,:])
    return F.conv2d(out.index_select(2, symmetric_indices(src.shape[2], radius)), ky[None,None,:,None])


def response(src, p, mode):
    if mode == 'Structure Disruption':
        ix = gaussian(src, p.feature_sigma, (0,1))
        iy = gaussian(src, p.feature_sigma, (1,0))
        xx, yy = gaussian(ix*ix,p.tensor_rho), gaussian(iy*iy,p.tensor_rho)
        xy = gaussian(ix*iy,p.tensor_rho)
        energy = xx + yy
        coherence = ((xx-yy).square()+4*xy.square()) / (energy.square()+1e-12)
        out = (1-coherence.clamp(0,1))*energy.sqrt()
        return out.masked_fill(energy <= p.feature_energy**2, 0)
    out = torch.zeros_like(src)
    for sigma in np.linspace(p.feature_sigma,p.feature_sigma_max,5):
        xx = gaussian(src,sigma,(0,2))*sigma**2
        yy = gaussian(src,sigma,(2,0))*sigma**2
        trace = xx + yy
        if mode == 'Hessian Dark Blobs':
            xy = gaussian(src,sigma,(1,1))*sigma**2
            det = xx*yy-xy.square()
            isotropy = (4*det/(trace.square()+1e-9)).clamp(0,1)
            current = torch.where((det>0)&(trace>0),det.clamp_min(0).sqrt()*isotropy,0)
        else:
            current = trace.clamp_min(0)
        out = torch.maximum(out,current)
    return out


@torch.inference_mode()
def process(gray, p):
    src = torch.as_tensor(np.ascontiguousarray(gray),device='cuda',dtype=torch.float32)[None,None]
    if p.mode == 'Feature Stack':
        blobs = response(src,p,'Hessian Dark Blobs')
        texture = response(src,p,'Structure Disruption')
        return torch.stack([(texture[0,0]*16).clamp(0,255),
                            (blobs[0,0]*16).clamp(0,255),src[0,0]],dim=-1).to(torch.uint8).cpu().numpy()
    return response(src,p,p.mode)[0,0].cpu().numpy()
