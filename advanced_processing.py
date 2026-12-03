"""Experimental feature maps; edge results are diagnostics, not calibrated metrology."""
import cv2
import numpy as np
from copy import copy
import os
import warnings

_gpu_backend = None
_gpu_checked = False
_backend_status = 'CPU'


def backend_status():
    return _backend_status


def _try_gpu(gray, p):
    global _gpu_backend, _gpu_checked, _backend_status
    if os.environ.get('IMAGE_PROCESSING_DEVICE', 'auto').lower() == 'cpu':
        _backend_status = 'CPU（手動指定）'
        return None
    if not _gpu_checked:
        _gpu_checked = True
        try:
            import advanced_processing_gpu as backend
            if backend.torch.cuda.is_available():
                _gpu_backend = backend
            else:
                _backend_status = 'CPU（CUDA 不可用）'
        except ImportError:
            _backend_status = 'CPU（未安裝 GPU 套件）'
    if _gpu_backend is not None:
        try:
            result = _gpu_backend.process(gray, p)
            _backend_status = 'GPU CUDA'
            return result
        except RuntimeError as exc:
            _backend_status = 'CPU 備援（GPU 執行失敗，請重開 APP 後重試）'
            warnings.warn(f'CUDA preprocessing failed; using CPU: {exc}', RuntimeWarning)
            _gpu_backend = None
    return None

PROCESSING_HELP = ('RANSAC：先把 ROI 上/下、左/右縮到工件外輪廓附近，勿框整片表面。'
    '橫邊選方向 0，直邊選 1；極性先選 0。找不到不代表沒有瑕疵。'
    '\n候選點不足：檢查 ROI、降低梯度下限；一致性不足：縮小 ROI、排除紋理或彎曲邊界。'
    '\n三通道合成：R=目前前處理灰階、G=Hessian、B=紋理中斷；固定特徵增益 16，輸出 PNG。'
    '須用相同模式重新訓練／微調，不可直接沿用灰階模型判斷效果。')

def gaussian_filter(image, sigma, order=(0,0)):
    """Separable Gaussian derivatives, using OpenCV only (y order, x order)."""
    sigma=float(sigma)
    radius=int(4*sigma+.5)
    x=np.arange(-radius,radius+1,dtype=np.float64)
    g=np.exp(-.5*(x/sigma)**2);g/=g.sum()
    def kernel(n):
        if n==0:return g
        if n==1:return x*g/(sigma*sigma)  # correlation, not convolution
        return (x*x/sigma**4-1/sigma**2)*g
    return cv2.sepFilter2D(image,cv2.CV_32F,kernel(order[1]),kernel(order[0]),borderType=cv2.BORDER_REFLECT)

ADVANCED_MODES = {
    'Clean 1D AlongSub': '方向性消紋（Clean 1D AlongSub）',
    'Capped 1D AlongSub': '限幅消紋（Capped 1D AlongSub）',
    'Bright Band Pinholes': '亮帶針孔候選',
    'Feature Stack': '三通道合成（灰階＋暗斑＋紋理）',
    'Hessian Dark Blobs': 'Hessian 多尺度暗斑',
    'LoG Dark Blobs': 'LoG 多尺度暗斑',
    'Structure Disruption': '結構張量紋理中斷',
    'RANSAC Subpixel Edge': 'RANSAC 亞像素邊界（診斷圖）',
}
CONTROLS = [
    ('Capped 消紋限幅 ×MAD','capped_mad',2.0,0,8),
    ('Capped 燈帶 sigma X','illum_sigma_x',14.0,.1,100),
    ('Capped 燈帶 sigma Y','illum_sigma_y',48.0,.1,200),
    ('最小尺度 sigma','feature_sigma',1.0,.5,8),
    ('最大尺度 sigma','feature_sigma_max',3.0,.5,12),
    ('張量鄰域 rho','tensor_rho',4.0,1,20),
    ('梯度能量下限','feature_energy',2.0,0,30),
    ('ROI 左 %','edge_left',0,0,99),('ROI 右 %','edge_right',100,1,100),
    ('ROI 上 %','edge_top',44,0,99),('ROI 下 %','edge_bottom',48,1,100),
    ('邊緣梯度下限','edge_min_gradient',0.1,0,30),
    ('邊界方向 0橫 1直','edge_axis',0,0,1),
    ('極性 -1暗 0任意 1亮','edge_polarity',0,-1,1),
    ('RANSAC 內點距離 px','edge_inlier',3.0,.25,15),
    ('邊界偏離門檻 px','edge_tolerance',3.0,.5,30),
]
from pinhole_processing import CONTROLS as PINHOLE_CONTROLS
CONTROLS.extend(PINHOLE_CONTROLS)

def validate_advanced(params):
    for _,key,default,lo,hi in CONTROLS:
        v=getattr(params,key)
        if not np.isfinite(v) or not lo<=v<=hi:raise ValueError(f'{key} 必須介於 {lo} 與 {hi}')
    if params.feature_sigma>params.feature_sigma_max:raise ValueError('最小 sigma 不可大於最大 sigma')
    if params.pin_area_min>params.pin_area_max:raise ValueError('最小面積不可大於最大面積')
    if params.edge_left>=params.edge_right or params.edge_top>=params.edge_bottom:
        raise ValueError('ROI 左/上必須小於右/下')

def display_response(response):
    positive=response[response>0]
    if not positive.size:return np.zeros(response.shape,np.uint8)
    high=float(np.percentile(positive,99.5))
    return np.clip(response*255/max(high,1e-9),0,255).astype(np.uint8)

def edge_analysis(gray,p,diagnostics=None):
    diagnostics = {} if diagnostics is None else diagnostics
    h,w=gray.shape
    x0,x1=int(w*p.edge_left/100),int(w*p.edge_right/100)
    y0,y1=int(h*p.edge_top/100),int(h*p.edge_bottom/100)
    roi=gray[y0:y1,x0:x1].astype(np.float32)
    if p.edge_axis:roi=roi.T
    if min(roi.shape)<5:raise ValueError('ROI 太小，至少需要 5 像素')
    smooth=gaussian_filter(roi,float(p.feature_sigma))
    gradient=cv2.Sobel(smooth,cv2.CV_32F,0,1,ksize=3,scale=1/8)
    strength=np.abs(gradient) if p.edge_polarity==0 else gradient*p.edge_polarity
    peaks=np.argmax(strength[1:-1],axis=0)+1
    cols=np.arange(len(peaks))
    a,b,c=strength[peaks-1,cols],strength[peaks,cols],strength[peaks+1,cols]
    denominator=a-2*b+c
    delta=np.zeros_like(b)
    valid=np.abs(denominator)>1e-8
    delta[valid]=.5*(a[valid]-c[valid])/denominator[valid]
    ys=peaks+np.clip(delta,-.5,.5)
    good=b>max(float(p.edge_min_gradient),1e-6)
    xs=cols[good].astype(float);ys=ys[good]
    diagnostics.update(candidates=len(xs), columns=roi.shape[1], peak=float(b.max()), support=0,
                       reason='Too few edge candidates')
    if len(xs)<10:return None,(x0,y0,x1,y1)
    rng=np.random.default_rng(42);best=None;best_count=0;best_error=float('inf')
    for _ in range(250):
        i,j=rng.choice(len(xs),2,replace=False)
        if abs(xs[j]-xs[i])<max(2,roi.shape[1]*.1):continue
        m=(ys[j]-ys[i])/(xs[j]-xs[i]);q=ys[i]-m*xs[i]
        errors=np.abs(ys-m*xs-q)/np.sqrt(1+m*m)
        mask=errors<p.edge_inlier;count=int(mask.sum())
        error=float(np.median(errors[mask])) if count else float('inf')
        if count>best_count or (count==best_count and error<best_error):
            best,best_count,best_error=mask,count,error
    diagnostics.update(support=best_count, reason='No consistent straight boundary')
    if best is None or best_count<max(10,int(.3*len(xs))):return None,(x0,y0,x1,y1)
    m,q=np.polyfit(xs[best],ys[best],1)
    residual=(ys-m*xs-q)/np.sqrt(1+m*m)
    return (xs,ys,m,q,residual,best),(x0,y0,x1,y1)

def advanced_processing(gray,p,raw_response=False):
    validate_advanced(p)
    if p.mode=='Clean 1D AlongSub':
        from clean_alongsub import clean_1d_alongsub
        out,_,_,_=clean_1d_alongsub(gray.astype(np.float32)*(4095.0/255.0))
        return cv2.cvtColor(out,cv2.COLOR_GRAY2BGR)
    if p.mode=='Capped 1D AlongSub':
        from capped_alongsub import capped_1d_alongsub
        out,*_=capped_1d_alongsub(gray.astype(np.float32)*(4095.0/255.0),
            illum_sigma_x=p.illum_sigma_x,illum_sigma_y=p.illum_sigma_y,cap_mad=p.capped_mad)
        return cv2.cvtColor(out,cv2.COLOR_GRAY2BGR)
    if p.mode=='Bright Band Pinholes':
        from pinhole_processing import process
        return process(gray,p)
    if p.mode != 'RANSAC Subpixel Edge':
        accelerated = _try_gpu(gray, p)
        if accelerated is not None:
            if raw_response or p.mode == 'Feature Stack':return accelerated
            return cv2.cvtColor(display_response(accelerated), cv2.COLOR_GRAY2BGR)
    src=gray.astype(np.float32)
    if p.mode=='Feature Stack':
        branch=copy(p)
        branch.mode='Hessian Dark Blobs'
        blobs=advanced_processing(gray,branch,raw_response=True)
        branch.mode='Structure Disruption'
        texture=advanced_processing(gray,branch,raw_response=True)
        # BGR for OpenCV PNG export; no per-image percentile rescaling.
        return cv2.merge([np.clip(texture*16,0,255).astype(np.uint8),
                          np.clip(blobs*16,0,255).astype(np.uint8),gray])
    if p.mode=='RANSAC Subpixel Edge':
        diagnostic={}
        result,roi=edge_analysis(gray,p,diagnostic)
        out=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
        x0,y0,x1,y1=roi
        cv2.rectangle(out,(x0,y0),(x1-1,y1-1),(255,180,0),2)
        if result is None:
            lines=[diagnostic['reason'],
                   f"Candidates {diagnostic['candidates']}/{diagnostic['columns']}; line support {diagnostic['support']}",
                   f"Peak gradient {diagnostic['peak']:.2f}; threshold {p.edge_min_gradient:g}",
                   'Cyan ROI must contain the object boundary, not surface texture.',
                   'Check ROI / axis / polarity. See controls for Chinese instructions.']
            for i,line in enumerate(lines):
                cv2.putText(out,line,(12,28+i*26),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,255),2)
            return out
        xs,ys,m,q,residual,inliers=result
        def xy(x,y):
            return (int(round(x0+y)),int(round(y0+x))) if p.edge_axis else (int(round(x0+x)),int(round(y0+y)))
        cv2.line(out,xy(xs.min(),m*xs.min()+q),xy(xs.max(),m*xs.max()+q),(255,255,0),2)
        for x,y,r in zip(xs,ys,residual):
            cv2.circle(out,xy(x,y),2,(0,0,255) if abs(r)>p.edge_tolerance else (0,220,0),-1)
        cv2.putText(out,f'RANSAC support {inliers.mean():.0%}; red = deviation > {p.edge_tolerance:g}px',
                    (20,40),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
        return out
    if p.mode=='Structure Disruption':
        ix=gaussian_filter(src,p.feature_sigma,order=(0,1))
        iy=gaussian_filter(src,p.feature_sigma,order=(1,0))
        xx=gaussian_filter(ix*ix,p.tensor_rho);yy=gaussian_filter(iy*iy,p.tensor_rho)
        xy=gaussian_filter(ix*iy,p.tensor_rho)
        energy=xx+yy
        coherence=np.clip(((xx-yy)**2+4*xy*xy)/(energy*energy+1e-12),0,1)
        response=(1-coherence)*np.sqrt(energy)
        response[energy<=p.feature_energy**2]=0
    else:
        response=np.zeros_like(src)
        for sigma in np.linspace(p.feature_sigma,p.feature_sigma_max,5):
            xx=gaussian_filter(src,sigma,order=(0,2))*sigma**2
            yy=gaussian_filter(src,sigma,order=(2,0))*sigma**2
            xy=gaussian_filter(src,sigma,order=(1,1))*sigma**2
            trace=xx+yy
            if p.mode=='Hessian Dark Blobs':
                det=xx*yy-xy*xy
                isotropy=np.clip(4*det/(trace*trace+1e-9),0,1)
                current=np.where((det>0)&(trace>0),np.sqrt(np.maximum(det,0))*isotropy,0)
            else:
                current=np.maximum(trace,0)
            response=np.maximum(response,current)
    if raw_response:return response
    return cv2.cvtColor(display_response(response),cv2.COLOR_GRAY2BGR)
