"""Bright-band dark-defect candidates, not an automatic defect verdict."""
import cv2
import numpy as np

CONTROLS=[
 ('亮帶模糊 sigma','pin_band_sigma',12.0,1,40),
 ('亮帶最低亮度','pin_band_min',60,0,255),
 ('亮帶邊緣排除 px','pin_margin',7,0,30),
 ('暗點平滑 sigma','pin_smooth',1.0,0,4),
 ('背景中值核心（奇數）','pin_background',31,3,101),
 ('最低絕對落差','pin_abs',12.0,0,100),
 ('最低相對落差','pin_relative',0.15,0,1),
 ('最小面積 px','pin_area_min',15,1,1000),
 ('最大面積 px','pin_area_max',250,1,5000),
 ('最小圓度','pin_circularity',0.3,0,1),
 ('最大長短邊比','pin_aspect',2.0,1,10),
 ('輸出 0框圖 1遮罩 2分數 3亮帶','pin_output',0,0,3),
]


def analyze(gray,p):
    g=gray.astype(np.float32)
    illumination=cv2.GaussianBlur(g,(0,0),p.pin_band_sigma)
    band=(illumination>=p.pin_band_min).astype(np.uint8)*255
    if p.pin_margin:
        size=2*p.pin_margin+1
        band=cv2.erode(band,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(size,size)),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    smooth=cv2.GaussianBlur(g,(0,0),p.pin_smooth) if p.pin_smooth>0 else g
    kernel=int(p.pin_background)|1
    if gray.dtype==np.float32 and kernel>5:
        padded=np.pad(gray,kernel//2,mode='edge')
        windows=np.lib.stride_tricks.sliding_window_view(padded,(kernel,kernel))
        bg=np.empty_like(gray)
        # Tile to bound the working memory for a full-resolution exact median.
        for y in range(0,gray.shape[0],4):
            for x in range(0,gray.shape[1],128):
                bg[y:y+4,x:x+128]=np.median(windows[y:y+4,x:x+128],axis=(-2,-1))
    else:bg=cv2.medianBlur(gray,kernel).astype(np.float32)
    delta=np.maximum(bg-smooth,0)
    score=delta/np.maximum(bg,1)
    candidates=((band>0)&(delta>=p.pin_abs)&(score>=p.pin_relative)&(delta>0)).astype(np.uint8)
    count,labels,stats,_=cv2.connectedComponentsWithStats(candidates,8)
    accepted=np.zeros_like(gray);boxes=[]
    for i in range(1,count):
        x,y,w,h,area=map(int,stats[i])
        if not p.pin_area_min<=area<=p.pin_area_max or max(w,h)/max(1,min(w,h))>p.pin_aspect:continue
        # Reject components cut by the band boundary or image boundary.
        if x==0 or y==0 or x+w==gray.shape[1] or y+h==gray.shape[0]:continue
        local=(labels[y:y+h,x:x+w]==i).astype(np.uint8)
        padded=np.pad(local,1)
        ring=cv2.dilate(padded,np.ones((3,3),np.uint8))>0
        if np.any(ring & (band[y-1:y+h+1,x-1:x+w+1]==0)):continue
        contours,_=cv2.findContours(local,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        perimeter=sum(cv2.arcLength(c,True) for c in contours)
        contour_area=sum(cv2.contourArea(c) for c in contours)
        circularity=4*np.pi*contour_area/max(perimeter**2,1e-9)
        if circularity<p.pin_circularity:continue
        accepted[y:y+h,x:x+w][local>0]=255
        boxes.append((x,y,w,h,area,float(circularity)))
    return band,score,accepted,boxes


def process(gray,p):
    band,score,mask,boxes=analyze(gray,p)
    if p.pin_output==1:return cv2.cvtColor(mask,cv2.COLOR_GRAY2BGR)
    if p.pin_output==2:return cv2.cvtColor(np.where(band>0,np.clip(score*255,0,255),0).astype(np.uint8),cv2.COLOR_GRAY2BGR)
    if p.pin_output==3:return cv2.cvtColor(band,cv2.COLOR_GRAY2BGR)
    out=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    for x,y,w,h,_,_ in boxes:cv2.rectangle(out,(x,y),(x+w-1,y+h-1),(0,255,255),2)
    cv2.putText(out,f'Candidates: {len(boxes)} (not confirmed defects)',(10,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,255),1)
    return out


def average_frames(paths,read,write,destination,cancel):
    """Streaming average of user-confirmed aligned, equally exposed frames."""
    import json
    total=None;shape=None
    for path in paths:
        if cancel.is_set():raise RuntimeError('已取消多張平均')
        image=read(path)
        if image is None:raise ValueError(f'無法讀取 {path}')
        if shape is None:shape=image.shape;dtype=image.dtype;total=np.zeros(shape,np.float64)
        if image.dtype!=dtype:raise ValueError('不可混合不同位深的圖片做平均')
        if image.shape!=shape:raise ValueError('圖片尺寸不同，不能直接平均')
        total+=image
    if len(paths)<2:raise ValueError('至少兩張圖片')
    destination.mkdir(parents=True,exist_ok=False)
    result=np.rint(total/len(paths)).astype(dtype)
    if not write(destination/'averaged.png',result):raise IOError('平均圖寫入失敗')
    (destination/'sources.json').write_text(json.dumps({'sources':[str(p) for p in paths],'alignment':'user-confirmed; no registration','count':len(paths)},ensure_ascii=False,indent=2),encoding='utf-8')
    return destination
