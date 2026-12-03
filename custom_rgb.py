"""Independent grayscale feature branches packed as RGB (OpenCV BGR in memory)."""
import json
import copy
from dataclasses import asdict
import cv2
import tkinter as tk
from tkinter import ttk, messagebox

EXCLUDED={'Custom RGB','Feature Stack','RANSAC Subpixel Edge','Gaussian Curvature','Mean Curvature','Bright Band Pinholes'}


def defaults():
    return {c:dict(mode='Grayscale',contrast=contrast) for c,contrast in zip('RGB',(1.0,1.5,2.0))}


def decode(value,validate):
    data=json.loads(value) if value else defaults()
    if not isinstance(data,dict) or set(data)!=set('RGB'):raise ValueError('RGB 必須各有一組參數')
    for c,raw in data.items():
        if not isinstance(raw,dict) or raw.get('pipeline_json') or raw.get('rgb_json'):raise ValueError('通道不允許巢狀流程或通道合成')
        if raw.get('mode') in EXCLUDED:raise ValueError('通道只接受單通道特徵，不接受診斷框或再次合成')
        if raw.get('mode')=='HSV Filter':
            from processing_layers import decode as check_layers
            check_layers(json.dumps([dict(enabled=True,kind='HSV',output='mask',**{k:raw[k] for k in ('h_low','h_high','s_low','s_high','v_low','v_high')})]),validate)
        else:validate(raw)
    return data


def process(image,value,validate,apply):
    data=decode(value,validate);planes={}
    for c,raw in data.items():
        if raw['mode']=='HSV Filter':
            from processing_layers import apply_layers
            stage=dict(enabled=True,kind='HSV',output='mask',**{k:raw[k] for k in ('h_low','h_high','s_low','s_high','v_low','v_high')})
            out=apply_layers(image.copy(),json.dumps([stage]),validate,apply)
        else:out=apply(image.copy(),validate(raw))
        planes[c]=cv2.cvtColor(out,cv2.COLOR_BGR2GRAY) if out.ndim==3 else out
    import numpy as np
    if any(v.dtype==np.uint16 for v in planes.values()):
        planes={k:(np.rint(v.astype(np.float32)*(4095/255)).astype(np.uint16) if v.dtype==np.uint8 else v) for k,v in planes.items()}
    return cv2.merge([planes['B'],planes['G'],planes['R']])


def editor(app):
    from image_processing_review_ui import ProcessingParams,MODE_LABELS,GRAY_MORPHOLOGY_LABELS,GRAY_MORPHOLOGY_FROM_LABEL
    from image_review_workspace import read_params
    from advanced_processing import CONTROLS
    try:data=copy.deepcopy(decode(app.rgb_json_var.get(),read_params))
    except Exception as exc:messagebox.showerror('通道設定錯誤',str(exc));return
    original=copy.deepcopy(app.params())
    win=tk.Toplevel(app.root);win.title('自訂 RGB：即時預覽');win.geometry('550x740')
    ttk.Label(win,text='R／G／B 分別設定；不是把三個圖層放入通道。\n合成模式不套用主面板增強；請在各通道內設定。\nHSV 輸出為遮罩；Sobel／Laplacian 沿用現有強度映射。').pack(fill='x',padx=10,pady=6)
    tabs=ttk.Notebook(win);tabs.pack(fill='both',expand=True)
    banks={};modes={}
    options={k:v for k,v in MODE_LABELS.items() if k not in EXCLUDED}
    limits={key:(lo,hi,label) for label,key,default,lo,hi in CONTROLS}
    limits.update(brightness=(-100,100,'亮度'),contrast=(.1,3,'對比'),gamma=(.2,3,'Gamma'),clahe_clip=(0,8,'CLAHE'),clahe_tile=(2,32,'CLAHE 區塊'),sharpen=(0,3,'銳化'),blur=(0,31,'模糊'),threshold=(0,255,'二值化門檻'),sobel_gain=(.1,10,'Sobel 增益'),sobel_ksize=(1,7,'Sobel 核心'),gray_morph_kernel=(3,31,'形態學核心'),gray_morph_iterations=(0,4,'形態學次數'),gray_morph_strength=(0,2,'形態學強度'),adaptive_block=(3,101,'自適應區塊'),adaptive_c=(-30,30,'自適應 C'),canny_low=(0,255,'Canny 低門檻'),canny_high=(0,255,'Canny 高門檻'),gray_levels=(2,32,'灰階階數'))
    for c in 'RGB':
        tab=ttk.Frame(tabs);tabs.add(tab,text=c+' 通道')
        canvas=tk.Canvas(tab);bar=ttk.Scrollbar(tab,orient='vertical',command=canvas.yview);bar.pack(side='right',fill='y');canvas.pack(fill='both',expand=True);canvas.configure(yscrollcommand=bar.set)
        panel=ttk.Frame(canvas,padding=10);canvas.create_window((0,0),window=panel,anchor='nw');panel.bind('<Configure>',lambda e,cv=canvas:cv.configure(scrollregion=cv.bbox('all')))
        def _on_wheel(e,cv=canvas):
            cv.yview_scroll(int(-1*(e.delta/120)),'units')
        canvas.bind('<Enter>',lambda e,fn=_on_wheel:canvas.bind_all('<MouseWheel>',fn))
        canvas.bind('<Leave>',lambda e:canvas.unbind_all('<MouseWheel>'))
        mode=tk.StringVar(value=options[data[c]['mode']]);modes[c]=mode
        ttk.Combobox(panel,textvariable=mode,values=list(options.values()),state='readonly',width=45).pack(fill='x')
        banks[c]={}
        raw=asdict(ProcessingParams());raw.update(data[c])
        for key,(lo,hi,label) in limits.items():
            if key.startswith(('pin_','edge_')):continue
            integer=isinstance(raw[key],int);var=tk.IntVar(value=raw[key]) if integer else tk.DoubleVar(value=raw[key]);banks[c][key]=var
            row=ttk.Frame(panel);row.pack(fill='x');ttk.Label(row,text=label,width=25).pack(side='left');ttk.Spinbox(row,from_=lo,to=hi,increment=1 if integer else .05,textvariable=var,width=9).pack(side='right')
            slider=ttk.Scale(panel,from_=lo,to=hi,command=lambda v,var=var,integer=integer:var.set(int(round(float(v))) if integer else round(float(v),2)))
            slider.set(var.get());slider.pack(fill='x');var.trace_add('write',lambda *_,v=var,s=slider:app.sync_slider(v,s))
        inv=tk.BooleanVar(value=raw['invert']);banks[c]['invert']=inv;ttk.Checkbutton(panel,text='二值化反相',variable=inv).pack(anchor='w')
        morph=tk.StringVar(value=GRAY_MORPHOLOGY_LABELS.get(raw['gray_morphology'],raw['gray_morphology']));banks[c]['gray_morphology']=morph;ttk.Combobox(panel,textvariable=morph,values=list(GRAY_MORPHOLOGY_LABELS.values()),state='readonly',width=40).pack(fill='x')
        ttk.Label(panel,text='HSV 專用：H 0–179；S/V 0–255').pack(anchor='w',pady=8)
        for k,default,hi in [('h_low',90,179),('h_high',140,179),('s_low',60,255),('s_high',255,255),('v_low',30,255),('v_high',255,255)]:
            var=tk.IntVar(value=raw.get(k,default));banks[c][k]=var
            row=ttk.Frame(panel);row.pack(fill='x');ttk.Label(row,text=k,width=25).pack(side='left');ttk.Spinbox(row,from_=0,to=hi,textvariable=var,width=9).pack(side='right')
            slider=ttk.Scale(panel,from_=0,to=hi,command=lambda v,var=var:var.set(int(round(float(v)))))
            slider.set(var.get());slider.pack(fill='x');var.trace_add('write',lambda *_,v=var,s=slider:app.sync_slider(v,s))
    pending=[None]
    status=tk.StringVar(value='調整後自動預覽目前編輯層；取消會恢復原設定。')
    ttk.Label(win,textvariable=status,wraplength=520).pack(fill='x',padx=10)
    def publish():
        result={}
        for c in 'RGB':
            raw={k:v.get() for k,v in banks[c].items()};raw['mode']=next(k for k,v in options.items() if v==modes[c].get())
            raw['gray_morphology']=GRAY_MORPHOLOGY_FROM_LABEL.get(raw['gray_morphology'],raw['gray_morphology'])
            if raw['mode']!='HSV Filter':raw={k:v for k,v in raw.items() if k not in ('h_low','h_high','s_low','s_high','v_low','v_high')}
            else:raw={k:v for k,v in raw.items() if k in ('mode','h_low','h_high','s_low','s_high','v_low','v_high')}
            result[c]=raw
        value=json.dumps(result,ensure_ascii=False);decode(value,read_params)
        app.rgb_json_var.set(value);app.mode_var.set(MODE_LABELS['Custom RGB'])
        app.layer_enabled.set(True);app.preview_layer.set(app.edit_layer.get())
        app.schedule_update(1)
        status.set('即時預覽：'+app.edit_layer.get()+'。按確認保留；取消恢復。')
    def refresh():
        pending[0]=None
        try:publish()
        except Exception as exc:status.set('參數尚未有效，保留上次預覽：'+str(exc))
    def changed(*_):
        if pending[0] is not None:win.after_cancel(pending[0])
        pending[0]=win.after(180,refresh)
    def stop_pending():
        if pending[0] is not None:win.after_cancel(pending[0]);pending[0]=None
    def cancel():
        stop_pending();win.unbind_all('<MouseWheel>');app.set_params(original);win.destroy();app.schedule_update(1)
    def save():
        try:
            stop_pending();publish();win.unbind_all('<MouseWheel>');win.destroy()
        except Exception as exc:messagebox.showerror('參數錯誤',str(exc),parent=win)
    for c in 'RGB':
        modes[c].trace_add('write',changed)
        for var in banks[c].values():var.trace_add('write',changed)
    buttons=ttk.Frame(win);buttons.pack(fill='x',padx=10,pady=8)
    ttk.Button(buttons,text='確認並關閉',command=save).pack(side='left',expand=True,fill='x')
    ttk.Button(buttons,text='取消並還原',command=cancel).pack(side='left',expand=True,fill='x')
    win.protocol('WM_DELETE_WINDOW',cancel)
    win.bind('<Escape>',lambda e:cancel())
    win.transient(app.root);win.grab_set()
    changed()
    return win
