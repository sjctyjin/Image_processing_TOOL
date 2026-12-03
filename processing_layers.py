"""Two optional downstream stages, following the existing first-stage controls."""
import json
from dataclasses import asdict
import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox


def decode(value, validate):
    stages=json.loads(value or '[]')
    modern=isinstance(stages,dict)
    if modern:
        if stages.get('version')!=2 or type(stages.get('output_layer')) is not int or not 1<=stages['output_layer']<=3:raise ValueError('圖層版本或輸出層錯誤')
        stages=stages.get('stages')
    if not isinstance(stages,list) or len(stages)>(3 if modern else 2) or (modern and len(stages)!=3):raise ValueError('圖層數量錯誤')
    for stage in stages:
        if not isinstance(stage,dict) or type(stage.get('enabled')) is not bool:raise ValueError('圖層格式錯誤')
        if stage.get('kind')=='HSV':
            for k,hi in [('h_low',179),('h_high',179),('s_low',255),('s_high',255),('v_low',255),('v_high',255)]:
                v=stage.get(k)
                if type(v) is not int or not 0<=v<=hi:raise ValueError('HSV 範圍錯誤')
            if stage['s_low']>stage['s_high'] or stage['v_low']>stage['v_high']:raise ValueError('S/V 下限不可大於上限')
            if stage.get('output') not in ('mask','color'):raise ValueError('HSV 輸出錯誤')
        elif stage.get('kind')=='process':
            if stage.get('params',{}).get('pipeline_json'):raise ValueError('不可巢狀串接圖層')
            validate(stage['params'])
        else:raise ValueError('未知圖層種類')
    return stages


def apply_layers(image,value,validate,process,original=None):
    payload=json.loads(value or '[]');modern=isinstance(payload,dict)
    stages=decode(value,validate)
    if modern:stages=stages[:payload['output_layer']]
    for stage in stages:
        if not stage['enabled']:continue
        if stage['kind']=='process':
            p=validate(stage['params'])
            source=original if modern and p.mode=='Original' and original is not None else image
            image=process(source,p)
        else:
            if image.dtype==np.uint16:
                hsv=cv2.cvtColor(image.astype(np.float32)/4095,cv2.COLOR_BGR2HSV)
                hsv*=np.array([.5,255,255],np.float32)
            else:hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
            h,s,v=cv2.split(hsv)
            hue=((h>=stage['h_low'])&(h<=stage['h_high'])) if stage['h_low']<=stage['h_high'] else ((h>=stage['h_low'])|(h<=stage['h_high']))
            mask=(hue&(s>=stage['s_low'])&(s<=stage['s_high'])&(v>=stage['v_low'])&(v<=stage['v_high'])).astype(np.uint8)*255
            image=cv2.cvtColor(mask,cv2.COLOR_GRAY2BGR) if stage['output']=='mask' else cv2.bitwise_and(image,image,mask=mask)
    return image


def editor(app,index,Params,labels,validate):
    stages=decode(app.pipeline_json_var.get(),validate)
    while len(stages)<2:stages.append(dict(enabled=False,kind='process',params=asdict(Params(mode='Original'))))
    old=stages[index]
    dialog=tk.Toplevel(app.root);dialog.title(f'第 {index+2} 層：接續前一層結果');dialog.geometry('470x690')
    canvas=tk.Canvas(dialog);scroll=ttk.Scrollbar(dialog,orient='vertical',command=canvas.yview)
    scroll.pack(side='right',fill='y');canvas.pack(fill='both',expand=True);canvas.configure(yscrollcommand=scroll.set)
    panel=ttk.Frame(canvas,padding=12);canvas.create_window((0,0),window=panel,anchor='nw')
    panel.bind('<Configure>',lambda e:canvas.configure(scrollregion=canvas.bbox('all')))
    enabled=tk.BooleanVar(value=old['enabled']);ttk.Checkbutton(panel,text='啟用本層（停用時直接傳給下一層）',variable=enabled).pack(anchor='w')
    mode=tk.StringVar(value='HSV 色彩篩選' if old['kind']=='HSV' else labels[old['params']['mode']])
    ttk.Combobox(panel,textvariable=mode,values=list(labels.values())+['HSV 色彩篩選'],state='readonly',width=42).pack(fill='x',pady=8)
    ttk.Label(panel,text='一般處理參數：與第一層同名欄位相同。\nHSV 模式只使用下方 HSV 設定，不套用一般增強。').pack(anchor='w')
    values={}
    names={'brightness':'亮度','contrast':'對比','gamma':'Gamma','clahe_clip':'CLAHE 強度','clahe_tile':'CLAHE 區塊','sharpen':'銳化','blur':'高斯模糊','threshold':'二值化門檻','invert':'反相（True / False）','adaptive_block':'自適應區塊','adaptive_c':'自適應 C','canny_low':'Canny 低門檻','canny_high':'Canny 高門檻','gray_morphology':'灰階形態學模式（英文代碼）','gray_morph_kernel':'形態學核心','gray_morph_iterations':'形態學次數','gray_morph_strength':'形態學強度','feature_sigma':'最小尺度 sigma','feature_sigma_max':'最大尺度 sigma','tensor_rho':'張量鄰域 rho','feature_energy':'梯度能量下限'}
    for key,default in asdict(Params()).items():
        if key in ('mode','pipeline_json'):continue
        row=ttk.Frame(panel);row.pack(fill='x');ttk.Label(row,text=names.get(key,key),width=27).pack(side='left')
        var=tk.StringVar(value=str(old.get('params',{}).get(key,default)));values[key]=(var,default)
        ttk.Entry(row,textvariable=var,width=16).pack(side='left')
    hsvvars={}
    ttk.Label(panel,text='HSV：H 色相 0–179；S 飽和度、V 明度 0–255\n預設為藍色候選範圍，不代表自動判定瑕疵。').pack(anchor='w',pady=8)
    for key,default in [('h_low',90),('h_high',140),('s_low',60),('s_high',255),('v_low',30),('v_high',255)]:
        row=ttk.Frame(panel);row.pack(fill='x');ttk.Label(row,text=key,width=27).pack(side='left')
        var=tk.StringVar(value=str(old.get(key,default)));hsvvars[key]=var;ttk.Entry(row,textvariable=var,width=16).pack(side='left')
    output=tk.StringVar(value=old.get('output','mask'))
    ttk.Radiobutton(panel,text='HSV 輸出黑白遮罩',variable=output,value='mask').pack(anchor='w')
    ttk.Radiobutton(panel,text='HSV 保留選中彩色區域',variable=output,value='color').pack(anchor='w')
    def save():
        try:
            if mode.get()=='HSV 色彩篩選':new=dict(enabled=enabled.get(),kind='HSV',output=output.get(),**{k:int(v.get()) for k,v in hsvvars.items()})
            else:
                raw={'mode':next(k for k,v in labels.items() if v==mode.get())}
                for k,(var,default) in values.items():
                    text=var.get()
                    if isinstance(default,bool):
                        if text.lower() not in ('true','false'):raise ValueError(f'{k} 請輸入 True 或 False')
                        raw[k]=text.lower()=='true'
                    else:raw[k]=type(default)(text)
                new=dict(enabled=enabled.get(),kind='process',params=asdict(validate(raw)))
            stages[index]=new;value=json.dumps(stages,ensure_ascii=False);decode(value,validate)
            app.pipeline_json_var.set(value);dialog.destroy();app.schedule_update()
        except Exception as exc:messagebox.showerror('參數錯誤',str(exc),parent=dialog)
    ttk.Button(dialog,text='套用本層並更新最終結果',command=save).pack(fill='x',pady=8)
    dialog.transient(app.root);dialog.grab_set()
