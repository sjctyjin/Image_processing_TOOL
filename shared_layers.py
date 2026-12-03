"""Shared editor state and reproducible, fixed-order three-stage pipeline."""
import json
from dataclasses import asdict
import tkinter as tk
from tkinter import ttk


class SharedLayers:
    def build_layers(self,panel):
        from image_processing_review_ui import ProcessingParams,MODE_LABELS
        self._layer_index=0
        self._layer_banks=[dict(enabled=True,kind='process',params=asdict(ProcessingParams(mode='Enhanced Grayscale')))] + [dict(enabled=False,kind='process',params=asdict(ProcessingParams(mode='Original'))) for _ in range(2)]
        self.edit_layer=tk.StringVar(value='第一層');self.preview_layer=tk.StringVar(value='第三層')
        self.layer_enabled=tk.BooleanVar(value=True)
        self.hsv_vars={k:tk.IntVar(value=v) for k,v in dict(h_low=90,h_high=140,s_low=60,s_high=255,v_low=30,v_high=255).items()}
        self.hsv_output=tk.StringVar(value='mask')
        from custom_rgb import editor as edit_rgb
        ttk.Button(panel,text='設定自訂 RGB 三個通道',command=lambda:edit_rgb(self)).pack(fill='x',pady=5)
        for label,var in [('編輯圖層',self.edit_layer),('預覽／輸出到哪一層',self.preview_layer)]:
            ttk.Label(panel,text=label).pack(anchor='w')
            box=ttk.Combobox(panel,textvariable=var,values=['第一層','第二層','第三層'],state='readonly');box.pack(fill='x')
            box.bind('<<ComboboxSelected>>',lambda e,v=var:self.switch_layer() if v is self.edit_layer else self.schedule_update())
        ttk.Checkbutton(panel,text='啟用目前編輯層（停用＝傳遞上一層）',variable=self.layer_enabled,command=self.schedule_update).pack(anchor='w')
        ttk.Label(panel,text='固定順序 1 → 2 → 3；選原圖＝改從原始圖片處理。\n儲存／標註／匯出使用目前選擇的預覽層結果。',wraplength=245).pack(fill='x',pady=5)
        hsv=ttk.LabelFrame(panel,text='HSV 篩選（選 HSV 模式時生效）');hsv.pack(fill='x')
        self.hsv_sliders={}
        for key,label,hi in [('h_low','色相下限',179),('h_high','色相上限',179),('s_low','飽和度下限',255),('s_high','飽和度上限',255),('v_low','明度下限',255),('v_high','明度上限',255)]:
            row=ttk.Frame(hsv);row.pack(fill='x');ttk.Label(row,text=label).pack(side='left');ttk.Spinbox(row,from_=0,to=hi,textvariable=self.hsv_vars[key],width=7).pack(side='right')
            var=self.hsv_vars[key]
            slider=ttk.Scale(hsv,from_=0,to=hi,
                command=lambda value,v=var:v.set(int(round(float(value)))))
            slider.set(var.get());slider.pack(fill='x',pady=(0,4))
            self.hsv_sliders[key]=slider
            var.trace_add('write',lambda *_,v=var,s=slider:self.sync_slider(v,s))
            self.hsv_vars[key].trace_add('write',lambda *_:self.schedule_update())
        for text,val in [('黑白遮罩','mask'),('保留選中彩色','color')]:ttk.Radiobutton(hsv,text=text,variable=self.hsv_output,value=val,command=self.schedule_update).pack(anchor='w')

    def capture_layer(self):
        from image_processing_review_ui import ImageProcessingReviewUI as Base
        p=Base.params(self);p.pipeline_json=''
        stage=dict(enabled=self.layer_enabled.get(),kind='process',params=asdict(p))
        if p.mode=='HSV Filter':stage=dict(enabled=self.layer_enabled.get(),kind='HSV',output=self.hsv_output.get(),**{k:v.get() for k,v in self.hsv_vars.items()})
        self._layer_banks[self._layer_index]=stage

    def load_layer(self):
        from image_processing_review_ui import ProcessingParams
        s=self._layer_banks[self._layer_index]
        self.loading_params=True
        try:
            # Old recipes may contain the retired experimental AlongSub cap.
            p=ProcessingParams(**{k:v for k,v in s['params'].items() if k!='along_mad_cap'}) if s['kind']=='process' else ProcessingParams(mode='HSV Filter')
            self._set_panel_params(p)
            self.loading_params=True
            self.layer_enabled.set(s['enabled'])
            if s['kind']=='HSV':
                for k,var in self.hsv_vars.items():var.set(s[k])
                self.hsv_output.set(s['output'])
        finally:self.loading_params=False

    def switch_layer(self):
        self.capture_layer()
        self._layer_index=['第一層','第二層','第三層'].index(self.edit_layer.get())
        self.load_layer();self.schedule_update()

    def params(self):
        from image_processing_review_ui import ProcessingParams,ImageProcessingReviewUI as Base
        if not hasattr(self,'_layer_banks'):return Base.params(self)
        self.capture_layer()
        payload=dict(version=2,stages=self._layer_banks,output_layer=['第一層','第二層','第三層'].index(self.preview_layer.get())+1)
        return ProcessingParams(mode='Original',pipeline_json=json.dumps(payload,ensure_ascii=False))

    def set_params(self,p):
        from image_processing_review_ui import ProcessingParams
        value=json.loads(p.pipeline_json or '[]')
        if isinstance(value,dict):
            self._layer_banks=value['stages'];target=value['output_layer']
        else:
            raw=asdict(p);raw['pipeline_json']=''
            self._layer_banks=[dict(enabled=True,kind='process',params=raw)]+value
            while len(self._layer_banks)<3:self._layer_banks.append(dict(enabled=False,kind='process',params=asdict(ProcessingParams(mode='Original'))))
            target=3
        self.preview_layer.set(['第一層','第二層','第三層'][target-1]);self.load_layer()
