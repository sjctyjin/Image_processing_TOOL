"""Processed-image annotations; positive-only YOLO exports without Ultralytics."""
from __future__ import annotations
import copy, hashlib, json, math, queue, shutil, tempfile, threading, uuid
from dataclasses import asdict, fields
from review_diagnostics import start as start_diagnostics, traced, span, log, BUILD
from datetime import datetime
from pathlib import Path
from advanced_processing import CONTROLS, validate_advanced, PROCESSING_HELP, backend_status
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
from image_processing_review_ui import (ImageProcessingReviewUI as BaseUI, ProcessingParams,
    MODES, MODE_LABELS, GRAY_MORPHOLOGY_LABELS, apply_processing, cv_imread, cv_imwrite, photo_from_bgr)


cv_imread=traced('image.read')(cv_imread)
cv_imwrite=traced('image.encode_write')(cv_imwrite)
photo_from_bgr=traced('preview.photo_encode')(photo_from_bgr)
filedialog.askdirectory=traced('dialog.choose_directory')(filedialog.askdirectory)
filedialog.askopenfilename=traced('dialog.open_file')(filedialog.askopenfilename)
filedialog.asksaveasfilename=traced('dialog.save_file')(filedialog.asksaveasfilename)

@traced('json.atomic_write')
def atomic_json(path,data):
    path=Path(path); tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)


def read_params(data):
    if not isinstance(data,dict) or data.get('version',1)!=1: raise ValueError('參數 JSON 格式或版本無效')
    raw=data.get('params',data); values={}
    for key,default in asdict(ProcessingParams()).items():
        value=raw.get(key,default)
        if isinstance(default,bool):
            if not isinstance(value,bool): raise ValueError(f'{key} 必須為布林值')
        elif isinstance(default,(int,float)):
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value): raise ValueError(f'{key} 數值無效')
            if isinstance(default,int) and int(value)!=value: raise ValueError(f'{key} 必須為整數')
            value=type(default)(value)
        values[key]=value
    limits={'brightness':(-100,100),'contrast':(.1,3),'gamma':(.2,3),'clahe_clip':(0,8),'clahe_tile':(2,32),
        'sharpen':(0,3),'blur':(0,31),'threshold':(0,255),'adaptive_block':(3,101),'adaptive_c':(-30,30),
        'canny_low':(0,255),'canny_high':(0,255),'sobel_ksize':(1,7),'sobel_gain':(.1,10),
        'curvature_gain':(.1,20),'gray_levels':(2,32),'gray_morph_kernel':(3,31),
        'gray_morph_iterations':(0,4),'gray_morph_strength':(0,2)}
    for key,(lo,hi) in limits.items():
        if not lo<=values[key]<=hi: raise ValueError(f'{key} 超出範圍 {lo}–{hi}')
    if values['mode'] not in MODES or values['gray_morphology'] not in GRAY_MORPHOLOGY_LABELS: raise ValueError('未知處理模式')
    params=ProcessingParams(**values)
    validate_advanced(params)
    if not isinstance(params.rgb_json,str):raise ValueError('RGB 設定必須是 JSON 字串')
    if params.rgb_json or params.mode=='Custom RGB':
        from custom_rgb import decode as decode_rgb
        decode_rgb(params.rgb_json,read_params)
    if not isinstance(params.pipeline_json,str):raise ValueError('圖層設定必須是 JSON 字串')
    if params.pipeline_json:
        from processing_layers import decode
        decode(params.pipeline_json,read_params)
    return params


def disjoint(a,b):
    a,b=Path(a).resolve(),Path(b).resolve()
    return a!=b and a not in b.parents and b not in a.parents


def validate_boxes(boxes,w,h,names):
    if not boxes: raise ValueError('每張訓練圖片至少需要一個有效框')
    for b in boxes:
        if type(b['class_id']) is not int or not 0<=b['class_id']<len(names): raise ValueError('類別編號無效')
        xy=b['xyxy']
        if len(xy)!=4 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in xy): raise ValueError('框座標無效')
        x1,y1,x2,y2=xy
        if not(0<=x1<x2<=w and 0<=y1<y2<=h): raise ValueError('框必須在圖片內，且面積大於零')


class Workspace:
    @traced('workspace.create_or_load')
    def __init__(self,root,source=None,recursive=False):
        self.root=Path(root).resolve(); file=self.root/'project.json'
        if file.exists():
            self.data=json.loads(file.read_text(encoding='utf-8'))
            if self.data.get('version')!=1 or self.data.get('kind')!='processed_annotations': raise ValueError('不支援的工作區')
        else:
            if source is None: raise ValueError('找不到 project.json')
            if self.root.exists() and any(self.root.iterdir()): raise ValueError('請選擇空資料夾')
            if not disjoint(self.root,source): raise ValueError('工作區須與原圖資料夾分開，不能互相包含')
            self.root.mkdir(parents=True,exist_ok=True)
            self.data={'version':1,'kind':'processed_annotations','source':str(Path(source).resolve()),
                'recursive':bool(recursive),'classes':['spot','line'],'records':{}}
            self.save()
        if not disjoint(self.root,self.data['source']): raise ValueError('工作區不能與來源重疊')
        names=self.data['classes']
        if not names or any(not isinstance(n,str) or not n.strip() for n in names) or len(set(names))!=len(names): raise ValueError('類別清單無效')
        for rec in self.data['records'].values():
            validate_boxes(rec['boxes'],rec['width'],rec['height'],names); read_params(rec['params']); self.sample_path(rec)
    def save(self): atomic_json(self.root/'project.json',self.data)
    def delete_class(self,class_id):
        names=self.data['classes']
        if type(class_id) is not int or not 0<=class_id<len(names):raise ValueError('類別編號無效')
        if len(names)<=1:raise ValueError('至少必須保留一個標註類別')
        old=copy.deepcopy(self.data);removed_boxes=0;removed_records=0
        try:
            for key,rec in list(self.data['records'].items()):
                boxes=[]
                for box in rec['boxes']:
                    if box['class_id']==class_id:
                        removed_boxes+=1;continue
                    item=copy.deepcopy(box)
                    if item['class_id']>class_id:item['class_id']-=1
                    boxes.append(item)
                if boxes:rec['boxes']=boxes
                else:self.data['records'].pop(key);removed_records+=1
            names.pop(class_id);self.save()
        except Exception:
            self.data=old;raise
        return removed_boxes,removed_records
    def sample_path(self,rec):
        p=(self.root/rec['sample']).resolve()
        if self.root not in p.parents or not p.is_file(): raise ValueError('處理圖快照遺失或路徑無效')
        return p
    @traced('workspace.put')
    def put(self,source,image,params,boxes):
        key=str(Path(source).resolve()); old=copy.deepcopy(self.data['records'])
        if boxes:
            h,w=image.shape[:2]; validate_boxes(boxes,w,h,self.data['classes'])
            with span('snapshot.hash',shape=image.shape,nbytes=image.nbytes):
                digest=hashlib.sha256(image.tobytes()+str(image.shape).encode()).hexdigest()
            relative=f'samples/{digest}.png'; path=self.root/relative; path.parent.mkdir(exist_ok=True)
            if not path.exists():
                tmp=path.with_name(digest+'.tmp.png')
                if not cv_imwrite(tmp,image): raise IOError('無法儲存處理图')
                tmp.replace(path)
            self.data['records'][key]={'sample':relative,'width':w,'height':h,'params':asdict(params),'boxes':copy.deepcopy(boxes)}
        else: self.data['records'].pop(key,None)
        try:self.save()
        except Exception:self.data['records']=old;raise


def export_dataset(workspace,destination,val_fraction=.2,progress=None,cancel=None):
    dest=Path(destination).resolve(); records=copy.deepcopy(workspace.data['records']); names=list(workspace.data['classes'])
    if len(records)<2: raise ValueError('至少需要兩張已標註圖片，train / val 才能各有資料')
    if not 0<val_fraction<1: raise ValueError('驗證比例無效')
    if dest.exists() or not disjoint(dest,workspace.root) or not disjoint(dest,workspace.data['source']): raise ValueError('請使用獨立的新資料夾匯出')
    dest.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.dataset-building-',dir=dest.parent))
    try:
        for split in ('train','val'):
            for kind in ('images','labels'): (stage/kind/split).mkdir(parents=True)
        keys=sorted(records,key=lambda k:hashlib.sha256(k.encode()).hexdigest())
        nval=max(1,min(len(keys)-1,round(len(keys)*val_fraction))); manifest=[]
        for i,key in enumerate(keys):
            if cancel and cancel.is_set(): raise InterruptedError('已取消；未產生訓練資料集')
            rec=records[key]; w,h=rec['width'],rec['height']; validate_boxes(rec['boxes'],w,h,names)
            src=workspace.sample_path(rec); img=cv_imread(src)
            if img is None or img.shape[:2]!=(h,w):raise ValueError(f'處理圖損壞：{src}')
            split='val' if i<nval else 'train'; stem=hashlib.sha256(key.encode()).hexdigest()[:24]
            shutil.copyfile(src,stage/'images'/split/(stem+'.png')); lines=[]
            for box in rec['boxes']:
                x1,y1,x2,y2=box['xyxy']
                lines.append(f"{box['class_id']} {(x1+x2)/2/w:.10f} {(y1+y2)/2/h:.10f} {(x2-x1)/w:.10f} {(y2-y1)/h:.10f}")
            (stage/'labels'/split/(stem+'.txt')).write_text('\n'.join(lines)+'\n',encoding='utf-8')
            manifest.append({'source':key,'image':f'images/{split}/{stem}.png','params':rec['params'],'boxes':rec['boxes']})
            if progress:progress(i+1,len(keys))
        # JSON is valid YAML; no additional YAML package required by this UI.
        atomic_json(stage/'data.yaml',{'path':'.','train':'images/train','val':'images/val','nc':len(names),'names':names})
        atomic_json(stage/'export_manifest.json',{'version':1,'annotated_only':True,'split_policy':'source-sha256-order','records':manifest})
        if cancel and cancel.is_set():raise InterruptedError('已取消匯出')
        stage.rename(dest);return dest
    finally:
        if stage.exists():shutil.rmtree(stage)


def export_rfdetr(workspace,destination,val_fraction=.2,progress=None,cancel=None):
    dest=Path(destination).resolve()
    if dest.exists() or not disjoint(dest,workspace.root) or not disjoint(dest,workspace.data['source']):
        raise ValueError('請使用獨立的新資料夾匯出')
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.rfdetr-export-',dir=dest.parent) as temp:
        temp=Path(temp)
        intermediate=export_dataset(workspace,temp/'yolo',val_fraction,progress,cancel)
        manifest=json.loads((intermediate/'export_manifest.json').read_text(encoding='utf-8'))
        names=workspace.data['classes']
        used=sorted({b['class_id'] for r in manifest['records'] for b in r['boxes']})
        mapping={old:new for new,old in enumerate(used)}
        categories=[{'id':mapping[i],'name':names[i],'supercategory':'none'} for i in used]
        result=temp/'result';result.mkdir()
        train_used=set()
        for source_split,target_split in [('train','train'),('val','valid')]:
            folder=result/target_split;folder.mkdir()
            payload={'info':{'description':'RF-DETR detection dataset'},'licenses':[],
                     'images':[],'annotations':[],'categories':categories}
            for rec in manifest['records']:
                if Path(rec['image']).parts[1]!=source_split:continue
                if cancel and cancel.is_set():raise InterruptedError('已取消匯出')
                image=intermediate/rec['image'];size=cv_imread(image).shape
                filename=image.name;shutil.copyfile(image,folder/filename)
                image_id=len(payload['images'])+1
                payload['images'].append({'id':image_id,'file_name':filename,'width':size[1],'height':size[0]})
                for box in rec['boxes']:
                    cid=mapping[box['class_id']]
                    if source_split=='train':train_used.add(cid)
                    x0,y0,x1,y1=box['xyxy'];w=x1-x0;h=y1-y0
                    payload['annotations'].append({'id':len(payload['annotations'])+1,'image_id':image_id,
                        'category_id':cid,'bbox':[x0,y0,w,h],'area':w*h,'iscrowd':0})
            atomic_json(folder/'_annotations.coco.json',payload)
        missing=[c['name'] for c in categories if c['id'] not in train_used]
        if missing:raise ValueError(f'訓練集缺少類別 {missing}，請增加該類圖片或調整驗證比例')
        atomic_json(result/'export_summary.json',{'format':'RF-DETR COCO','classes':[c['name'] for c in categories],
            'class_id_map':mapping,'annotated_only':True,'test_split':False,
            'split_policy':'source-sha256-order','source_workspace':str(workspace.root)})
        (result/'README.txt').write_text(
            'RF-DETR COCO detection dataset. Use dataset_dir pointing to this folder.\n'
            'train/ and valid/ each contain images and _annotations.coco.json.\n'
            'No independent test split is included. Do not use test evaluation without a separate test dataset.\n'
            'Only annotated images are exported. Review video/source leakage before training.\n',encoding='utf-8')
        if cancel and cancel.is_set():raise InterruptedError('已取消匯出')
        result.rename(dest)
    return dest


from shared_layers import SharedLayers

class ReviewUI(SharedLayers,BaseUI):
    def __init__(self,root,start_folder):
        self.diagnostics=start_diagnostics()
        self.diagnostics.attach(root)
        self._hover_xy=None
        self._frame_serial=0
        self._displayed_frame=None
        self._pending_view=None
        self._choosing_class=False
        self._class_dialog=None
        self._nav_tag='ReviewNavigation'+str(id(self))
        self._image_keys={}
        self._list_states={}
        self._preview_cache_key=None
        self._preview_cache_image=None
        self.workspace=None; self.boxes=[]; self.selected=None; self.drag=None; self.loading_params=False
        self.jobs=queue.Queue(); self.worker=None; self.cancel=threading.Event(); self.undo_boxes=None
        super().__init__(root,start_folder)
        root.title('瑕疵影像工作室 · 診斷版 '+BUILD);root.geometry('1500x920');root.minsize(1180,760)
        root.protocol('WM_DELETE_WINDOW',self.close);self.poll_after_id=root.after(100,self.poll_jobs)

    def _build_ui(self):
        self.root.configure(bg='#eef2f7');self.root.option_add('*Font',('Microsoft JhengHei UI',10))
        s=ttk.Style(self.root);s.theme_use('clam');s.configure('.',background='#eef2f7',foreground='#243247')
        s.configure('TButton',padding=(10,7));s.configure('Accent.TButton',background='#176b87',foreground='white')
        s.map('Accent.TButton',background=[('active','#10546c')]);s.configure('TNotebook.Tab',padding=(12,8))
        header=ttk.Frame(self.root,padding=(16,10));header.pack(fill='x')
        ttk.Label(header,text='瑕疵影像工作室',font=('Microsoft JhengHei UI',18,'bold')).pack(side='left')
        ttk.Label(header,text='  01 調整影像   /   02 右側框選   /   03 匯出已標註資料').pack(side='left',padx=16)
        tools=ttk.Frame(self.root,padding=(16,0,16,8));tools.pack(fill='x')
        for text,cmd in [('開啟原圖',self.choose_folder),('建立標註工作區',self.new_workspace),('開啟標註工作區',self.open_workspace),('載入參數',self.load_params),('儲存參數',self.save_params)]:
            ttk.Button(tools,text=text,command=cmd).pack(side='left',padx=(0,5))
        ttk.Button(tools,text='開啟日誌',command=self.open_logs).pack(side='right',padx=5)
        ttk.Button(tools,text='匯出訓練資料集',style='Accent.TButton',command=self.export_training).pack(side='right')
        self.workspace_var=tk.StringVar(value='尚未建立工作區 · 框選時將要求選擇獨立儲存位置')
        ttk.Label(self.root,textvariable=self.workspace_var,padding=(18,0,18,8)).pack(fill='x')
        main=ttk.PanedWindow(self.root,orient='horizontal');main.pack(fill='both',expand=True,padx=16)
        left=ttk.Frame(main,width=200,padding=8);main.add(left,weight=1)
        ttk.Label(left,text='來源圖片',font=('Microsoft JhengHei UI',11,'bold')).pack(anchor='w')
        ttk.Label(left,textvariable=self.folder_var,wraplength=180).pack(fill='x',pady=6)
        ttk.Checkbutton(left,text='包含子資料夾',variable=self.recursive_var,command=self.reload_folder).pack(anchor='w')
        self.image_listbox=tk.Listbox(left,exportselection=False,borderwidth=0,highlightthickness=0,background='white',selectbackground='#176b87',selectforeground='white',width=23)
        self.image_listbox.pack(fill='both',expand=True,pady=8)
        nav=ttk.Frame(left);nav.pack(fill='x')
        ttk.Button(nav,text='上一張',command=self.prev_image).pack(side='left',expand=True,fill='x')
        ttk.Button(nav,text='下一張',command=self.next_image).pack(side='left',expand=True,fill='x')
        center=ttk.Frame(main,padding=8);main.add(center,weight=6)
        title=ttk.Frame(center);title.pack(fill='x')
        ttk.Label(title,text='原圖 · 僅供比對').pack(side='left',expand=True)
        ttk.Label(title,text='處理結果 · 在此標註',foreground='#176b87').pack(side='left',expand=True)
        preview=ttk.Frame(center);preview.pack(fill='both',expand=True,pady=8)
        self.original_canvas=self._make_image_canvas(preview);self.processed_canvas=self._make_image_canvas(preview)
        for c in (self.original_canvas,self.processed_canvas):c.master.pack(side='left',fill='both',expand=True,padx=3);c.configure(background='#17212f')
        bar=ttk.Frame(center);bar.pack(fill='x');self.tool_var=tk.StringVar(value='draw')
        for text,value in [('畫框','draw'),('選取 / 調整框','edit'),('平移','pan')]:ttk.Radiobutton(bar,text=text,variable=self.tool_var,value=value).pack(side='left',padx=4)
        ttk.Button(bar,text='適應視窗',command=lambda:self.zoom_var.set(1.)).pack(side='right')
        ttk.Label(center,text='← / A 上一張 · → / D 下一張 · 滾輪縮放 · 右鍵平移 · 切圖保留觀看位置').pack(anchor='w',pady=6)
        right=ttk.Frame(main,width=275,padding=8);main.add(right,weight=2)
        tabs=ttk.Notebook(right);tabs.pack(fill='both',expand=True)
        process=ttk.Frame(tabs);annotate=ttk.Frame(tabs,padding=8);export=ttk.Frame(tabs,padding=8)
        tabs.add(process,text='影像處理');tabs.add(annotate,text='標註');tabs.add(export,text='輸出')
        panel=self._make_scrollable_panel(process)
        self.build_layers(panel)
        ttk.Label(panel,text='處理模式').pack(anchor='w',pady=5)
        ttk.Combobox(panel,textvariable=self.mode_var,values=list(MODE_LABELS.values()),state='readonly',width=23).pack(fill='x')
        ttk.Label(panel,text='已標註圖片鎖定處理參數。\n刪除該圖所有框後可重新調整。',wraplength=245).pack(fill='x',pady=8)
        groups=[('基本影像',[('亮度','brightness',-100,100),('對比','contrast',.1,3),('Gamma','gamma',.2,3),('CLAHE','clahe_clip',0,8),('CLAHE 區塊','clahe_tile',2,32),('銳化','sharpen',0,3),('高斯模糊','blur',0,31)]),
            ('灰階瑕疵',[('形態學核心','gray_morph_kernel',3,31),('處理次數','gray_morph_iterations',0,4),('瑕疵強度','gray_morph_strength',0,2)]),
            ('進階模式',[('二值化門檻','threshold',0,255),('自適應區塊','adaptive_block',3,101),('自適應 C','adaptive_c',-30,30),('Canny 低門檻','canny_low',0,255),('Canny 高門檻','canny_high',0,255),('Sobel 核心','sobel_ksize',1,7),('Sobel 增益','sobel_gain',.1,10),('曲率增益','curvature_gain',.1,20),('灰階階數','gray_levels',2,32)])]
        groups.append(('亮帶針孔候選',[(label,key,lo,hi) for label,key,default,lo,hi in CONTROLS if key.startswith('pin_')]))
        groups.append(('幾何特徵／邊界 ROI',[(label,key,lo,hi) for label,key,default,lo,hi in CONTROLS if not key.startswith('pin_')]))
        ttk.Label(panel,text='亮帶針孔：先用輸出 3 檢查亮帶，再用 2 查看相對落差；0 是候選框診斷圖，不宜作為訓練輸入。此模式目前使用 CPU。',wraplength=245).pack(fill='x')
        ttk.Label(panel,text=PROCESSING_HELP + '\nRANSAC 紅點僅表示偏離，診斷圖不宜當訓練圖。',wraplength=245).pack(fill='x')
        for label,sliders in groups:
            group=ttk.LabelFrame(panel,text=label,padding=7);group.pack(fill='x',pady=5)
            if label=='灰階瑕疵':ttk.Combobox(group,textvariable=self.gray_morphology_var,values=list(GRAY_MORPHOLOGY_LABELS.values()),state='readonly',width=22).pack(fill='x')
            for label,name,lo,hi in sliders:
                row=ttk.Frame(group);row.pack(fill='x',pady=3);ttk.Label(row,text=label).pack(side='left')
                step=1 if isinstance(asdict(ProcessingParams())[name],int) else .05
                ttk.Spinbox(row,from_=lo,to=hi,increment=step,textvariable=getattr(self,name+'_var'),width=7).pack(side='right')
                var=getattr(self,name+'_var')
                slider=ttk.Scale(group,from_=lo,to=hi,
                    command=lambda v,var=var,step=step:var.set(int(round(float(v))) if step==1 else round(round(float(v)/step)*step,2)))
                slider.set(var.get());slider.pack(fill='x',pady=(0,4))
                var.trace_add('write',lambda *_,v=var,s=slider:self.sync_slider(v,s))
        ttk.Checkbutton(panel,text='二值化反相',variable=self.invert_var).pack(anchor='w',pady=5)
        self.class_var=tk.StringVar(value='spot');ttk.Label(annotate,text='瑕疵類別').pack(anchor='w')
        self.class_combo=ttk.Combobox(annotate,textvariable=self.class_var,values=['spot','line'],state='readonly');self.class_combo.pack(fill='x',pady=8)
        ttk.Button(annotate,text='新增類別',command=self.add_class).pack(fill='x')
        ttk.Button(annotate,text='刪除目前類別',command=self.delete_class).pack(fill='x',pady=(6,0))
        ttk.Label(annotate,text='目前圖片的框').pack(anchor='w',pady=(18,6))
        self.box_list=tk.Listbox(annotate,exportselection=False,height=12,borderwidth=0,highlightthickness=0);self.box_list.pack(fill='both',expand=True)
        for label,cmd in [('套用類別至選取框',self.reclassify),('刪除選取框',self.delete_box),('復原上次框編輯',self.undo)]:ttk.Button(annotate,text=label,command=cmd).pack(fill='x',pady=4)
        self.annotation_var=tk.StringVar();ttk.Label(annotate,textvariable=self.annotation_var,wraplength=245).pack(fill='x',pady=8)
        ttk.Label(export,text='訓練資料集',font=('Microsoft JhengHei UI',11,'bold')).pack(anchor='w')
        ttk.Label(export,text='只匯出有有效框的處理圖片。\nPNG 不含框線，位置另存 YOLO TXT。\n至少兩張，train / val 各有標註。',wraplength=245).pack(fill='x',pady=10)
        self.val_var=tk.IntVar(value=20);ttk.Label(export,text='驗證集比例（%）').pack(anchor='w')
        ttk.Spinbox(export,from_=1,to=99,textvariable=self.val_var,width=8).pack(anchor='w',pady=5)
        ttk.Button(export,text='匯出 RF-DETR COCO',style='Accent.TButton',command=lambda:self.export_training(rfdetr=True)).pack(fill='x',pady=8)
        ttk.Button(export,text='匯出 YOLO TXT',command=self.export_training).pack(fill='x',pady=4)
        ttk.Separator(export).pack(fill='x',pady=16)
        ttk.Label(export,text='一般處理圖（不加入訓練集）').pack(anchor='w')
        ttk.Button(export,text='批次輸出尚未標註圖片',command=self.batch_export).pack(fill='x',pady=8)
        ttk.Button(export,text='儲存目前處理圖',command=self.save_processed).pack(fill='x')
        ttk.Button(export,text='多張平均（同位置、已對齊圖片）',command=self.average_aligned_frames).pack(fill='x',pady=6)
        ttk.Label(export,text='每次輸出建立新資料夾。\n目前以圖片切分 train / val；\n同影片相鄰影格可能造成資料洩漏，\n請另外檢查切分結果。',wraplength=245).pack(fill='x',pady=10)
        bottom=ttk.Frame(self.root,padding=(16,8));bottom.pack(fill='x');self.status_var=tk.StringVar(value='就緒')
        ttk.Label(bottom,textvariable=self.status_var).pack(side='left',fill='x',expand=True)
        self.progress=ttk.Progressbar(bottom,length=160);self.progress.pack(side='left',padx=8)
        ttk.Button(bottom,text='取消匯出',command=self.cancel.set).pack(side='right')

    @staticmethod
    def sync_slider(var,slider):
        try:
            value=var.get()
            if abs(slider.get()-value)>1e-6:
                cmd=slider.cget('command');slider.configure(command='')
                try:slider.set(value)
                finally:slider.configure(command=cmd)
        except tk.TclError:pass

    def _bind_events(self):
        self.image_listbox.bind('<<ListboxSelect>>',self.on_list_select);self.box_list.bind('<<ListboxSelect>>',self.select_box)
        for f in fields(ProcessingParams):getattr(self,f.name+'_var').trace_add('write',lambda *_:self.schedule_update())
        self.zoom_var.trace_add('write',lambda *_:self.schedule_update())
        self.tool_var.trace_add('write',lambda *_:self.draw_annotation_cursor())
        self.root.bind('<Configure>',lambda e:self.schedule_update(200) if e.widget is self.root else None)
        self.root.bind('<Delete>',lambda e:self.delete_box() if e.widget in (self.processed_canvas,self.box_list) else None)
        self.root.bind('<Control-s>',lambda e:self.save_workspace())
        self.root.bind('<Control-z>',lambda e:self.undo() if e.widget in (self.processed_canvas,self.box_list) else None)
        # Run ahead of entry/spinbox class bindings, not after they consume keys.
        self.root.bind_class(self._nav_tag,'<KeyPress>',self.navigation_key)
        self.install_navigation(self.root)

    def install_navigation(self,widget):
        if widget.winfo_toplevel() is not self.root:return
        tags=widget.bindtags()
        if self._nav_tag not in tags:widget.bindtags((self._nav_tag,)+tags)
        for child in widget.winfo_children():self.install_navigation(child)

    def navigation_key(self,event):
        key=event.keysym.lower()
        windowing=self.root.tk.call('tk','windowingsystem')
        # On Windows the NumLock bit is Mod1 (0x8), not Alt (0x20000).
        # IMEs can change keysym; Windows virtual-key codes still identify A/D/arrows.
        if key not in ('left','right','a','d') and windowing=='win32':
            key={0x25:'left',0x27:'right',0x41:'a',0x44:'d'}.get(getattr(event,'keycode',None),key)
        if key not in ('left','right','a','d'):return
        state=int(event.state)
        alt_mask=0x20000 if windowing=='win32' else 0x8
        reason=None
        if state & (0x4|alt_mask):reason='ctrl_or_alt'
        elif self._choosing_class or self.root.grab_current() is not None:reason='modal_dialog'
        elif event.widget.winfo_toplevel() is not self.root:reason='other_window'
        log('NAV_KEY keysym=%s keycode=%s state=0x%X action=%s blocked=%s',
            event.keysym,getattr(event,'keycode',None),state,key,reason)
        if reason:return
        if key in ('left','a'):self.prev_image()
        else:self.next_image()
        return 'break'

    def prev_image(self):self.navigate(-1)
    def next_image(self):self.navigate(1)

    @traced('ui.navigate')
    def navigate(self,step):
        if self._choosing_class or not self.images:return
        index=max(0,min(len(self.images)-1,self.current_index+step))
        if index==self.current_index:return
        if self.drag and self.undo_boxes is not None:self.boxes=copy.deepcopy(self.undo_boxes)
        self.drag=None
        self.current_index=index;self.select_current_in_list();self.load_current_image()

    def _bind_canvas_mouse(self,canvas):
        canvas.bind('<ButtonPress-1>',self.press);canvas.bind('<B1-Motion>',self.motion);canvas.bind('<ButtonRelease-1>',self.release)
        canvas.bind('<MouseWheel>',self.on_canvas_wheel)
        canvas.bind('<ButtonPress-3>',lambda e:canvas.scan_mark(e.x,e.y))
        canvas.bind('<B3-Motion>',self.pan_motion);canvas.configure(cursor='crosshair')
        canvas.bind('<Motion>',self.cursor_motion)
        canvas.bind('<Enter>',self.cursor_motion)
        canvas.bind('<Leave>',self.cursor_leave)

    def _set_panel_params(self,params):
        self.loading_params=True
        try:
            for name,value in asdict(params).items():
                if name=='mode':value=MODE_LABELS[value]
                if name=='gray_morphology':value=GRAY_MORPHOLOGY_LABELS[value]
                getattr(self,name+'_var').set(value)
        finally:self.loading_params=False

    def schedule_update(self,delay_ms=80):
        if not self.loading_params:super().schedule_update(delay_ms)

    def current_key(self):
        return self.image_key(self.images[self.current_index]) if 0<=self.current_index<len(self.images) else None

    def record(self):return self.workspace.data['records'].get(self.current_key()) if self.workspace else None

    @traced('ui.reload_folder')
    def reload_folder(self):
        if self.workspace and Path(self.folder_var.get()).resolve()!=Path(self.workspace.data['source']).resolve():
            self.workspace=None;self.workspace_var.set('已切換來源 · 請建立或開啟對應工作區')
        self.current_processed_bgr=None;self.boxes=[];self.drag=None
        self._list_states={}
        super().reload_folder();self.refresh_list()

    def capture_view(self):
        if self.original_photo is None or self.processed_photo is None:
            return self._pending_view
        result=[]
        for canvas,photo in ((self.original_canvas,self.original_photo),(self.processed_canvas,self.processed_photo)):
            result.append((canvas.xview()[0]+canvas.winfo_width()/2/max(1,photo.width()),
                           canvas.yview()[0]+canvas.winfo_height()/2/max(1,photo.height())))
        return result

    def restore_view(self,state):
        if state is None:return
        for (canvas,photo),(cx,cy) in zip(
                ((self.original_canvas,self.original_photo),(self.processed_canvas,self.processed_photo)),state):
            if photo is None:continue
            canvas.xview_moveto(max(0,cx-canvas.winfo_width()/2/max(1,photo.width())))
            canvas.yview_moveto(max(0,cy-canvas.winfo_height()/2/max(1,photo.height())))

    @traced('ui.load_current_image')
    def load_current_image(self):
        self._pending_view=self.capture_view()
        if self.update_after_id:
            self.root.after_cancel(self.update_after_id);self.update_after_id=None
        self._frame_serial+=1;self._displayed_frame=None
        self._preview_cache_key=None;self._preview_cache_image=None
        self.zoom_anchor=None;self.drag=None
        self.boxes=[];self.selected=None;self.undo_boxes=None
        self.current_bgr=None;self.current_processed_bgr=None
        self.original_photo=None;self.processed_photo=None
        self._clear_canvas(self.original_canvas);self._clear_canvas(self.processed_canvas)
        try:
            if not 0<=self.current_index<len(self.images):return
            path=self.images[self.current_index];image=cv_imread(path)
            if image is None:raise ValueError(f'無法讀取：{path}')
            self.current_bgr=image;rec=self.record()
            if rec:
                self.boxes=copy.deepcopy(rec['boxes']);self.set_params(read_params(rec['params']))
            h,w=image.shape[:2]
            self.status_var.set(f'{self.current_index+1}/{len(self.images)}  {path.name}  {w}x{h} · 正在更新雙側預覽')
            log('FRAME_LOAD generation=%s source=%s',self._frame_serial,path)
            self.refresh_boxes();self.schedule_update(delay_ms=1)
        except Exception as exc:
            self.diagnostics.logger.exception('FRAME_LOAD_FAILED generation=%s',self._frame_serial)
            self.status_var.set(f'讀取失敗：{exc}');self.refresh_boxes()

    @traced('ui.update_preview')
    def update_preview(self):
        if self.update_after_id:
            self.root.after_cancel(self.update_after_id)
        self.update_after_id=None
        if self.drag:return
        try:
            rec=self.record()
            if rec:
                expected=read_params(rec['params'])
                if asdict(self.params())!=asdict(expected):
                    self.set_params(expected);self.status_var.set('已標註圖片鎖定處理參數；刪除全部框後可重新調整。')
                cache_key=('sample',str(self.workspace.root),rec['sample'])
                if self._preview_cache_key==cache_key:
                    processed=self._preview_cache_image
                else:
                    with span('preview.read_snapshot'):
                        processed=cv_imread(self.workspace.sample_path(rec))
            elif self.current_bgr is not None:
                params=read_params(asdict(self.params()))
                cache_key=('processed',self._frame_serial,self.current_key(),tuple(asdict(params).items()))
                if self._preview_cache_key==cache_key:
                    processed=self._preview_cache_image
                else:
                    with span('preview.apply_processing',shape=self.current_bgr.shape,params=asdict(params)):
                        processed=apply_processing(self.current_bgr,params)
            else:return
            if processed is None:raise ValueError('處理圖快照無法解碼')
            self._preview_cache_key=cache_key;self._preview_cache_image=processed
            zoom=float(self.zoom_var.get())
            view=self._pending_view if self._pending_view is not None else self.capture_view()
            # Prepare both photos before publishing either side.
            original_photo=photo_from_bgr(self._fit_for_canvas(self.current_bgr,self.original_canvas,zoom))
            processed_photo=photo_from_bgr(self._fit_for_canvas(processed,self.processed_canvas,zoom))
            self.original_photo=original_photo;self.processed_photo=processed_photo
            self.current_processed_bgr=processed
            self._draw_on_canvas(self.original_canvas,original_photo)
            self._draw_on_canvas(self.processed_canvas,processed_photo)
            self.restore_view(view);self._pending_view=None
            self._apply_zoom_anchor()
            self._displayed_frame=self._frame_serial;self.draw_boxes()
            log('FRAME_DISPLAY generation=%s source=%s zoom=%s',self._frame_serial,self.current_key(),zoom)
            acceleration = ' · 已儲存快照（參數鎖定）' if rec else f' · 預覽／輸出：{self.preview_layer.get()}'
            self.status_var.set(f'{self.current_index+1}/{len(self.images)}  {self.images[self.current_index].name} · 雙側預覽已同步{acceleration}')
        except Exception as exc:
            self.diagnostics.logger.exception('PREVIEW_FAILED')
            self._displayed_frame=None;self.current_processed_bgr=None
            self.original_photo=None;self.processed_photo=None
            self._clear_canvas(self.original_canvas);self._clear_canvas(self.processed_canvas)
            self.status_var.set(f'處理失敗：{exc}')

    def image_key(self,path):
        # Resolve a source once; never issue filesystem queries for every box edit.
        key=self._image_keys.get(path)
        if key is None:
            key=str(path.resolve());self._image_keys[path]=key
        return key

    def on_list_select(self,event):
        selected=self.image_listbox.curselection()
        if not selected or int(selected[0])==self.current_index:
            return
        self.current_index=int(selected[0]);self.load_current_image()

    @traced('ui.refresh_list')
    def refresh_list(self,current_only=False):
        records=self.workspace.data['records'] if self.workspace else {}
        if current_only:
            indexes=[self.current_index] if self.current_index>=0 else []
        elif not records and not self._list_states:
            log('LIST_REFRESH skipped: no annotation states changed')
            return
        else:indexes=range(len(self.images))
        changed=0
        for i in indexes:
            path=self.images[i]
            marked=bool(records) and self.image_key(path) in records
            if self._list_states.get(i,False)==marked:continue
            # Colors change in place: no deletion, insertion or selection events.
            self.image_listbox.itemconfigure(i,foreground='#087c66' if marked else '#243247')
            self._list_states[i]=marked;changed+=1
        log('LIST_REFRESH rows=%s changed=%s current_only=%s',len(self.images),changed,current_only)

    @traced('ui.refresh_boxes')
    def refresh_boxes(self):
        self.box_list.delete(0,'end');names=self.workspace.data['classes'] if self.workspace else ['spot','line']
        self.class_combo.configure(values=names)
        if self.class_var.get() not in names:self.class_var.set(names[0])
        for i,b in enumerate(self.boxes):self.box_list.insert('end',f"{i+1:02d}  {names[b['class_id']]}")
        if self.selected is not None and self.selected<len(self.boxes):self.box_list.selection_set(self.selected)
        count=len(self.workspace.data['records']) if self.workspace else 0
        self.annotation_var.set(f'此圖 {len(self.boxes)} 個框 · 工作區 {count} 張已標註\n框編輯完成後自動儲存')
        self.draw_boxes()

    def pan_motion(self,event):
        event.widget.scan_dragto(event.x,event.y,gain=1)
        self.cursor_motion(event)

    def _clear_canvas(self,canvas):
        super()._clear_canvas(canvas)
        if canvas is self.processed_canvas and canvas is not None:
            canvas.configure(cursor='crosshair')

    def cursor_motion(self,event):
        if event.widget is not self.processed_canvas:return
        self._hover_xy=(event.x,event.y)
        self.draw_annotation_cursor()

    def cursor_leave(self,event):
        if event.widget is not self.processed_canvas:return
        self._hover_xy=None
        self.processed_canvas.delete('annotation_cursor')
        self.processed_canvas.configure(cursor='crosshair')

    def draw_annotation_cursor(self):
        c=self.processed_canvas
        if c is None:return
        c.delete('annotation_cursor')
        if (self._hover_xy is None or self.processed_photo is None or
                self._displayed_frame!=self._frame_serial or self._choosing_class or self.tool_var.get()=='pan'):
            c.configure(cursor='fleur' if self.tool_var.get()=='pan' else 'crosshair');return
        x,y=self._hover_xy;x=c.canvasx(x);y=c.canvasy(y)
        if not (0<=x<=self.processed_photo.width() and 0<=y<=self.processed_photo.height()):
            c.configure(cursor='crosshair');return
        c.configure(cursor='none')
        # Fixed screen-pixel size; center gap keeps the exact defect point visible.
        for dx1,dy1,dx2,dy2 in ((-18,0,-4,0),(4,0,18,0),(0,-18,0,-4),(0,4,0,18)):
            coords=(x+dx1,y+dy1,x+dx2,y+dy2)
            c.create_line(*coords,fill='#0b1220',width=6,tags='annotation_cursor')
            c.create_line(*coords,fill='#ff36d2',width=3,tags='annotation_cursor')
        c.tag_raise('annotation_cursor')

    @staticmethod
    def draw_contrast_box(canvas,coords,color,tag):
        canvas.create_rectangle(*coords,outline='#0b1220',width=6,tags=tag)
        canvas.create_rectangle(*coords,outline=color,width=3,tags=tag)

    def draw_boxes(self):
        c=self.processed_canvas;c.delete('boxes')
        if self.current_processed_bgr is None or self.processed_photo is None:return
        h,w=self.current_processed_bgr.shape[:2];sx=self.processed_photo.width()/w;sy=self.processed_photo.height()/h
        names=self.workspace.data['classes'] if self.workspace else ['spot','line']
        for i,b in enumerate(self.boxes):
            x1,y1,x2,y2=b['xyxy'];coords=(x1*sx,y1*sy,x2*sx,y2*sy)
            color='#ff36d2' if i==self.selected else '#00e5ff'
            self.draw_contrast_box(c,coords,color,'boxes')
            text=c.create_text(coords[0]+5,coords[1]+5,text=f"{i+1} {names[b['class_id']]}",
                anchor='nw',fill=color,font=('Microsoft JhengHei UI',10,'bold'),tags='boxes')
            bounds=c.bbox(text)
            if bounds:
                left,top,right,bottom=bounds
                bg=c.create_rectangle(left-3,top-2,right+3,bottom+2,fill='#0b1220',outline=color,tags='boxes')
                c.tag_lower(bg,text)
            if i==self.selected:
                for x,y in [(coords[0],coords[1]),(coords[2],coords[1]),(coords[0],coords[3]),(coords[2],coords[3])]:
                    c.create_rectangle(x-5,y-5,x+5,y+5,fill=color,outline='#0b1220',width=2,tags='boxes')
        self.draw_annotation_cursor()

    def point(self,event,clamp=False):
        if self._displayed_frame!=self._frame_serial:return None
        if self.current_processed_bgr is None or self.processed_photo is None:return None
        h,w=self.current_processed_bgr.shape[:2]
        x=self.processed_canvas.canvasx(event.x)*w/self.processed_photo.width();y=self.processed_canvas.canvasy(event.y)*h/self.processed_photo.height()
        if not clamp and not(0<=x<=w and 0<=y<=h):return None
        return max(0,min(w,x)),max(0,min(h,y))

    def on_canvas_wheel(self,event):
        if self.drag:return "break"
        return super().on_canvas_wheel(event)

    @traced('ui.press')
    def press(self,event):
        event.widget.focus_set()
        if event.widget is not self.processed_canvas or self.tool_var.get()=='pan':
            self.drag=('pan',);event.widget.scan_mark(event.x,event.y);return
        if self.update_after_id:
            self.root.after_cancel(self.update_after_id);self.update_after_id=None;self.update_preview()
        p=self.point(event)
        if p is None or not self.ensure_workspace():return
        self.remember_edit()
        if self.tool_var.get()=='draw':self.selected=None;self.drag=('draw',p)
        else:
            self.selected=None
            h,w=self.current_processed_bgr.shape[:2];tol=9*w/self.processed_photo.width()
            for i in reversed(range(len(self.boxes))):
                b=self.boxes[i]['xyxy'];x1,y1,x2,y2=b
                for xi,yi in [(0,1),(2,1),(0,3),(2,3)]:
                    if abs(p[0]-b[xi])<=tol and abs(p[1]-b[yi])<=tol:
                        self.selected=i;self.drag=('resize',p,list(b),xi,yi);break
                if self.selected is not None:break
                if x1<=p[0]<=x2 and y1<=p[1]<=y2:self.selected=i;self.drag=('move',p,list(b));break
            self.refresh_boxes()

    def motion(self,event):
        self.cursor_motion(event)
        if not self.drag:return
        kind=self.drag[0]
        if kind=='pan':event.widget.scan_dragto(event.x,event.y,gain=1);return
        p=self.point(event,True)
        if p is None:return
        if kind=='draw':
            c=self.processed_canvas;c.delete('draft');h,w=self.current_processed_bgr.shape[:2]
            sx=self.processed_photo.width()/w;sy=self.processed_photo.height()/h;a=self.drag[1]
            self.draw_contrast_box(c,(a[0]*sx,a[1]*sy,p[0]*sx,p[1]*sy),'#ff36d2','draft')
            c.tag_raise('annotation_cursor')
        elif self.selected is not None:
            b=list(self.drag[2]);h,w=self.current_processed_bgr.shape[:2]
            if kind=='move':
                dx=max(-b[0],min(w-b[2],p[0]-self.drag[1][0]));dy=max(-b[1],min(h-b[3],p[1]-self.drag[1][1]))
                b=[b[0]+dx,b[1]+dy,b[2]+dx,b[3]+dy]
            else:b[self.drag[3]]=p[0];b[self.drag[4]]=p[1]
            self.boxes[self.selected]['xyxy']=[min(b[0],b[2]),min(b[1],b[3]),max(b[0],b[2]),max(b[1],b[3])];self.draw_boxes()

    @traced('ui.choose_box_class')
    def choose_box_class(self):
        names=self.workspace.data['classes']
        choice=tk.StringVar(value=self.class_var.get() if self.class_var.get() in names else names[0])
        result=[None]
        dialog=tk.Toplevel(self.root);dialog.withdraw();dialog.title('選擇此框的瑕疵種類')
        dialog.transient(self.root);dialog.resizable(False,False)
        panel=ttk.Frame(dialog,padding=18);panel.pack(fill='both',expand=True)
        ttk.Label(panel,text='這個框是哪一種瑕疵？',font=('Microsoft JhengHei UI',12,'bold')).pack(anchor='w')
        ttk.Label(panel,text='預設沿用上次選擇；Enter 確認，Esc 取消此框。').pack(anchor='w',pady=(6,12))
        combo=ttk.Combobox(panel,textvariable=choice,values=names,state='readonly',width=30);combo.pack(fill='x')
        buttons=ttk.Frame(panel);buttons.pack(fill='x',pady=(16,0))
        def confirm(event=None):
            if choice.get() in names:result[0]=names.index(choice.get());dialog.destroy()
            return 'break'
        def cancel(event=None):dialog.destroy();return 'break'
        ttk.Button(buttons,text='取消此框',command=cancel).pack(side='left')
        ttk.Button(buttons,text='確認類別',style='Accent.TButton',command=confirm).pack(side='right')
        dialog.bind('<Return>',confirm);dialog.bind('<Escape>',cancel);dialog.protocol('WM_DELETE_WINDOW',cancel)
        self._choosing_class=True;self._class_dialog=dialog;self._class_choice_var=choice
        self.draw_annotation_cursor()
        try:
            dialog.update_idletasks()
            x=self.root.winfo_rootx()+max(0,(self.root.winfo_width()-dialog.winfo_reqwidth())//2)
            y=self.root.winfo_rooty()+max(0,(self.root.winfo_height()-dialog.winfo_reqheight())//2)
            dialog.geometry(f'+{x}+{y}');dialog.deiconify();dialog.grab_set();combo.focus_set()
            self.root.wait_window(dialog)
        finally:
            self._choosing_class=False;self._class_dialog=None
            try:self.processed_canvas.focus_set()
            except tk.TclError:pass
        if result[0] is not None:self.class_var.set(names[result[0]])
        log('BOX_CLASS_CHOICE result=%s',result[0])
        return result[0]

    @traced('ui.release')
    def release(self,event):
        if not self.drag:return
        kind=self.drag[0];candidate=None
        if kind=='draw':
            p=self.point(event,True);a=self.drag[1]
            if p and abs(p[0]-a[0])>=1 and abs(p[1]-a[1])>=1:
                candidate=[min(a[0],p[0]),min(a[1],p[1]),max(a[0],p[0]),max(a[1],p[1])]
        self.drag=None
        try:
            if candidate is not None:
                generation=self._frame_serial;class_id=self.choose_box_class()
                if class_id is not None and generation==self._frame_serial:
                    self.boxes.append({'class_id':class_id,'xyxy':candidate});self.selected=len(self.boxes)-1;self.persist()
                else:self.refresh_boxes()
            elif kind in ('move','resize'):self.persist()
        finally:
            self.processed_canvas.delete('draft')
            self.draw_annotation_cursor()

    @traced('ui.persist')
    def persist(self):
        try:
            self.workspace.put(self.current_key(),self.current_processed_bgr,self.params(),self.boxes)
            rec=self.record()
            if rec:
                self._preview_cache_key=('sample',str(self.workspace.root),rec['sample'])
                self._preview_cache_image=self.current_processed_bgr
            self.status_var.set('已自動儲存處理圖與標註；未標註圖片不會進入訓練集。')
        except Exception as exc:
            self.diagnostics.logger.exception('ANNOTATION_SAVE_FAILED')
            self.boxes=copy.deepcopy(self.undo_boxes or []);messagebox.showerror('儲存失敗，已還原本次框編輯',str(exc))
        if self.selected is not None and self.selected>=len(self.boxes):self.selected=None
        self.refresh_boxes();self.refresh_list(current_only=True)

    def select_box(self,event=None):
        sel=self.box_list.curselection();self.selected=sel[0] if sel else None;self.draw_boxes()
    @traced('ui.delete_box')
    def delete_box(self):
        if self.selected is None:return
        self.remember_edit();self.boxes.pop(self.selected);self.selected=None;self.persist()
    @traced('ui.remember_edit')
    def remember_edit(self):
        self.undo_boxes=copy.deepcopy(self.boxes)
        self.undo_params=self.params()
        self.undo_image=self.current_processed_bgr
    @traced('ui.undo')
    def undo(self):
        if self.undo_boxes is None or not self.workspace:return
        old_boxes=copy.deepcopy(self.boxes);old_params=self.params();old_image=self.current_processed_bgr
        self.boxes=copy.deepcopy(self.undo_boxes)
        self.set_params(self.undo_params);self.current_processed_bgr=self.undo_image
        self.undo_boxes=old_boxes;self.undo_params=old_params;self.undo_image=old_image
        self.selected=None;self.persist();self.schedule_update(1)
    def reclassify(self):
        if self.selected is None:return
        self.remember_edit()
        self.boxes[self.selected]['class_id']=self.workspace.data['classes'].index(self.class_var.get());self.persist()
    def ensure_workspace(self):
        if not self.workspace:self.new_workspace()
        return self.workspace is not None
    @traced('ui.new_workspace')
    def new_workspace(self):
        if not self.images:messagebox.showinfo('工作區','請先開啟原圖資料夾');return
        path=filedialog.askdirectory(title='選擇空資料夾作為標註工作區（與原圖分開）')
        if not path:return
        try:
            if (Path(path)/'project.json').exists():raise ValueError('此資料夾已有工作區，請使用「開啟標註工作區」')
            self.workspace=Workspace(path,self.folder_var.get(),self.recursive_var.get())
            self.workspace_var.set(f'自動儲存工作區：{self.workspace.root}');self.boxes=[];self.selected=None;self.refresh_boxes();self.refresh_list()
        except Exception as exc:
            self.diagnostics.logger.exception('WORKSPACE_CREATE_FAILED')
            messagebox.showerror('無法建立工作區',str(exc))
    @traced('ui.open_workspace')
    def open_workspace(self):
        path=filedialog.askdirectory(title='開啟含 project.json 的標註工作區')
        if not path:return
        try:
            ws=Workspace(path);self.folder_var.set(ws.data['source']);self.recursive_var.set(ws.data['recursive']);self.workspace=ws
            self.workspace_var.set(f'自動儲存工作區：{ws.root}');self.reload_folder();self.refresh_boxes()
        except Exception as exc:messagebox.showerror('開啟失敗',str(exc))
    @traced('ui.save_workspace')
    def save_workspace(self):
        if self.workspace:
            try:self.workspace.save();self.status_var.set('工作區已儲存')
            except Exception as exc:messagebox.showerror('儲存失敗',str(exc))
    def add_class(self):
        if not self.ensure_workspace():return
        name=simpledialog.askstring('新增類別','輸入瑕疵類別名稱：',parent=self.root)
        if not name or not name.strip():return
        name=name.strip()
        if name in self.workspace.data['classes']:return
        self.workspace.data['classes'].append(name)
        try:self.workspace.save()
        except Exception as exc:self.workspace.data['classes'].pop();messagebox.showerror('儲存失敗',str(exc));return
        self.class_var.set(name);self.refresh_boxes()
    @traced('ui.delete_class')
    def delete_class(self):
        if not self.workspace:return
        names=self.workspace.data['classes'];name=self.class_var.get()
        if name not in names:return
        if len(names)<=1:
            messagebox.showinfo('無法刪除','至少必須保留一個標註類別。');return
        class_id=names.index(name)
        used=sum(box['class_id']==class_id for rec in self.workspace.data['records'].values() for box in rec['boxes'])
        affected=sum(any(box['class_id']==class_id for box in rec['boxes']) for rec in self.workspace.data['records'].values())
        detail=(f'類別「{name}」目前有 {used} 個框，分布在 {affected} 張圖片。\n'
                '刪除後，這些框會一併刪除；其他類別編號會自動重排。\n\n') if used else ''
        if not messagebox.askyesno('刪除標註類別',detail+f'確定要刪除類別「{name}」嗎？',parent=self.root):return
        try:
            removed_boxes,removed_records=self.workspace.delete_class(class_id)
        except Exception as exc:
            messagebox.showerror('刪除失敗',str(exc));return
        remaining=self.workspace.data['classes']
        self.class_var.set(remaining[min(class_id,len(remaining)-1)])
        self.load_current_image();self.refresh_list()
        self.status_var.set(f'已刪除類別「{name}」及 {removed_boxes} 個框；{removed_records} 張圖片已改回未標註。')
    def save_params(self):
        path=filedialog.asksaveasfilename(title='儲存處理參數',defaultextension='.json',initialfile='preprocessing.json',filetypes=[('JSON','*.json')])
        if path:
            try:atomic_json(path,{'version':1,'params':asdict(read_params(asdict(self.params())))})
            except Exception as exc:messagebox.showerror('儲存失敗',str(exc))

    def average_aligned_frames(self):
        if self.worker and self.worker.is_alive():
            messagebox.showinfo('處理中','請等目前工作完成');return
        paths=filedialog.askopenfilenames(title='選擇同位置、同曝光、已對齊的原始影像',filetypes=[('圖片','*.png *.bmp *.jpg *.jpeg *.tif *.tiff')])
        if len(paths)<2:return
        if not messagebox.askyesno('確認影像已對齊','只適用同一工件、同位置、同曝光的影像。\n不會自動對齊；移動或旋轉會讓瑕疵模糊。\n確認仍要平均嗎？'):return
        dest=self.destination('averaged_frames')
        if not dest:return
        from pinhole_processing import average_frames
        self.launch_job(lambda:average_frames([Path(p) for p in paths],cv_imread,cv_imwrite,dest,self.cancel))
    def load_params(self):
        if self.boxes:messagebox.showinfo('參數已鎖定','請切換到尚未標註圖片，或先刪除此圖所有框');return
        path=filedialog.askopenfilename(filetypes=[('JSON','*.json')])
        if path:
            try:self.set_params(read_params(json.loads(Path(path).read_text(encoding='utf-8'))));self.schedule_update(1)
            except Exception as exc:messagebox.showerror('參數無法載入',str(exc))
    def destination(self,prefix):
        parent=filedialog.askdirectory(title='選擇輸出位置（將建立獨立新資料夾）')
        if not parent:return None
        dest=Path(parent)/(prefix+'_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])
        if not disjoint(dest,self.folder_var.get()) or (self.workspace and not disjoint(dest,self.workspace.root)):
            messagebox.showerror('位置不適合','輸出不能放在原圖或標註工作區內');return None
        return dest
    def launch_job(self,fn):
        if self.worker and self.worker.is_alive():messagebox.showinfo('處理中','請等目前匯出完成');return
        self.cancel.clear()
        def run():
            try:self.jobs.put(('done',str(fn())))
            except Exception as exc:self.jobs.put(('error',str(exc)))
        self.worker=threading.Thread(target=run,daemon=True);self.worker.start()
    @traced('ui.export_training')
    def export_training(self, rfdetr=False):
        if not self.workspace or len(self.workspace.data['records'])<2:messagebox.showinfo('需要標註圖片','至少標註兩張圖片才能匯出可訓練資料集');return
        try:
            ratio=int(self.val_var.get())/100
            if not 0<ratio<1:raise ValueError()
        except Exception:messagebox.showerror('比例無效','請輸入 1–99');return
        dest=self.destination('rfdetr_dataset' if rfdetr else 'annotated_dataset')
        if dest:
            snapshot=copy.copy(self.workspace);snapshot.data=copy.deepcopy(self.workspace.data)
            self.launch_job(lambda:(export_rfdetr if rfdetr else export_dataset)(snapshot,dest,ratio,lambda i,n:self.jobs.put(('progress',(i,n))),self.cancel))
    def export_processed_files(self,files,params,dest):
        stage=Path(tempfile.mkdtemp(prefix='.processed-building-',dir=dest.parent))
        try:
            for i,path in enumerate(files):
                if self.cancel.is_set():raise InterruptedError('已取消一般圖片輸出')
                img=cv_imread(path)
                if img is None:raise ValueError(f'無法讀取：{path}')
                name=path.stem[:70]+'_'+hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:16]+'.png'
                if not cv_imwrite(stage/name,apply_processing(img,params)):raise IOError(f'儲存失敗：{name}')
                self.jobs.put(('progress',(i+1,len(files))))
            atomic_json(stage/'preprocessing.json',{'version':1,'params':asdict(params)});atomic_json(stage/'sources.json',[str(p) for p in files])
            if self.cancel.is_set():raise InterruptedError('已取消一般圖片輸出')
            stage.rename(dest);return dest
        finally:
            if stage.exists():shutil.rmtree(stage)
    @traced('ui.batch_export')
    def batch_export(self):
        marked=self.workspace.data['records'] if self.workspace else {};files=[p for p in self.images if self.image_key(p) not in marked]
        if not files:messagebox.showinfo('批次輸出','沒有尚未標註的圖片');return
        try:params=read_params(asdict(self.params()))
        except Exception as exc:messagebox.showerror('參數錯誤',str(exc));return
        dest=self.destination('unannotated_processed')
        if dest:self.launch_job(lambda:self.export_processed_files(files,params,dest))
    def save_processed(self):
        if self.boxes:messagebox.showinfo('已標註圖片','此圖與標註已存入工作區，請使用「匯出訓練資料集」');return
        if self.current_bgr is None:return
        try:params=read_params(asdict(self.params()))
        except Exception as exc:messagebox.showerror('參數錯誤',str(exc));return
        dest=self.destination('unannotated_processed')
        if dest:
            files=[self.images[self.current_index]];self.launch_job(lambda:self.export_processed_files(files,params,dest))
    def poll_jobs(self):
        try:
            while True:
                kind,value=self.jobs.get_nowait()
                if kind=='progress':
                    i,n=value;self.progress.configure(value=i,maximum=n);self.status_var.set(f'匯出中 {i}/{n}')
                elif kind=='done':self.status_var.set(f'已匯出：{value}');messagebox.showinfo('匯出完成',f'輸出資料夾：\n{value}')
                else:self.status_var.set(value);messagebox.showerror('匯出未完成',value)
        except queue.Empty:pass
        self.poll_after_id=self.root.after(100,self.poll_jobs)
    @traced('preview.resize')
    def _fit_for_canvas(self,image,canvas,zoom):
        return super()._fit_for_canvas(image,canvas,zoom)

    @traced('preview.canvas_draw')
    def _draw_on_canvas(self,canvas,photo):
        return super()._draw_on_canvas(canvas,photo)

    def open_logs(self):
        import os
        log('OPEN_LOG_FOLDER path=%s',self.diagnostics.log_path.parent)
        os.startfile(str(self.diagnostics.log_path.parent))

    def close(self):
        if self.worker and self.worker.is_alive():self.cancel.set();self.status_var.set('正在取消匯出，請稍後再關閉');return
        for token in (self.update_after_id,getattr(self,'poll_after_id',None)):
            if token:
                try:self.root.after_cancel(token)
                except tk.TclError:pass
        self.root.unbind_class(self._nav_tag,'<KeyPress>')
        self.diagnostics.detach(self.root)
        self.root.destroy()


def verify_packaged_app(report):
    """Exercise bundled Tk/OpenCV, annotation snapshots and export; no user images."""
    import numpy as np
    import traceback
    ui=None
    try:
        with tempfile.TemporaryDirectory(prefix='review-package-check-') as tmp:
            base=Path(tmp);source=base/'source';source.mkdir()
            image=np.random.default_rng(9).integers(0,256,(96,128,3),dtype=np.uint8)
            for name in ('a.png','b.png','unmarked.png'):
                if not cv_imwrite(source/name,image):raise IOError('PNG encode failed')
            root=tk.Tk();root.withdraw();ui=ReviewUI(root,source)
            ui.workspace=Workspace(base/'work',source)
            ui.set_params(ProcessingParams(mode='Grayscale'));ui.update_preview()
            ui.boxes=[{'class_id':0,'xyxy':[10,10,70,80]}];ui.remember_edit();ui.persist()
            ui.next_image();ui.update_preview()
            ui.boxes=[{'class_id':0,'xyxy':[20,15,90,75]}];ui.remember_edit();ui.persist()
            root.update()
            loaded=Workspace(base/'work');output=export_dataset(loaded,base/'dataset')
            images=list((output/'images').rglob('*.png'));labels=list((output/'labels').rglob('*.txt'))
            assert len(images)==len(labels)==2
            assert all(p.read_text().strip() for p in labels)
            assert root.tk.call('info','patchlevel')
            ui.close();ui=None
            atomic_json(report,{'ok':True,'tk':True,'opencv':True,'annotation_module':True,
                'workspace_reload':True,'export_images':len(images),'nonempty_labels':len(labels),'unmarked_excluded':True,'diagnostic_build':BUILD,'log_path':str(start_diagnostics().log_path)})
        return 0
    except Exception:
        if ui:
            try:ui.close()
            except Exception:pass
        atomic_json(report,{'ok':False,'error':traceback.format_exc()})
        return 1
