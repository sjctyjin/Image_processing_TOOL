import sys,time,tempfile,json
from pathlib import Path
from unittest.mock import patch
import tkinter as tk
import numpy as np
sys.path.insert(0,'D:/2026/Data/0615_vedio')
from image_review_workspace import ReviewUI,cv_imwrite
with tempfile.TemporaryDirectory(prefix='review-diag-test-') as d:
    base=Path(d);source=base/'source';source.mkdir();cv_imwrite(source/'first.png',np.zeros((120,200,3),dtype=np.uint8))
    root=tk.Tk();root.withdraw();ui=ReviewUI(root,source);root.update();ui.update_preview()
    ui.images=[source/'first.png']+[source/f'frame_{i:06d}.png' for i in range(4999)]
    ui.current_index=0;ui.image_listbox.delete(0,'end')
    for p in ui.images:ui.image_listbox.insert('end',p.name)
    timings={}
    with patch('image_review_workspace.filedialog.askdirectory',return_value=str(base/'work')):
        begin=time.perf_counter();ui.new_workspace();timings['workspace_5000_ms']=(time.perf_counter()-begin)*1000
    with patch.object(ui.image_listbox,'delete',side_effect=AssertionError('list must not be rebuilt')):
        ui.boxes=[{'class_id':0,'xyxy':[10,10,60,60]}];ui.remember_edit()
        begin=time.perf_counter();ui.persist();timings['first_box_5000_ms']=(time.perf_counter()-begin)*1000
        ui.selected=0;begin=time.perf_counter();ui.delete_box();timings['delete_last_5000_ms']=(time.perf_counter()-begin)*1000
    assert not ui.record()
    root.update();time.sleep(11.2);root.update();time.sleep(1.2);root.update()
    log_path=ui.diagnostics.log_path;stack_path=ui.diagnostics.stack_path
    text=log_path.read_text(encoding='utf-8');stacks=stack_path.read_text(encoding='utf-8')
    assert 'UI_STALL' in text and 'UI_RECOVERED' in text
    assert 'Timeout (0:00:10)' in stacks
    assert 'stage=json.atomic_write' in text and 'stage=snapshot.hash' in text and 'stage=image.encode_write' in text
    assert 'ui.new_workspace' in text and 'ui.delete_box' in text
    print(json.dumps({'timings':timings,'watchdog':'PASS','native_timeout':'PASS','log':str(log_path)},indent=2))
    ui.close()
