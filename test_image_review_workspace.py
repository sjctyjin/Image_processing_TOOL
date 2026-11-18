import copy, importlib.util, json, sys, tempfile, threading, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import tkinter as tk
from image_review_workspace import *


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='image-review-test-')
        self.root=Path(self.temp.name);self.source=self.root/'original';self.source.mkdir()
        self.params=ProcessingParams(mode='Grayscale')
        self.image=np.random.default_rng(42).integers(0,256,(120,200,3),dtype=np.uint8)
        self.processed=apply_processing(self.image,self.params)
        for name in ['a.png','b.png','unmarked.png']:cv_imwrite(self.source/name,self.image)
        self.ws=Workspace(self.root/'workspace',self.source)
        self.boxes=[{'class_id':0,'xyxy':[10.,20.,90.,80.]}]
    def tearDown(self):self.temp.cleanup()
    def add(self):
        for name in ['a.png','b.png']:self.ws.put(self.source/name,self.processed,self.params,self.boxes)
    def test_positive_only_exact_pixels_and_converter(self):
        self.add();dest=export_dataset(self.ws,self.root/'export')
        self.assertEqual(len(list((dest/'images').rglob('*.png'))),2)
        for split in ['train','val']:
            image=next((dest/'images'/split).glob('*.png'));label=dest/'labels'/split/(image.stem+'.txt')
            np.testing.assert_array_equal(cv_imread(image),self.processed)
            self.assertEqual(label.read_text().split(),['0','0.2500000000','0.4166666667','0.4000000000','0.5000000000'])
        spec=importlib.util.spec_from_file_location('converter','D:/Github/RT-DETR/rtdetrv2_pytorch/tools/yolo_to_coco.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        names=mod.class_names_from_yaml(dest/'data.yaml')
        for split in ['train','val']:
            result=mod.convert_split(dest,self.root/'coco',split,names)
            self.assertEqual(result,{'images':1,'annotations':1,'negative_images':0})
        np.testing.assert_array_equal(cv_imread(self.source/'a.png'),self.image)
    def test_delete_excluded_and_reopen(self):
        self.add();self.ws.put(self.source/'a.png',self.processed,self.params,[])
        loaded=Workspace(self.ws.root);self.assertEqual(len(loaded.data['records']),1)
        with self.assertRaises(ValueError):export_dataset(loaded,self.root/'too_small')
    def test_invalid_boxes_rejected(self):
        for coords in [[0,0,0,10],[-1,0,10,10],[0,0,201,100],[0,0,float('nan'),100]]:
            with self.assertRaises(ValueError):self.ws.put(self.source/'a.png',self.processed,self.params,[{'class_id':0,'xyxy':coords}])
        self.assertFalse(self.ws.data['records'])
    def test_separate_output_and_no_overwrite(self):
        self.add()
        for path in [self.source/'dataset',self.ws.root/'dataset',self.source]:
            with self.assertRaises(ValueError):export_dataset(self.ws,path)
        dest=export_dataset(self.ws,self.root/'export')
        with self.assertRaises(ValueError):export_dataset(self.ws,dest)
    def test_cancel_atomic(self):
        self.add();cancel=threading.Event()
        with self.assertRaises(InterruptedError):export_dataset(self.ws,self.root/'cancelled',progress=lambda i,n:cancel.set(),cancel=cancel)
        self.assertFalse((self.root/'cancelled').exists());self.assertFalse(list(self.root.glob('.dataset-building-*')))
    def test_params_legacy_and_versioned(self):
        old=asdict(self.params);old['source_image']='old.png'
        self.assertEqual(read_params(old),self.params)
        self.assertEqual(read_params({'version':1,'params':old}),self.params)
        with self.assertRaises(ValueError):read_params({'gamma':float('nan')})
        with self.assertRaises(ValueError):read_params({'mode':'bad'})
    def test_batch_is_separate_and_matches_preview(self):
        root=tk.Tk();ui=ReviewUI(root,self.source);root.update()
        dest=self.root/'unannotated_output'
        ui.export_processed_files([self.source/'unmarked.png'],self.params,dest)
        np.testing.assert_array_equal(cv_imread(next(dest.glob('*.png'))),self.processed)
        self.assertFalse((dest/'data.yaml').exists())
        self.assertEqual(read_params(json.loads((dest/'preprocessing.json').read_text())),self.params)
        ui.close()
    def test_corrupt_snapshot_does_not_publish(self):
        self.add();rec=next(iter(self.ws.data['records'].values()))
        self.ws.sample_path(rec).write_bytes(b'broken')
        with self.assertRaises(ValueError):export_dataset(self.ws,self.root/'broken_export')
        self.assertFalse((self.root/'broken_export').exists())
    def test_ui_move_resize_scroll_and_undo_params(self):
        root=tk.Tk();ui=ReviewUI(root,self.source);ui.workspace=self.ws;root.update()
        ui.set_params(self.params);ui.update_preview();root.update()
        ui.boxes=copy.deepcopy(self.boxes);ui.remember_edit();ui.persist()
        ui.zoom_var.set(5);ui.update_preview();root.update()
        c=ui.processed_canvas;c.xview_moveto(.2)
        h,w=ui.current_processed_bgr.shape[:2];sx=ui.processed_photo.width()/w;sy=ui.processed_photo.height()/h
        def ev(x,y):return SimpleNamespace(widget=c,x=round(x*sx-c.canvasx(0)),y=round(y*sy-c.canvasy(0)))
        ui.tool_var.set('edit');ui.press(ev(50,50));ui.motion(ev(60,55));ui.release(ev(60,55))
        np.testing.assert_allclose(ui.boxes[0]['xyxy'],[20,25,100,85],atol=1)
        ui.press(ev(100,85));ui.motion(ev(110,95));ui.release(ev(110,95))
        np.testing.assert_allclose(ui.boxes[0]['xyxy'],[20,25,110,95],atol=1)
        ui.selected=0;ui.delete_box();ui.gamma_var.set(2);ui.update_preview();ui.undo();ui.update_preview()
        self.assertEqual(ui.gamma_var.get(),1)
        np.testing.assert_array_equal(ui.current_processed_bgr,self.processed)
        ui.close()
    def test_ui_right_only_zoom_and_resume(self):
        root=tk.Tk();errors=[];root.report_callback_exception=lambda *args:errors.append(args)
        ui=ReviewUI(root,self.source);ui.workspace=self.ws;root.update();ui.set_params(self.params);ui.update_preview();root.update()
        def event(canvas,x,y):return SimpleNamespace(widget=canvas,x=x,y=y)
        ui.press(event(ui.original_canvas,10,10));ui.motion(event(ui.original_canvas,50,50));ui.release(event(ui.original_canvas,50,50))
        self.assertFalse(ui.boxes)
        ui.zoom_var.set(2);ui.update_preview();root.update()
        c=ui.processed_canvas;h,w=ui.current_processed_bgr.shape[:2];sx=ui.processed_photo.width()/w;sy=ui.processed_photo.height()/h
        def ev(x,y):return event(c,round(x*sx-c.canvasx(0)),round(y*sy-c.canvasy(0)))
        ui.press(ev(10,20));ui.motion(ev(90,80))
        with patch.object(ui,'choose_box_class',return_value=0):ui.release(ev(90,80))
        root.update()
        self.assertEqual(len(ui.boxes),1);np.testing.assert_allclose(ui.boxes[0]['xyxy'],[10,20,90,80],atol=1)
        self.assertFalse(ui.original_canvas.find_withtag('boxes'));self.assertTrue(c.find_withtag('boxes'))
        ui.gamma_var.set(2);ui.update_preview();self.assertEqual(ui.gamma_var.get(),1)
        ui.next_image();ui.update_preview();ui.prev_image();ui.update_preview();self.assertEqual(len(ui.boxes),1)
        ui.selected=0;ui.delete_box();self.assertFalse(ui.record());ui.undo();self.assertEqual(len(ui.boxes),1)
        self.assertFalse(errors,errors);ui.close()

if __name__=='__main__':unittest.main(verbosity=2)
