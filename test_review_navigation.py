import tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import tkinter as tk
from tkinter import ttk
import numpy as np
from image_review_workspace import ReviewUI,Workspace,ProcessingParams,cv_imwrite,apply_processing

class NavigationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='review-navigation-');self.base=Path(self.temp.name)
        self.source=self.base/'source';self.source.mkdir()
        self.images=[]
        for i in range(3):
            image=np.full((240,360,3),(20+i*50,40+i*30,80+i*40),dtype=np.uint8)
            self.images.append(image);cv_imwrite(self.source/f'{i}.png',image)
        self.root=tk.Tk();self.ui=ReviewUI(self.root,self.source)
        self.ui.workspace=Workspace(self.base/'work',self.source)
        self.ui.workspace.data['classes']=['scratch','dent'];self.ui.workspace.save()
        self.ui.class_var.set('scratch');self.ui.set_params(ProcessingParams(mode='Grayscale'))
        self.root.update();self.ui.update_preview();self.root.update()
    def tearDown(self):self.ui.close();self.temp.cleanup()
    def widgets(self,widget):
        yield widget
        for child in widget.winfo_children():yield from self.widgets(child)
    def test_keys_preempt_fields_and_uppercase(self):
        fields=[w for w in self.widgets(self.root) if isinstance(w,ttk.Spinbox)]
        spin=fields[0];spin.focus_force();self.root.update();before=spin.get()
        for key,index in [('Right',1),('d',2),('A',1),('Left',0)]:
            spin.event_generate('<KeyPress>',keysym=key);self.root.update();self.ui.update_preview()
            self.assertEqual(self.ui.current_index,index,key)
            self.assertEqual(spin.get(),before)
        combo=self.ui.class_combo;combo.focus_force();self.root.update()
        combo.event_generate('<KeyPress>',keysym='d');self.root.update();self.ui.update_preview()
        self.assertEqual(self.ui.current_index,1)
        self.assertEqual(self.ui.class_var.get(),'scratch')
    def test_numlock_and_capslock_do_not_disable_navigation(self):
        spin=next(w for w in self.widgets(self.root) if isinstance(w,ttk.Spinbox))
        spin.focus_force();self.root.update();before=spin.get()
        for state in (0x8,0xA,0xB):
            for key,index in [('Right',1),('d',2),('A',1),('Left',0)]:
                spin.event_generate('<KeyPress>',keysym=key,state=state)
                self.root.update();self.ui.update_preview()
                self.assertEqual(self.ui.current_index,index,(key,hex(state)))
                self.assertEqual(spin.get(),before)
    def test_actual_control_and_alt_combinations_do_not_navigate(self):
        canvas=self.ui.processed_canvas;canvas.focus_force();self.root.update()
        for pattern in ('<Alt-KeyPress-d>','<Alt-KeyPress-Right>','<Control-KeyPress-d>','<Control-KeyPress-Right>'):
            canvas.event_generate(pattern);self.root.update()
            self.assertEqual(self.ui.current_index,0,pattern)
        canvas.event_generate('<KeyPress-d>',state=0x8);self.root.update();self.ui.update_preview()
        self.assertEqual(self.ui.current_index,1)
    def test_annotation_overlay_contrast_and_cleanup(self):
        ui=self.ui;c=ui.processed_canvas;pixels=ui.current_processed_bgr.copy()
        for i in range(100):ui.cursor_motion(SimpleNamespace(widget=c,x=40+i%10,y=50))
        ids=c.find_withtag('annotation_cursor')
        self.assertEqual(len(ids),8)
        self.assertEqual({c.itemcget(i,'fill') for i in ids},{'#ff36d2','#0b1220'})
        self.assertEqual(c.cget('cursor'),'none')
        self.assertFalse(ui.original_canvas.find_withtag('annotation_cursor'))
        ui.boxes=[{'class_id':0,'xyxy':[10,10,80,80]}];ui.selected=0;ui.draw_boxes()
        outlines={c.itemcget(i,'outline') for i in c.find_withtag('boxes') if c.type(i)=='rectangle'}
        self.assertIn('#ff36d2',outlines);self.assertNotIn('#ffce61',outlines)
        ui.selected=None;ui.draw_boxes()
        self.assertIn('#00e5ff',{c.itemcget(i,'outline') for i in c.find_withtag('boxes') if c.type(i)=='rectangle'})
        np.testing.assert_array_equal(ui.current_processed_bgr,pixels)
        ui.tool_var.set('pan');self.assertFalse(c.find_withtag('annotation_cursor'));self.assertEqual(c.cget('cursor'),'fleur')
        ui.tool_var.set('draw');ui.cursor_leave(SimpleNamespace(widget=c))
        self.assertFalse(c.find_withtag('annotation_cursor'));self.assertEqual(c.cget('cursor'),'crosshair')

    def test_both_previews_follow_rapid_navigation(self):
        ui=self.ui
        for _ in range(4):
            ui.next_image();ui.next_image();ui.prev_image();ui.update_preview()
            np.testing.assert_array_equal(ui.current_bgr,self.images[ui.current_index])
            np.testing.assert_array_equal(ui.current_processed_bgr,apply_processing(ui.current_bgr,ui.params()))
            self.assertEqual(ui._displayed_frame,ui._frame_serial)
            self.assertIsNotNone(ui.original_photo);self.assertIsNotNone(ui.processed_photo)
            ui.prev_image();ui.update_preview()
    def test_partial_render_error_clears_both_sides(self):
        ui=self.ui;ui.next_image()
        import image_review_workspace as module
        original=module.photo_from_bgr;calls=[]
        def fail_second(img):
            calls.append(1)
            if len(calls)==2:raise RuntimeError('test right photo failure')
            return original(img)
        with patch.object(module,'photo_from_bgr',side_effect=fail_second):ui.update_preview()
        self.assertIsNone(ui.original_photo);self.assertIsNone(ui.processed_photo)
        self.assertFalse(ui.original_canvas.find_all());self.assertFalse(ui.processed_canvas.find_all())
        self.assertIsNone(ui.current_processed_bgr)
        ui.update_preview();self.assertEqual(ui._displayed_frame,ui._frame_serial)
    def test_pan_zoom_retained_across_fast_switches(self):
        ui=self.ui;ui.zoom_var.set(5);ui.update_preview();self.root.update()
        ui.original_canvas.xview_moveto(.15);ui.original_canvas.yview_moveto(.12)
        ui.processed_canvas.xview_moveto(.35);ui.processed_canvas.yview_moveto(.25)
        before=ui.capture_view()
        for _ in range(3):
            ui.next_image();ui.next_image();ui.update_preview();self.root.update()
            np.testing.assert_allclose(ui.capture_view(),before,atol=.003)
            self.assertEqual(ui.zoom_var.get(),5)
            ui.prev_image();ui.prev_image();ui.update_preview();self.root.update()
            np.testing.assert_allclose(ui.capture_view(),before,atol=.003)
    def dialog_action(self,selected=None,cancel=False):
        ui=self.ui;observed=[]
        def act():
            dialog=ui._class_dialog
            if dialog is None:
                self.root.after(10,act);return
            observed.append(ui._class_choice_var.get())
            idx=ui.current_index
            ui.navigation_key(SimpleNamespace(widget=ui.class_combo,state=0,keysym='d'))
            observed.append(ui.current_index==idx)
            if selected is not None:ui._class_choice_var.set(selected)
            label='取消此框' if cancel else '確認類別'
            button=next(w for w in self.widgets(dialog) if isinstance(w,ttk.Button) and w.cget('text')==label)
            button.invoke()
        self.root.after(20,act)
        return observed
    def draw(self):
        ui=self.ui;c=ui.processed_canvas
        def e(x,y):return SimpleNamespace(widget=c,x=x,y=y)
        ui.press(e(15,20));ui.motion(e(70,90));ui.release(e(70,90))
    def test_each_box_chooses_class_and_cancel_does_not_save(self):
        ui=self.ui
        observed=self.dialog_action('dent');self.draw()
        self.assertEqual(observed,['scratch',True]);self.assertEqual(ui.boxes[0]['class_id'],1)
        observed=self.dialog_action('scratch');self.draw()
        self.assertEqual(observed,['dent',True]);self.assertEqual([b['class_id'] for b in ui.boxes],[1,0])
        observed=self.dialog_action(cancel=True);self.draw()
        self.assertEqual(observed,['scratch',True]);self.assertEqual(len(ui.record()['boxes']),2)
        self.assertFalse(ui._choosing_class)

if __name__=='__main__':unittest.main(verbosity=2)
