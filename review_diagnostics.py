"""Per-session diagnostics and a Tk-independent hang recorder. No image pixels logged."""
from __future__ import annotations
import contextlib
import faulthandler
import functools
import itertools
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import platform
import sys
import tempfile
import threading
import time
import traceback
from datetime import datetime

BUILD='2026.09.09-contrast.4'
_session=None
_ids=itertools.count(1)

class Diagnostics:
    def __init__(self):
        candidates=[Path(os.environ.get('LOCALAPPDATA',str(Path.home())))/'CR20ImageReview'/'logs',Path(tempfile.gettempdir())/'CR20ImageReview'/'logs']
        for folder in candidates:
            try:
                folder.mkdir(parents=True,exist_ok=True)
                stamp=datetime.now().strftime('%Y%m%d_%H%M%S')+f'_{os.getpid()}'
                self.log_path=folder/f'review_{stamp}.log'
                handler=RotatingFileHandler(self.log_path,maxBytes=5*1024*1024,backupCount=3,encoding='utf-8')
                self.stack_path=folder/f'review_{stamp}_stacks.log'
                self.stack_file=self.stack_path.open('a',encoding='utf-8')
                break
            except OSError:continue
        else:raise OSError('Cannot create diagnostic log files')
        self.logger=logging.getLogger('image_review');self.logger.setLevel(logging.INFO);self.logger.propagate=False
        handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s [%(threadName)s] %(message)s'))
        self.logger.addHandler(handler)
        self.roots={};self.lock=threading.Lock();self.wake=threading.Event();self.stop=threading.Event()
        self.logger.info('SESSION_START build=%s frozen=%s executable=%s python=%s platform=%s stacks=%s',BUILD,getattr(sys,'frozen',False),sys.executable,sys.version.split()[0],platform.platform(),self.stack_path)
        # Keep bounded session history, including rotated logs and stack files.
        sessions=sorted(folder.glob('review_*'),key=lambda p:p.stat().st_mtime,reverse=True)
        for old in sessions[80:]:
            try:old.unlink()
            except OSError:pass
        threading.Thread(target=self.watch,name='review-watchdog',daemon=True).start()
        threading.excepthook=lambda a:self.logger.error('THREAD_EXCEPTION %s',a.thread.name,exc_info=(a.exc_type,a.exc_value,a.exc_traceback))
        sys.excepthook=lambda t,v,tb:self.logger.error('UNCAUGHT_EXCEPTION',exc_info=(t,v,tb))

    def attach(self,root):
        token=id(root)
        with self.lock:self.roots[token]=[time.monotonic(),None]
        def callback_error(t,v,tb):self.logger.error('TK_CALLBACK_EXCEPTION',exc_info=(t,v,tb))
        root.report_callback_exception=callback_error
        def beat():
            with self.lock:
                if token not in self.roots:return
                self.roots[token][0]=time.monotonic()
            # Native timer can dump even when Python watchdog cannot acquire the GIL.
            faulthandler.dump_traceback_later(10,repeat=False,file=self.stack_file)
            after=root.after(500,beat)
            with self.lock:
                if token in self.roots:self.roots[token][1]=after
        beat()
        self.logger.info('UI_ATTACHED token=%s',token)
        return token

    def detach(self,root):
        with self.lock:entry=self.roots.pop(id(root),None);empty=not self.roots
        if entry and entry[1]:
            try:root.after_cancel(entry[1])
            except Exception:pass
        if empty:faulthandler.cancel_dump_traceback_later()
        self.logger.info('UI_CLOSED token=%s',id(root))

    def watch(self):
        reported=set()
        while not self.stop.wait(1):
            with self.lock:states={k:v[0] for k,v in self.roots.items()}
            for token,last in states.items():
                gap=time.monotonic()-last
                if gap>5 and token not in reported:
                    reported.add(token)
                    self.logger.error('UI_STALL heartbeat_gap_s=%.1f token=%s; inspect open BEGIN spans and stacks file',gap,token)
                    self.stack_file.write('\n'+datetime.now().isoformat()+f' UI_STALL heartbeat_gap_s={gap:.1f}\n');self.stack_file.flush()
                    faulthandler.dump_traceback(file=self.stack_file,all_threads=True)
                elif gap<=5 and token in reported:
                    reported.remove(token);self.logger.info('UI_RECOVERED token=%s',token)
            reported.intersection_update(states)


def start():
    global _session
    if _session is None:_session=Diagnostics()
    return _session


def log(message,*args):
    if _session:_session.logger.info(message,*args)


@contextlib.contextmanager
def span(name,**details):
    if _session is None:
        yield;return
    op=next(_ids);begin=time.perf_counter()
    _session.logger.info('BEGIN op=%s stage=%s details=%s',op,name,details)
    try:yield
    except BaseException:
        _session.logger.exception('ERROR op=%s stage=%s elapsed_ms=%.1f',op,name,(time.perf_counter()-begin)*1000)
        raise
    finally:_session.logger.info('END op=%s stage=%s elapsed_ms=%.1f',op,name,(time.perf_counter()-begin)*1000)


def traced(name):
    def decorate(fn):
        @functools.wraps(fn)
        def call(*args,**kwargs):
            details={}
            if args:
                obj=args[0]
                if hasattr(obj,'images'):
                    details={'image_count':len(obj.images),'index':obj.current_index,'boxes':len(obj.boxes)}
                    if 0<=obj.current_index<len(obj.images):details['source']=str(obj.images[obj.current_index])
                    if getattr(obj,'current_processed_bgr',None) is not None:details['shape']=obj.current_processed_bgr.shape
                elif isinstance(obj,(str,Path)):details['path']=str(obj)
            with span(name,**details):return fn(*args,**kwargs)
        return call
    return decorate
