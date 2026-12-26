# SPDX-License-Identifier: GPL-3.0-only
"""Source-clock export of the two live panes, or the whole workspace for QA."""
import os
import time
from fractions import Fraction
from pathlib import Path
import tempfile
import av
import cv2
import numpy as np
from PySide6.QtGui import QImage,QPainter,QColor
from PySide6.QtWidgets import QApplication,QProgressDialog
from PySide6.QtCore import Qt,QRect
from privacy_skeleton.capture import pictures

def frame_bgr(image):
    rgba=image.convertToFormat(QImage.Format_RGBA8888)
    return cv2.cvtColor(np.frombuffer(rgba.bits(),np.uint8).reshape(rgba.height(),rgba.bytesPerLine())[:,:4*rgba.width()].reshape(rgba.height(),-1,4),cv2.COLOR_RGBA2BGR)

def compare(window):
    a,b=window.video,window.stage
    h=max(720,(max(a.height(),b.height())+1)//2*2)
    w=round(h*(a.width()/a.height()+b.width()/b.height())/2)*2
    left=round(h*a.width()/a.height())
    out=QImage(w,h,QImage.Format_ARGB32)
    out.fill(QColor('#262626'))
    painter=QPainter(out)
    try:
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.drawPixmap(QRect(0,0,left,h),a.grab())
        painter.drawPixmap(QRect(left+3,0,w-left-3,h),b.grab())
    finally:painter.end()
    return out

def save_movie(win,target,workspace=False,rate_scale=1):
    if rate_scale not in (1,2):
        raise ValueError('Choose source FPS or 2× FPS.')
    first,end=win.slider.clip_in,win.slider.clip_out
    fps=Fraction(win.rate).limit_denominator(100000)*rate_scale
    total=(end-first)*rate_scale
    target=Path(target)
    dialog=None
    old_index=win.stage.index
    if not workspace:
        dialog=QProgressDialog('Rendering video…','Cancel',0,total,win)
        dialog.setWindowModality(Qt.ApplicationModal)
        dialog.setMinimumDuration(0)
    try:
        if rate_scale==2:
            from motion_sampling import double_rate
            sampled=double_rate(win.data,win.motion,start=first,end=end)
            win.stage.index=0
            win.stage.bind(sampled,win.floor)
        with tempfile.TemporaryDirectory(dir=target.parent,prefix='studio-video-') as tmp:
            outfile=Path(tmp)/'preview.mp4'
            count=0
            with av.open(str(outfile),'w',options={'movflags':'+faststart'}) as mux:
                stream=mux.add_stream('libx264',rate=fps)
                stream.options={'crf':'16','preset':'veryfast','threads':'4'}
                for i,(seconds,bgr) in enumerate(pictures(win.video_path)):
                    if i>=end:break
                    if i<first:continue
                    if abs(seconds*win.rate-i)>.15:raise ValueError('Source clock mismatch')
                    im=QImage(bgr.data,bgr.shape[1],bgr.shape[0],bgr.strides[0],QImage.Format_BGR888).copy()
                    win.video.set_external_frame(im)
                    win.video.index=i
                    win.slider.setValue(i)
                    # Hold the real image and its overlays. Only sample a
                    # second pose in 3D, never blend or warp decoded pixels.
                    for _ in range(rate_scale):
                        if dialog:dialog.setValue(count)
                        if win.cancelled or (dialog and dialog.wasCanceled()):raise InterruptedError()
                        win.stage.index=count if rate_scale==2 else i
                        win.stage.update()
                        if count%3==0:QApplication.processEvents()
                        img=win.grab().toImage() if workspace else compare(win)
                        output=frame_bgr(img)
                        if count==0:
                            stream.width=output.shape[1]//2*2
                            stream.height=output.shape[0]//2*2
                            stream.pix_fmt='yuv420p'
                        if output.shape[:2]!=(stream.height,stream.width):
                            output=cv2.resize(output,(stream.width,stream.height))
                        frame=av.VideoFrame.from_ndarray(output,format='bgr24')
                        frame.pts=count
                        frame.time_base=1/fps
                        for packet in stream.encode(frame):mux.mux(packet)
                        count+=1
                for packet in stream.encode():mux.mux(packet)
            if count!=total:raise ValueError('Video ended before export range.')
            os.replace(outfile,target)
            return count
    finally:
        if rate_scale==2:
            win.stage.index=old_index
            win.stage.bind(win.data,win.floor)
        if dialog:dialog.close()
