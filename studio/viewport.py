# SPDX-License-Identifier: GPL-3.0-only
"""Skeleton surface and X-ray bones on the RGB MoCap camera, grid and HUD."""
from pathlib import Path
import ctypes as C
import numpy as np
from PySide6.QtCore import Qt, QPointF
from PySide6.QtGui import QColor, QImage, QPen, QPolygonF
from rgb.viewer import MotionView
import head_detail

TURN=np.array([-1.,1.,-1.],np.float32)


class Stage(MotionView):
    def __init__(self, home):
        super().__init__()
        self.data=None
        self.bones=True
        self.yaw=-2.96
        self.pitch=.165
        self.setMinimumSize(250,195)
        library=Path(home)/'surface.dll'
        if not library.is_file():
            raise FileNotFoundError('Build the Studio renderer first. Run studio/native/build.cmd on Windows x64.')
        self.lib=C.CDLL(str(library))
        self.render=self.lib.surface
        self.render.argtypes=[C.c_void_p,C.c_int,C.c_void_p,C.c_int,C.c_int,C.c_int,C.c_float,
                               C.c_void_p,C.c_void_p,C.c_void_p]
        self.render.restype=None
        self.skin=self.lib.skin
        self.skin.argtypes=[C.c_void_p]*3+[C.c_int]+[C.c_void_p]*4
        self.skin.restype=None
        self.playback=False
        self.buffers=None
        self.foot_lock_activity=lambda i: self.data['active'][i]
        self.last=None
        self.last_vertices=None

    def bind(self,data, floor=0.):
        self.data=data
        self.last=None
        self.last_vertices=None
        if data is None:
            self.set_motion(None)
            self.index=0
            return
        joints=data['joints']*TURN
        valid=joints[data['valid']]
        extent=valid.max(axis=(0,1))-valid.min(axis=(0,1))
        center=(valid.max(axis=(0,1))+valid.min(axis=(0,1)))/2
        height=max(1.67,float(valid[:,:,1].max())-floor-.04)
        self.faces=np.ascontiguousarray(data['faces'],np.int32)
        if self.faces.ndim!=2 or self.faces.shape[1]!=3 or self.faces.min()<0 or self.faces.max()>=len(data['rest_vertices']):
            raise ValueError('Invalid surface topology')
        self.ids=np.ascontiguousarray(data['skin_indices'],np.uint8)
        self.weights=np.ascontiguousarray(data['skin_weights'],np.float32)
        n=len(data['rest_vertices'])
        if (self.ids.shape!=(n,4) or self.weights.shape!=(n,4)
            or self.ids.max()>=len(data['rest_joints'])):
            raise ValueError('Invalid skinning data')
        self.offsets=np.ascontiguousarray(data['rest_vertices'][:,None,:]-data['rest_joints'][self.ids],np.float32)
        self.last_vertices=np.empty((n,3),np.float32)
        self.set_motion(joints,dict(floor=floor,height=height,span=max(height+.16,extent.max()),center=center))
        self.set_correction_floor(floor,automatic=not floor)

    def foot_lock_discs(self,index,joints,activity=None,floor=None):
        if self.data is None or not self.data['valid'][index]:
            return []
        # Place the upstream 16 cm discs at the centre of the sole patches.
        clone=joints.copy()
        clone[7:9]=self.data['heels'][index]*TURN
        clone[10:12]=self.data['toes'][index]*TURN
        return super().foot_lock_discs(index,clone,activity,floor)

    def deform(self,index):
        model=self.data['vertices']
        rot=np.ascontiguousarray(model._rotations[index],np.float32)
        pos=np.ascontiguousarray(model._positions[index],np.float32)
        shift=np.ascontiguousarray(self.data['shift'][index],np.float32)
        count=len(self.data['rest_joints'])
        if rot.shape!=(count,3,3) or pos.shape!=(count,3) or shift.shape!=(3,) or self.offsets.shape!=(len(self.ids),4,3):
            raise ValueError('Invalid joint frame')
        self.skin(self.offsets.ctypes.data,self.ids.ctypes.data,self.weights.ctypes.data,len(self.ids),
                  rot.ctypes.data,pos.ctypes.data,shift.ctypes.data,self.last_vertices.ctypes.data)
        self.last=index

    def draw_mesh(self,painter,index):
        self.mesh_presented_index=None
        if self.data is None or not self.data['valid'][index]:
            painter.setPen(QColor('#f6c881'))
            painter.drawText(self.rect(),Qt.AlignCenter,'No reliable body in this frame')
            return
        if self.last!=index:
            self.deform(index)
        eye,basis=self._paint_camera
        view=np.ascontiguousarray((self.last_vertices-eye)@basis.T,np.float32)
        matrix=TURN[:,None]*basis.T
        head_detail.pose_face(self.data,index,view,matrix)
        if not np.isfinite(view).all():
            return
        ratio=1. if self.playback else min(2.,max(1.,1300/max(self.width(),self.height())))
        w,h=round(self.width()*ratio),round(self.height()*ratio)
        if self.buffers is None or self.buffers[0].shape!=(h,w):
            self.buffers=(np.empty((h,w),np.uint32),np.empty((h,w),np.float32))
        rgba,depth=self.buffers
        rgba.fill(0)
        depth.fill(np.inf)
        color=np.array([self.body_color.red(),self.body_color.green(),self.body_color.blue()],np.float32)
        self.render(view.ctypes.data,len(view),self.faces.ctypes.data,len(self.faces),w,h,
                    h*.5/np.tan(np.deg2rad(20)),rgba.ctypes.data,depth.ctypes.data,color.ctypes.data)
        head_detail.draw(self.render,self.data,index,matrix,-eye@basis.T,
                         h*.5/np.tan(np.deg2rad(20)),rgba,depth)
        image=QImage(rgba.data,w,h,4*w,QImage.Format_ARGB32)
        painter.save()
        painter.setRenderHint(painter.RenderHint.SmoothPixmapTransform,True)
        painter.drawImage(self.rect(),image)
        painter.restore()
        self.mesh_presented_index=index

    def draw_bones(self,painter,actors=None):
        if not self.bones or self.mesh_presented_index!=self.index or self.data is None or not self.single_actor_visible:
            return
        joints=self.joints[self.index]
        pts,z,f=self.project(joints)
        # Keep the X-ray neck behind the jaw when looking at the face.
        # The hand chains remain visible even in front of the head.
        forward=self.data['rotations'][self.index,15,:,2]*TURN
        eye=self._paint_camera[0]
        front=np.dot(eye-joints[15],forward)>0.
        painter.save()
        painter.setPen(QPen(QColor(172,255,255,220),.95))
        for i in np.argsort(-z):
            a=int(self.data['parents'][i])
            if a<0 or min(z[a],z[i])<.08 or i in (1,2,13,14):
                continue
            p,q=pts[a],pts[i]
            v=q-p
            length=np.linalg.norm(v)
            if length<.5:
                continue
            if i==15 and front:
                visible=length-.079*f/z[i]
                if visible>0:
                    painter.drawLine(QPointF(*p),QPointF(*(p+v*(visible/length))))
                continue
            if i>=22 or length<5:
                painter.drawLine(QPointF(*p),QPointF(*q))
                continue
            normal=np.array([-v[1],v[0]])/length
            width=min(length*.135,(.044 if i in (4,5,7,8) else .026)*f/z[i])
            mid=p+.21*v
            left,right=mid+normal*width,mid-normal*width
            for side,tint in [(left,(57,176,171,175)),(right,(23,119,125,180))]:
                painter.setBrush(QColor(*tint))
                painter.drawPolygon(QPolygonF([QPointF(*p),QPointF(*side),QPointF(*q)]))
        painter.setBrush(QColor('#61cbcb'))
        for i,(p,d) in enumerate(zip(pts[:22],z[:22])):
            if d>.08 and not (i==15 and front):
                painter.drawEllipse(QPointF(*p),2.05,2.05)
        painter.restore()
