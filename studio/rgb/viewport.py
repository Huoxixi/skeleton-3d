# SPDX-License-Identifier: MIT
# Copyright (c) 2026 RGB MoCap contributors. Adapted for Skeleton 3D Studio.
"""Single-actor viewport with an orbit camera and world-space grid."""
from __future__ import annotations

import math
import time

import numpy as np
from PySide6.QtCore import Qt, QPointF, QRectF, QLineF, Signal, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF, QRadialGradient
from PySide6.QtWidgets import QWidget
from .foot_contacts import FOOT_COLORS
from .theme import theme_color, ui_px

# Skeleton Studio supplies a depth-buffered CPU mesh using the same Qt painter.
class MotionView(QWidget):
    view_changed = Signal(str)
    GRID_HALF_EXTENT = 10.0
    GRID_SPACING = 0.25

    def __init__(self):
        super().__init__()
        self.setMinimumSize(350, 280)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.joints = None
        self.mesh_presented_index = None
        self.body_color = QColor('#b5b5b5')
        self.scene_span = 1.7
        self.index = 0
        self.yaw, self.pitch = -2.76, 0.20
        self.distance = 3.2
        self.pan = np.zeros(3)
        self.follow = True
        self.floor = 0.0
        # The grid is a world reference, not the solved contact plane. Moving
        # it with correction concealed manual world-Y changes completely.
        self.grid_floor = 0.0
        self._camera_initialized = False
        self.body_height = 1.7
        self.scene_center = np.zeros(3)
        self.drag_point = None
        self._camera_paint_at = 0.
        self._camera_update_timer = QTimer(self)
        self._camera_update_timer.setSingleShot(True)
        self._camera_update_timer.setTimerType(Qt.PreciseTimer)
        self._camera_update_timer.timeout.connect(self.update)
        self.auto_fit = True
        self.view_name = "Perspective"
        self.show_grid = True
        self.show_correction_floor = False
        self.correction_floor = None
        self.correction_floor_auto = True
        self.correction_floor_pending = False
        self.correction_floor_enabled = True
        self.show_trajectory = True
        self.show_foot_locks = True
        self.show_names = True
        self.actor_name = 'Person 1'
        self.name_labels_presented = []
        self._gizmo_hits = []
        self._paint_camera = None
        self.foot_lock_activity = None
        self.single_actor_visible=True
        # A bounded world-space disk, reused for either foot on every frame.
        angles = np.arange(64) * (2 * math.pi / 64)
        self._contact_circle = np.column_stack((np.cos(angles), np.zeros(64), np.sin(angles))) * .16
        # Fixed world geometry, independent of camera zoom and actor following.
        minor, major = [], []
        steps = round(self.GRID_HALF_EXTENT / self.GRID_SPACING)
        for tick in range(-steps, steps + 1):
            value = tick * self.GRID_SPACING
            batch = major if tick % 4 == 0 else minor
            edge = self.GRID_HALF_EXTENT
            batch.extend([[[value, 0, -edge], [value, 0, edge]],
                          [[-edge, 0, value], [edge, 0, value]]])
        self.grid_minor = np.asarray(minor)
        self.grid_major = np.asarray(major)

    def set_motion(self, joints, summary=None):
        self.joints = joints
        self.mesh_presented_index = None
        if joints is None:
            self._camera_initialized = False
        else:
            self.floor = summary["floor"]
            self.body_height = summary["height"] + .16  # Mesh extends above the head joint.
            self.scene_span = summary["span"]
            if not self._camera_initialized:
                self.scene_center = summary["center"].copy()
                self.scene_center[1] = self.floor + self.body_height * .5
                self._camera_initialized = True
                if self.auto_fit:
                    self.fit_view()
        self.update()

    def draw_mesh(self, painter, index):
        raise NotImplementedError

    def draw_bones(self, painter, actors=None):
        raise NotImplementedError

    def draw_names(self,painter):
        from .name_overlay import body_points,label_rect,separate_labels
        self.name_labels_presented=[]
        if not self.show_names:return
        entries=[]
        if self.single_actor_visible and self.joints is not None and self.mesh_presented_index==self.index:
            points=body_points(self.joints[self.index])
            entries.append((self.actor_name,points))
        painter.save()
        font=QFont(painter.font());font.setPixelSize(ui_px(14));font.setWeight(QFont.DemiBold)
        painter.setFont(font)
        metrics=painter.fontMetrics()
        for name,points in entries:
            text=metrics.elidedText(name,Qt.ElideRight,min(300,max(0,self.width()-36)))
            xy,depth,focal=self.project(points)
            rect=label_rect(xy,depth,focal,self.width(),self.height(),metrics.horizontalAdvance(text),metrics.height())
            if rect is None or not text:continue
            rect=separate_labels(rect,[r for _,r in self.name_labels_presented],self.width())
            painter.setPen(QPen(QColor(255,255,255,65),1))
            painter.setBrush(QColor(24,27,31,215))
            painter.drawRoundedRect(rect,5,5)
            painter.setPen(QColor('#f4f4f4'))
            painter.drawText(rect.adjusted(10,0,-10,0),Qt.AlignCenter,text)
            self.name_labels_presented.append((name,rect))
        painter.restore()

    def set_body_color(self,color):
        chosen=QColor(color)
        if chosen.isValid():
            self.body_color=chosen
            self.update()

    def target(self):
        target = self.scene_center.copy()
        if self.follow and self.joints is not None:
            i = min(self.index, len(self.joints) - 1)
            target[[0, 2]] = self.joints[i, 0, [0, 2]]
        return target + self.pan

    def fit_view(self):
        self.pan[:] = 0
        span = self.body_height
        if not self.follow and self.joints is not None:
            span = self.scene_span
        aspect = max(0.4, self.width() / max(1, self.height()))
        self.distance = max(1.0, span * 0.60 / math.tan(math.radians(20)) / min(1.0, aspect))
        self.auto_fit = True
        self.update()

    def frame_all(self):
        # Explicit user framing may recenter. Replacing a corrected preview or
        # resizing the widget must retain the existing world-space camera Y.
        self.scene_center[1]=self.floor+self.body_height*.5
        self.fit_view()

    def set_follow(self, enabled):
        self.follow = enabled
        self.frame_all()

    def set_view(self, name, fit=True):
        self.yaw, self.pitch = {"Perspective": (3.01, .108), "Front": (math.pi, 0),
            "Back": (0, 0), "Right": (math.pi / 2, 0), "Left": (-math.pi / 2, 0),
            "Top": (0, math.pi / 2 - .001), "Bottom": (0, -math.pi / 2 + .001)}[name]
        self.view_name = name
        if fit:
            self.frame_all()
        else:
            self.auto_fit = False
            self.update()
        self.view_changed.emit(name)

    def camera(self):
        target = self.target()
        offset = self.distance * np.array([math.sin(self.yaw) * math.cos(self.pitch),
                                          math.sin(self.pitch), math.cos(self.yaw) * math.cos(self.pitch)])
        eye = target + offset
        forward = -offset / self.distance
        right = np.cross(forward, [0, 1, 0])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        return eye, np.array([right, up, forward])

    def project(self, points):
        eye, basis = self._paint_camera if self._paint_camera is not None else self.camera()
        view = (np.asarray(points) - eye) @ basis.T
        focal = self.height() * 0.5 / math.tan(math.radians(20))
        depth = np.maximum(view[..., 2], 0.03)
        xy = np.stack([self.width() / 2 + view[..., 0] * focal / depth,
                       self.height() / 2 - view[..., 1] * focal / depth], axis=-1)
        return xy, view[..., 2], focal

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            for center, name in reversed(self._gizmo_hits):
                if (event.position() - center).manhattanLength() <= 14:
                    self.set_view(name, fit=False)
                    self.drag_point = None
                    event.accept()
                    return
        self.drag_point = event.position()

    def mouseReleaseEvent(self, event):
        self.drag_point = None
        if self._camera_update_timer.isActive():
            self._camera_update_timer.stop()
            self.update()

    def display_refresh_rate(self):
        screen = self.screen()
        rate = screen.refreshRate() if screen is not None else 60.
        return rate if math.isfinite(rate) and rate > 0 else 60.

    def request_camera_update(self):
        self.request_screen_update(min(240., max(30., self.display_refresh_rate())))

    def request_playback_update(self, playback_rate):
        display_rate = self.display_refresh_rate()
        if playback_rate > display_rate:
            self.request_screen_update(display_rate)
        else:
            self.update()

    def request_screen_update(self, rate):
        # The next paint uses the latest camera and pose. The media clock and
        # streaming still advance independently of the screen.
        remaining = 1. / rate - (time.monotonic() - self._camera_paint_at)
        if remaining <= 0:
            self._camera_update_timer.stop()
            self.update()
        elif not self._camera_update_timer.isActive():
            self._camera_update_timer.start(max(1, math.ceil(remaining * 1000)))

    def mouseMoveEvent(self, event):
        if self.drag_point is None:
            hovered = next((name for center, name in reversed(self._gizmo_hits)
                            if (event.position() - center).manhattanLength() <= 14), None)
            self.setCursor(Qt.PointingHandCursor if hovered else Qt.ArrowCursor)
            return
        delta = event.position() - self.drag_point
        if event.buttons() & Qt.LeftButton and not event.modifiers() & Qt.ShiftModifier:
            self.yaw -= delta.x() * 0.008
            self.pitch = np.clip(self.pitch + delta.y() * 0.006, -1.45, 1.55)
            if self.view_name != "Perspective":
                self.view_name = "Perspective"
                self.view_changed.emit("Perspective")
        elif event.buttons() & (Qt.RightButton | Qt.MiddleButton | Qt.LeftButton):
            _, basis = self.camera()
            scale = 2 * self.distance * math.tan(math.radians(20)) / max(1, self.height())
            self.pan += (-basis[0] * delta.x() + basis[1] * delta.y()) * scale
        self.auto_fit = False
        self.drag_point = event.position()
        self.request_camera_update()

    def wheelEvent(self, event):
        self.distance = np.clip(self.distance * math.exp(-event.angleDelta().y() / 120 * 0.12), 0.4, 80)
        self.auto_fit = False
        self.request_camera_update()
        event.accept()

    def mouseDoubleClickEvent(self, event):
        self.frame_all()

    def resizeEvent(self, event):
        if self.auto_fit:
            self.fit_view()
        super().resizeEvent(event)

    def closeEvent(self, event):
        self._camera_update_timer.stop()
        self.set_motion(None)
        super().closeEvent(event)

    def paintEvent(self,event):
        self._camera_paint_at = time.monotonic()
        self.paint_scene(event)

    def foot_lock_discs(self,index,joints,activity=None,floor=None):
        """Return at most two fixed-size circles on the displayed floor plane."""
        if not self.show_foot_locks:return []
        active = activity if activity is not None else self.foot_lock_activity(index) if self.foot_lock_activity is not None else (False,False)
        discs = []
        if floor is None and getattr(self,'foot_lock_levels',None) is not None:
            floor=self.foot_lock_levels(index)
        for foot, locked in enumerate(active[:2]):
            if not locked:continue
            center = (joints[7+foot] + joints[10+foot]) * .5
            level=self.floor if floor is None else floor[foot] if isinstance(floor,(list,tuple,np.ndarray)) else floor
            center[1] = level + .008
            if np.all(np.isfinite(center)):
                discs.append((foot, self._contact_circle + center))
        return discs

    def set_correction_floor(self,height,automatic=True,pending=False,enabled=True):
        self.correction_floor=float(height) if height is not None and math.isfinite(height) else None
        self.correction_floor_auto=automatic
        self.correction_floor_pending=pending
        self.correction_floor_enabled=enabled
        self.update()

    def correction_floor_geometry(self):
        if not getattr(self,'correction_floor_applicable',True):return None
        if not self.show_correction_floor or self.correction_floor is None:return None
        if self.joints is not None:
            center=self.joints[min(self.index,len(self.joints)-1),0]
        else:return None
        from .floor_overlay import geometry
        return geometry(center,self.correction_floor,self.grid_floor)

    def draw_correction_floor(self,painter,lines3d):
        geometry=self.correction_floor_geometry()
        if geometry is None:return False
        from .floor_overlay import COLOR,clip_polygon
        corners,lines,ruler=geometry
        eye,basis=self._paint_camera
        view=clip_polygon(corners,eye,basis)
        if len(view)>=3:
            focal=self.height()*.5/math.tan(math.radians(20))
            xy=view[:,:2]*focal/view[:,2:]
            xy[:,0]+=self.width()/2;xy[:,1]=self.height()/2-xy[:,1]
            tint=QColor(COLOR);tint.setAlpha(24)
            painter.setBrush(tint);painter.setPen(Qt.NoPen)
            painter.drawPolygon(QPolygonF([QPointF(*p) for p in xy]))
        lines3d(lines,'#9c8058',.75)
        lines3d(np.stack((corners,np.roll(corners,-1,axis=0)),axis=1),COLOR,1.8)
        lines3d(ruler,COLOR,1.7)
        if abs(self.correction_floor-self.grid_floor)>=.0005:
            xy,depth,_=self.project(ruler[0,0])
            if depth>.08 and 0<xy[0]<self.width()-65 and 20<xy[1]<self.height()-90:
                painter.save();font=painter.font();font.setPixelSize(ui_px(11));painter.setFont(font)
                painter.setPen(QColor(COLOR))
                painter.drawText(QPointF(xy[0]+7,xy[1]-6),f'{(self.correction_floor-self.grid_floor)*100:+.1f} cm')
                painter.restore()
        return True

    def draw_foot_locks(self,painter,index,joints,activity=None,floor=None):
        self.draw_contact_discs(painter,self.foot_lock_discs(index,joints,activity,floor),FOOT_COLORS)

    def draw_contact_discs(self,painter,discs,colors):
        for side,points in discs:
            # Clip against the camera near plane before perspective division.
            eye,basis = self._paint_camera if self._paint_camera is not None else self.camera()
            view = (points-eye) @ basis.T
            inside = view[:,2] >= .08
            if not inside.any():continue
            if not inside.all():
                clipped=[]
                for a,b,visible_a,visible_b in zip(view,np.roll(view,-1,axis=0),inside,np.roll(inside,-1)):
                    if visible_a:clipped.append(a)
                    if visible_a != visible_b:
                        clipped.append(a+(b-a)*((.08-a[2])/(b[2]-a[2])))
                view=np.asarray(clipped)
            focal=self.height()*.5/math.tan(math.radians(20))
            xy=view[:,:2]*focal/view[:,2:]
            xy[:,0]+=self.width()/2
            xy[:,1]=self.height()/2-xy[:,1]
            color=QColor(colors[side]);color.setAlpha(125)
            painter.setBrush(color)
            painter.setPen(QPen(QColor(colors[side]),1.5))
            painter.drawPolygon(QPolygonF([QPointF(*point) for point in xy]))

    def paint_scene(self, event):
        painter = QPainter(self)
        painter.setFont(self.font())
        self._empty_people_notice=None
        self._paint_camera = self.camera()
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor(theme_color("#484848")))

        def line3d(a, b, color, width=1):
            lines3d([[a, b]], color, width)

        def lines3d(lines, color, width=1):
            if not len(lines):
                return
            eye, basis = self._paint_camera
            view = (np.asarray(lines, dtype=float) - eye) @ basis.T
            view = view[view[:, :, 2].max(axis=1) > 0.08]
            if not len(view):
                return
            for endpoint in (0, 1):
                mask = view[:, endpoint, 2] < 0.08
                behind, front = view[mask, endpoint], view[mask, 1 - endpoint]
                if len(behind):
                    factor = (0.08 - behind[:, 2]) / (front[:, 2] - behind[:, 2])
                    view[mask, endpoint] = behind + (front - behind) * factor[:, None]
            focal = self.height() * 0.5 / math.tan(math.radians(20))
            xy = view[:, :, :2] * focal / np.maximum(view[:, :, 2:], 0.08)
            xy[:, :, 0] += self.width() / 2
            xy[:, :, 1] = self.height() / 2 - xy[:, :, 1]
            painter.setPen(QPen(QColor(color), width, Qt.SolidLine, Qt.RoundCap))
            painter.drawLines([QLineF(*segment.reshape(-1)) for segment in xy])

        floor = self.floor
        offset = np.array([0, self.grid_floor, 0])
        # Thin grid lines use Qt's fast line rasterizer. Antialiased strokes
        # become expensive when the whole fixed floor is visible at a distance.
        # Keep every world-space grid line; only the stroke rasterization changes.
        painter.setRenderHint(QPainter.Antialiasing, False)
        edge = self.GRID_HALF_EXTENT
        if self.show_grid:
            lines3d(self.grid_minor + offset, theme_color("#595959", "#cbd4de"), .65)
            lines3d(self.grid_major + offset, theme_color("#727272"), 1.0)
            line3d([-edge, self.grid_floor + .001, 0], [edge, self.grid_floor + .001, 0], "#99515b", 1.1)
            line3d([0, self.grid_floor + .001, -edge], [0, self.grid_floor + .001, edge], "#4c759c", 1.1)
        painter.setRenderHint(QPainter.Antialiasing, True)
        correction_plane_visible=self.draw_correction_floor(painter,lines3d)
        self.name_labels_presented=[]

        if not self.single_actor_visible:
            self._empty_people_notice=f'{self.actor_name} is hidden. Check it in the Track tab to show.'
        elif self.joints is None:
            painter.setPen(QColor(theme_color("#bcbcbc")))
            painter.drawText(self.rect().adjusted(25, 30, -25, -30), Qt.AlignCenter | Qt.TextWordWrap,
                             "No motion loaded\n\nReconstruct a motion or open a project\nto compare the initial and refined animation.")
        else:
            index = min(self.index, len(self.joints) - 1)
            joints = self.joints[index, :22]
            # Root trajectory preserves world translation when following the actor.
            trail = self.joints[max(0, index - 90):index + 1, 0].copy() if self.show_trajectory else []
            if len(trail):
                trail[:, 1] = floor + .006
            xy, depth, focal = self.project(joints)
            if len(trail) > 1:
                lines3d(np.stack([trail[:-1], trail[1:]], axis=1), "#92a4b8", 1.4)
            # A projected soft footprint makes the ground relationship readable.
            for foot in (joints[7], joints[8]):
                center2d, z, _ = self.project([foot[0], floor + 0.005, foot[2]])
                if z > 0.08:
                    size = focal * 0.13 / z
                    shadow = QRadialGradient(QPointF(*center2d), size)
                    shadow.setColorAt(0, QColor(0, 0, 0, 95))
                    shadow.setColorAt(1, QColor(0, 0, 0, 0))
                    painter.setPen(Qt.NoPen)
                    painter.setBrush(shadow)
                    painter.drawEllipse(QRectF(center2d[0] - size, center2d[1] - size * 0.3, size * 2, size * 0.6))
            # Contact discs are behind the actual mesh, so feet occlude them.
            self.draw_foot_locks(painter,index,joints)
            # Floor arrow indicates the actor's forward direction, independent of camera.
            forward = np.cross(joints[16]-joints[17],joints[12]-joints[0])
            forward[1] = 0
            forward /= max(np.linalg.norm(forward), 1e-7)
            root = np.array([joints[0, 0], floor + .012, joints[0, 2]])
            tip = root + forward * .40
            side = np.cross(forward, [0, 1, 0])
            line3d(root, tip - forward * .06, "#66baff", 2.5)
            arrow, arrow_depth, _ = self.project([tip, tip - forward * .11 + side * .055,
                                                 tip - forward * .11 - side * .055])
            if np.all(arrow_depth > .08):
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor("#66baff"))
                painter.drawPolygon(QPolygonF([QPointF(*point) for point in arrow]))
            self.draw_mesh(painter,index)
            painter.setPen(QColor(theme_color("#bebebe")))
            painter.drawText(QRectF(18, ui_px(39), self.width() - 36, ui_px(20)), Qt.AlignLeft, f"Frame {index + 1} / {len(self.joints)}")
            painter.drawText(QRectF(18, ui_px(60), self.width() - 36, ui_px(20)), Qt.AlignLeft,
                             f"X {joints[0, 0]:+.2f}   Z {joints[0, 2]:+.2f} m")
        self.draw_bones(painter)
        if self._empty_people_notice:
            painter.setPen(QColor(theme_color('#bcbcbc')))
            painter.drawText(self.rect().adjusted(25,60,-25,-60),Qt.AlignCenter|Qt.TextWordWrap,
                self._empty_people_notice)
        painter.setPen(QColor(theme_color("#dedede")))
        painter.drawText(18, ui_px(23), "User Perspective" if self.view_name == "Perspective" else self.view_name + " Perspective")
        if correction_plane_visible:
            from .floor_overlay import COLOR,label
            title,status=label(self.correction_floor,self.grid_floor,self.correction_floor_auto,
                               self.correction_floor_pending,self.correction_floor_enabled)
            painter.save()
            font=painter.font();font.setPixelSize(ui_px(12));painter.setFont(font)
            painter.setPen(QColor(COLOR))
            for y,text in ((self.height()-ui_px(84),title),(self.height()-ui_px(65),status)):
                painter.drawText(15,y,painter.fontMetrics().elidedText(text,Qt.ElideRight,max(0,self.width()-30)))
            painter.restore()
        painter.save()
        hint_font = painter.font()
        hint_font.setPixelSize(ui_px(11))
        painter.setFont(hint_font)
        painter.setPen(QColor(theme_color("#999999")))
        hint = "LMB: Orbit  |  MMB / RMB: Pan  |  Wheel: Zoom  |  Double-click: Frame"
        hint_width = max(0, self.width() - 30)
        hint = painter.fontMetrics().elidedText(hint, Qt.ElideRight, hint_width)
        painter.drawText(QRectF(15, self.height() - ui_px(43), hint_width, ui_px(17)), Qt.AlignLeft | Qt.AlignVCenter, hint)
        painter.restore()
        painter.setPen(QColor(theme_color("#a8a8a8")))
        painter.drawText(QRectF(15, self.height() - ui_px(26), self.width() - 30, ui_px(20)), Qt.AlignRight,
                         f"Grid Y {self.grid_floor:+.3f} m | 20 m | 0.25 / 1 m | Y up")
        # Six clickable axis endpoints, drawn back to front in camera space.
        _, basis = self.camera()
        origin = QPointF(self.width() - 56, 58)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(40, 40, 40, 160))
        painter.drawEllipse(origin, 45, 45)
        self._gizmo_hits = []
        endpoints = []
        for axis, color, letter, positive, negative in ((0, "#db6375", "X", "Right", "Left"),
            (1, "#91bb51", "Y", "Top", "Bottom"), (2, "#5795de", "Z", "Back", "Front")):
            for sign, name in ((1, positive), (-1, negative)):
                vector = basis[:2, axis] * 31 * sign
                end = origin + QPointF(float(vector[0]), float(-vector[1]))
                endpoints.append((float(basis[2, axis] * sign), end, color, letter, sign, name))
        for _, end, color, letter, sign, name in sorted(endpoints, key=lambda item: -item[0]):
            tint = QColor(color)
            painter.setPen(QPen(tint.darker(150) if sign < 0 else tint, 1.6))
            painter.drawLine(origin, end)
            painter.setBrush(tint.darker(180) if sign < 0 else tint)
            painter.drawEllipse(end, 8, 8)
            if sign > 0:
                painter.setPen(QColor("#171717"))
                painter.drawText(QRectF(end.x() - 8, end.y() - 8, 16, 16), Qt.AlignCenter, letter)
            self._gizmo_hits.append((end, name))
        # Keep names readable even when a badge approaches the viewport HUD.
        self.draw_names(painter)
        self._paint_camera = None
        painter.end()
