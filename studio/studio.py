# SPDX-License-Identifier: GPL-3.0-only
"""Skeleton 3D Studio. Local Windows desktop, one verified subject per take."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
import uuid

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from studio_paths import REPO, HOME, MODELS, MODEL_HASHES, missing_models, expected_models, use_engine

use_engine()
HOME.mkdir(parents=True, exist_ok=True)
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[name]='1'
if sys.stderr is None:
    sys.stderr=(HOME/'studio.log').open('a',encoding='utf-8')
if sys.stdout is None:
    sys.stdout=sys.stderr

from PySide6.QtCore import Qt,QTimer,QProcess,QSize,QUrl,QPointF,QSignalBlocker,Signal,QThread
from PySide6.QtGui import QDesktopServices,QAction,QKeySequence,QColor,QIcon,QImage,QPixmap,QPen
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QHBoxLayout,QVBoxLayout,
    QFrame,QLabel,QPushButton,QGroupBox,QScrollArea,QCheckBox,QComboBox,QFileDialog,
    QProgressBar,QPlainTextEdit,QSplitter,QSpinBox,QDoubleSpinBox,QListWidget,QListWidgetItem,
    QDialog,QMessageBox,QColorDialog,QSizePolicy,QTabBar,QInputDialog)
import numpy as np
import psutil
import cv2
from rgb.viewer import VideoView
from rgb.theme import configure_application
from rgb.timeline_editor import TimelineSlider
from rgb.footlock_editor import CONTACT_LABELS
from viewport import Stage
import contact
import rig

STUDIO_VERSION='0.2.15'
APP_TITLE='Skeleton 3D Studio '+STUDIO_VERSION
MOVIES='Video (*.mp4 *.m4v *.mov *.avi *.mkv *.webm)'
FILTER='Skeleton Studio (take.json *.sk3d)'
HELP="""打开一段单人全身录像，点击 Reconstruct 3D。原生模式用 RTMW 和 InstantHMR，Lite 使用 MediaPipe。两种模式均在本机运行。选项不改变已生成的动作。

空格播放或暂停，左右逐帧，滚轮缩放。三维画面左拖旋转，右拖平移，双击回到全身。浅青色骨骼可关闭。Face Overlay 显示原片实测面部点。缺少可靠身体的帧隐藏模型。

左脚青圈，右脚橙圈。要求前掌和脚跟都接近地面，并有原片支撑证据。Lock 控制显示。更改选项后点 Apply Correction。新建默认 Strong，适合水平固定机位。俯拍或角度不清时选 Conservative 限制弯膝修正。取消 Enable Correction 可以对比脚部修正前的姿势。时间轴拖动锁段边缘或右击编辑，Ctrl+Z 撤销。腾空、缺测和明显踮脚会限制手动锁段。调整两端裁切手柄改变播放和动画导出范围。原始轨迹保持完整。

File 菜单可保存项目、重开、导出 BVH、FBX 或静音对照视频。项目文件引用本机原片和结果文件夹，移动前请一并保留。每次重建使用独立目录，含个人轨迹，默认仅本机私用。BVH 和 FBX 缺测时保留时长并沿用邻近有效姿势。FBX 需 Blender。

时间轴的 2× 3D 在原速播放时增加三维中间姿势，暂停或逐帧仍看原帧。File → Export MP4 保留原帧率，Export MP4 · 2× FPS 单独导出双倍帧率视频。原片每帧显示两次，三维角色在同人同镜头的有效相邻姿势间插值。30 fps 输入得到原速 60 fps 输出。

Native 默认复核遮挡。预览和导出共用指尖轮廓、腕掌与前掌解算。原生角色完整舞台可从 File → Native Stage 选择本机模型原工程，独立使用未裁剪的动作，按实际绑定重算表情、布料和脚底。需自备受支持的授权工程与 Blender。

建议单人全身、光线充分、脚底清楚，1–120 fps 恒帧率。多人同框、遮挡、倒置及移动镜头下结果需复核。三维位移和锁定均为估计。"""

def read(path):
    return Path(path).read_text(encoding='utf-8')

def save_json(path, obj):
    dst=Path(path)
    tmp=dst.with_name(dst.name+'.'+uuid.uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(dst)

def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def box(vertical=False,margin=0,gap=5,kind=None):
    w=QFrame() if kind else QWidget()
    if kind:
        w.setObjectName(kind)
    layout=(QVBoxLayout if vertical else QHBoxLayout)(w)
    layout.setContentsMargins(margin,margin,margin,margin)
    layout.setSpacing(gap)
    return w

def row(*items,header=False):
    w=box(False,4 if header else 0,6,'editorHeader' if header else None)
    for x in items:
        if x is None:w.layout().addStretch(1)
        else:w.layout().addWidget(QLabel(x) if isinstance(x,str) else x)
    return w

def group(title,*widgets):
    w=QGroupBox(title)
    l=QVBoxLayout(w)
    l.setContentsMargins(5,7,5,6)
    l.setSpacing(5)
    for item in widgets:
        l.addWidget(QLabel(item) if isinstance(item,str) else item)
    return w

def label(text='',name='muted'):
    w=QLabel(text)
    w.setTextFormat(Qt.PlainText)
    w.setObjectName(name)
    return w

def button(text,action,kind='',tip=''):
    b=QPushButton(text)
    b.clicked.connect(lambda _=False: action())
    if kind:b.setObjectName(kind)
    if tip:b.setToolTip(tip)
    return b

def check(text,default=True,action=None):
    w=QCheckBox(text)
    w.setChecked(default)
    if action:w.toggled.connect(action)
    return w

def choices(items,handler=None):
    w=QComboBox()
    w.addItems(items)
    if handler:w.currentTextChanged.connect(handler)
    return w

class Task(QThread):
    success=Signal(object)
    failure=Signal(str)
    def __init__(self,fn,parent):
        super().__init__(parent)
        self.fn=fn
    def run(self):
        try:
            self.success.emit(self.fn())
        except Exception as error:
            traceback.print_exc()
            self.failure.emit(str(error))

def load_take(path,source=None,*,initial_strong=None):
    path=Path(path).resolve()
    state={}
    if path.suffix.lower()=='.sk3d':
        state=json.loads(read(path))
        if state.get('schema')!='studio-edit/1':
            raise ValueError('Unsupported project')
        path=Path(state['take'])
    info=json.loads(read(path))
    if info.get('schema')!='skeleton-studio/1':
        raise ValueError('Select take.json inside the result folder.')
    base=path.parent
    video=Path(source or state.get('video') or info['source'])
    if not video.is_file():
        raise FileNotFoundError('Source missing. Use File → Relink Project to select the same video.')
    motion=json.loads(read(base/'motion.json'))
    review=json.loads(read(base/'review.json'))
    if digest(video)!=review['source_sha256']:
        raise ValueError('Video content differs from the original take.')
    if len(motion['poses'])!=info['frames'] or motion['schema']!='skeleton-motion/v2':
        raise ValueError('Inconsistent take')
    with np.load(base/'performance.npz',allow_pickle=False) as archive:
        perf={k:archive[k] for k in ('feet','shoe_axes','size','camera','cuts',
              'owners','photo','digits','contours','validation')}
        if 'hmr_digits' in archive:
            perf['hmr_digits']=archive['hmr_digits']
        if 'grip_views' in archive:
            perf['grip_views']=archive['grip_views']
        if 'wrist_views' in archive:
            perf['wrist_views']=archive['wrist_views']
        if 'wrist_world' in archive:
            perf['wrist_world']=archive['wrist_world']
            if perf['wrist_world'].shape!=(info['frames'],2,3,21,3):
                raise ValueError('The 3D hand observations have an invalid shape.')
    if any(len(v)!=info['frames'] for key,v in perf.items() if key!='size'):
        raise ValueError('Hand, foot and video observations must share the same time range.')
    # Background loaders for the UI solve just the selected fit. Keep the
    # original conservative default for programmatic callers.
    strong = initial_strong is not None and bool(state.get('strong', initial_strong))
    solved=rig.solve(motion,review,performance=perf,support_fit='strong' if strong else True)
    return dict(take=path,info=info,video=video,motion=motion,review=review,raw=solved,
                state=state,obs=contact.overlays(motion,review),performance=perf,solved_strong=strong)

def detect_one(path,frame):
    from privacy_skeleton.body_capture import checked,fit_observation
    from privacy_skeleton._rtmlib import YOLOX
    detector=YOLOX(checked(MODELS/'detector.onnx',
        MODEL_HASHES['detector.onnx']),
        model_input_size=(640,640),score_thr=.3,device='cpu')
    cap=cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
        ok,bgr=cap.read()
        if not ok:raise ValueError('Cannot read this frame')
        fitted,(x,y,w,h)=fit_observation(bgr)
        boxes=np.asarray(detector(fitted)).reshape(-1,4)
        return (boxes-[x,y,x,y])*([bgr.shape[1],bgr.shape[0]]*2)/[w,h,w,h]
    finally:cap.release()

class Studio(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.setAcceptDrops(True)
        self.resize(1680,1000)
        self.video_path=self.take=self.raw=self.motion=self.data=self.obs=None
        self.fitted=self.unfitted=self.strong=self.review=self.performance=None
        self.info={}
        self.rate=30.
        self.total=0
        self.playing=False
        self.playback_2x=False
        self.sample_phase=0
        self.worker=self.task=None
        self.native_job=False
        self.busy=False
        self.ready=False
        self.detached=False
        self.error=None
        self.timer=QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.console=QPlainTextEdit()
        self.console.setReadOnly(True)
        self.console.setMaximumBlockCount(500)
        self.console.setWindowTitle('Process Console')
        self.console.resize(830,440)
        self.video=VideoView()
        self.video.setMinimumSize(155,185)
        self.video.actor_color='#dedede'
        self.video.metadata_ready.connect(self.metadata)
        self.video.frame_presented.connect(self.presented)
        self.video.decode_error.connect(self.fail)
        self.video.open_requested.connect(self.choose_video)
        self.stage=Stage(SRC)
        self.slider=TimelineSlider()
        self.slider.set_correction_tracks((True,True)+(False,)*(len(CONTACT_LABELS)-2))
        self.slider.setRange(0,0)
        self.slider.valueChanged.connect(self.seek)
        self.slider.clip_changed.connect(self.clip_changed)
        self.slider.trim_started.connect(self.pause)
        self.slider.contacts_edit_started.connect(self.pause)
        self.slider.contacts_changed.connect(self.edited)
        self.slider.contacts_reset.connect(self.reset_locks)
        self.slider.sliderPressed.connect(self.pause)
        main=box(True,4,3)
        self.setCentralWidget(main)
        self.title=label('Motion Workspace   |   Open a video or drop it here')
        self.title.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
        brand=row(label('Skeleton 3D','brand'),self.title,header=True)
        brand.layout().setStretch(1,1)
        main.layout().addWidget(brand)
        workspace=QSplitter(Qt.Horizontal)
        workspace.setChildrenCollapsible(False)
        workspace.setHandleWidth(4)
        main.layout().addWidget(workspace,1)
        left=QSplitter(Qt.Vertical)
        left.setChildrenCollapsible(False)
        left.setHandleWidth(4)
        views=QSplitter(Qt.Horizontal)
        views.setChildrenCollapsible(False)
        views.setHandleWidth(4)
        views.addWidget(self.movie_panel())
        views.addWidget(self.viewer_panel())
        views.setSizes([560,840])
        left.addWidget(views)
        left.addWidget(self.transport())
        left.setStretchFactor(0,1)
        left.setStretchFactor(1,0)
        left.setSizes([740,210])
        workspace.addWidget(left)
        workspace.addWidget(self.options())
        workspace.setStretchFactor(0,1)
        workspace.setStretchFactor(1,0)
        workspace.setSizes([1385,265])
        self.bar=QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        self.bar.setValue(0)
        main.layout().addWidget(self.bar)
        self.status=label('Open a video (Ctrl+O) or a saved project.','status')
        self.status.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
        self.timing=label('CPU · Local','taskInfo')
        bottom=row(self.status,self.timing,button('Console',self.console.show))
        bottom.layout().setStretch(0,1)
        main.layout().addWidget(bottom)
        self.menus()
        self.update_controls()

    def menus(self):
        f=self.menuBar().addMenu('File')
        def add(menu,title,action,key=None):
            item=QAction(title,self)
            if key:item.setShortcut(QKeySequence(key))
            item.triggered.connect(lambda _=False:action())
            menu.addAction(item)
            return item
        add(f,'Open Video…',self.choose_video,'Ctrl+O')
        add(f,'Open Project…',self.choose_take,'Ctrl+Shift+O')
        add(f,'Relink Project…',lambda:self.choose_take(True))
        self.save_action=add(f,'Save Project As…',self.save_project,'Ctrl+S')
        self.folder_action=add(f,'Show Result Folder',lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.take.parent))))
        f.addSeparator()
        self.exports=[add(f,'Export '+kind+'…',lambda k=kind:self.export(k)) for kind in ['BVH','FBX','MP4','NPZ']]
        self.exports.append(add(f,'Export MP4 · 2× FPS…',lambda:self.export('MP4',rate_scale=2)))
        self.exports.append(add(f,'Native Stage · Full Take (Blender)…',self.export_stage))
        f.addSeparator()
        add(f,'Exit',self.close,'Alt+F4')
        e=self.menuBar().addMenu('Edit')
        add(e,'Undo Lock',self.slider.undo_contact,'Ctrl+Z')
        add(e,'Redo Lock',self.slider.redo_contact,'Ctrl+Y')
        add(e,'Delete Lock',self.slider.delete_contact,'Delete')
        add(e,'Reset Locks',self.reset_locks)
        add(e,'Reset Trim',self.slider.reset_trim)
        h=self.menuBar().addMenu('Help')
        add(h,'使用说明 / Controls',self.help,'F1')
        add(h,'Model Manager',self.models)
        add(h,'许可协议与第三方声明 / Licenses and Notices',self.show_licenses)
        for key,fn in [('Space',self.play),('Left',lambda:self.step(-1)),('Right',lambda:self.step(1))]:
            a=QAction(self)
            a.setShortcut(QKeySequence(key))
            a.triggered.connect(lambda _=False,f=fn:f())
            self.addAction(a)

    def movie_panel(self):
        panel=box(True,0,2,'editor')
        self.source_fps=label('')
        self.overlay=check('Overlays',True,lambda v:self.view_flag(self.video,'show_observations',v))
        self.pixel=check('Pixelate',False,self.privacy)
        self.hide_video=check('Hide video',False,self.privacy)
        self.block=QSpinBox()
        self.block.setRange(2,128)
        self.block.setValue(self.video.pixel_block)
        self.block.setToolTip('Pixel block size')
        self.block.valueChanged.connect(self.privacy)
        panel.layout().addWidget(row('Movie Clip',None,self.source_fps,self.overlay,self.pixel,self.block,self.hide_video,header=True))
        split=QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        rail=box(True,4)
        tabs=QTabBar()
        tabs.setExpanding(False)
        tabs.setObjectName('modelManagerTabs')
        tabs.addTab('Track')
        rail.layout().addWidget(tabs)
        self.tint=button('',self.set_tint,tip='Change actor colour')
        self.tint.setFixedSize(21,21)
        self.set_tint('#b5b5b5')
        rail.layout().addWidget(row('Tracks',None,self.tint,button('?',self.help)))
        self.people=QListWidget()
        self.people.setObjectName('peopleList')
        self.people.setMinimumWidth(88)
        self.people.setIconSize(QSize(34,56))
        self.people.itemChanged.connect(self.visibility)
        self.people.itemDoubleClicked.connect(self.rename)
        rail.layout().addWidget(self.people,1)
        self.count=label('No actors')
        rail.layout().addWidget(self.count)
        split.addWidget(rail)
        source=box(True,1,2)
        source.layout().addWidget(self.video,1)
        self.find=button('Find person',self.detect)
        self.open_btn=button('Open Video…',self.choose_video)
        source.layout().addWidget(row(self.find,self.open_btn,None))
        self.speed_label=label('Original FPS')
        source.layout().addWidget(row(self.speed_label,None))
        split.addWidget(source)
        split.setSizes([155,400])
        panel.layout().addWidget(split,1)
        return panel

    def viewer_panel(self):
        panel=box(True,0,2,'editor')
        self.bone=check('Bone Overlay',True,lambda v:self.view_flag(self.stage,'bones',v))
        self.face=check('Face Overlay',True,lambda v:self.video.update())
        self.camera=choices(['Perspective','Front','Back','Left','Right','Top','Bottom'],self.stage.set_view)
        self.stage.view_changed.connect(self.sync_camera)
        self.motion_label=label('')
        panel.layout().addWidget(row('3D Viewport',self.motion_label,None,self.bone,self.face,self.camera,
                                     button('Frame All',self.stage.frame_all),header=True))
        panel.layout().addWidget(self.stage,1)
        def mode(text,key,default=True):
            return check(text,default,lambda v:self.view_flag(self.stage,key,v))
        self.locks=mode('Lock','show_foot_locks')
        self.follow=check('Follow Actor',True,self.stage.set_follow)
        panel.layout().addWidget(row(mode('Floor Grid','show_grid'),mode('Correction Floor','show_correction_floor',False),
            mode('Motion Path','show_trajectory'),self.locks,mode('Name','show_names'),self.follow,None))
        return panel

    def transport(self):
        panel=box(True,1,2,'editor')
        self.play_btn=button('',self.play,'transport','Play / Pause (Space)')
        self.icon()
        self.loop=button('Loop',lambda:None,'transport')
        self.loop.setCheckable(True)
        self.loop.setChecked(True)
        self.frame=QSpinBox()
        self.frame.setRange(1,1)
        self.frame.setMinimumWidth(65)
        self.frame.valueChanged.connect(lambda i:self.jump(i-1))
        self.clock=label('0.00 / 0.00 s','status')
        self.speed=choices(['0.25x','0.5x','1x','1.5x','2x'],lambda _:self.pause())
        self.speed.setCurrentIndex(2)
        self.smooth=check('2× 3D',False,lambda _:self.pause())
        self.smooth.setToolTip('原速播放时为三维骨架增加中间姿势，原片保持源帧。暂停和逐帧回到原帧。')
        def t(name,fn):return button(name,fn,'transport')
        panel.layout().addWidget(row('Timeline',button('?',self.help),None,t('|<',lambda:self.jump(self.slider.clip_in)),
            t('<',lambda:self.step(-1)),self.play_btn,t('>',lambda:self.step(1)),t('>|',lambda:self.jump(self.slider.clip_out-1)),
            self.loop,self.smooth,None,self.frame,self.clock,self.speed,header=True))
        self.trim=label('Clip')
        panel.layout().addWidget(row(self.trim,None,button('Reset Locks',self.reset_locks),
                                        button('Frame All',self.slider.frame_all),button('Reset Trim',self.slider.reset_trim)))
        panel.layout().addWidget(self.slider,1)
        return panel

    def options(self):
        panel=box(True,5,6,'editor')
        body=box(True,3,6)
        self.backend=choices(['Skeleton 3D · Native','Skeleton 3D · Lite'],self.mode_change)
        body.layout().addWidget(group('AI Motion Model',self.backend,row(None,button('? Model Guide',self.help))))
        self.recover=check('Review occluded limbs',True)
        self.recover.setToolTip('Run the extra geometry recovery pass of the native engine.')
        body.layout().addWidget(group('Capture Settings',self.recover,label('Body · Hands · Face · Feet')))
        self.enable=check('Enable Correction',True)
        self.enable.setToolTip('Apply Correction 切换脚底姿势拟合与水平防滑。关闭后保留原模型的足部解算。')
        self.correction_mode=choices(['Conservative','Strong · level camera'])
        self.correction_mode.setCurrentIndex(1)
        self.correction_mode.setToolTip('Strong 适合接近水平的固定机位。俯拍下可能明显改变膝部位置。')
        self.lock_preset=choices(['Normal','Strict','Soft'])
        self.lock_preset.setToolTip('Normal / Strict / Soft 的前掌和后跟最大离地容差为 26 / 14 / 36 mm。')
        self.floor_height=QDoubleSpinBox()
        self.floor_height.setDecimals(3)
        self.floor_height.setRange(-1,1)
        self.floor_height.setSingleStep(.005)
        self.floor_height.setSuffix(' m')
        self.auto_floor=check('Auto Floor Height',True,lambda value:self.floor_height.setEnabled(not value))
        self.floor_height.setEnabled(False)
        self.apply_btn=button('Apply Correction',self.apply_settings)
        body.layout().addWidget(group('Motion Correction',self.enable,'Flat Ground / Foot',self.correction_mode,
            'Lock Preset',self.lock_preset,'Ground Contact / Correction Floor',self.auto_floor,'Floor Height (World Y)',
            self.floor_height,self.apply_btn))
        self.resources=choices(['Automatic · CPU','Eco · up to 4 threads'])
        body.layout().addWidget(group('Processing Resources',self.resources))
        self.model_status=label('Local weights')
        body.layout().addWidget(group('Skeleton 3D Models',self.model_status,button('Model Manager',self.models)))
        self.results=label('No result')
        self.results.setWordWrap(True)
        body.layout().addWidget(group('Take',self.results))
        body.layout().addStretch(1)
        scroll=QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(body)
        scroll.setMinimumWidth(239)
        panel.layout().addWidget(scroll,1)
        self.build=button('Reconstruct 3D',self.reconstruct,'primary')
        self.prepare=button('Prepare Preview',self.preview)
        self.stop=button('Cancel Job',self.cancel)
        for w in [self.build,self.prepare,self.stop]:
            panel.layout().addWidget(w)
        self.hashes=MODEL_HASHES
        if missing_models(True) and not missing_models(False):
            self.backend.setCurrentIndex(1)
        self.mode_change()
        return panel

    def mode_change(self,*_):
        native=self.backend.currentIndex()==0
        self.recover.setEnabled(native and not self.busy)
        expected=expected_models(native)
        count=sum((MODELS/k).is_file() for k in expected)
        self.model_status.setText(f'{count}/{len(expected)} local files · CPU')

    def view_flag(self,widget,key,value):
        setattr(widget,key,value)
        widget.update()

    def sync_camera(self,view):
        with QSignalBlocker(self.camera):self.camera.setCurrentText(view)

    def privacy(self):
        self.video.pixel_block=self.block.value()
        self.video.obscure_video=self.pixel.isChecked()
        self.video.hide_video=self.hide_video.isChecked()
        self.thumbnail()
        self.video.update()

    def set_tint(self,value=None):
        if value is None:
            self.pause()
            value=QColorDialog.getColor(self.stage.body_color,self,'Actor colour')
        self.stage.set_body_color(value)
        self.tint.setStyleSheet('border: 1px solid #dedede; border-radius: 3px; background: '+self.stage.body_color.name())

    def show_licenses(self):
        from license_view import show_licenses
        show_licenses(self, STUDIO_VERSION, REPO, SRC/'COMPONENTS.md',
                      '本源码包随附中性人形。模型权重需自备，第三方组件和素材各自适用原许可。')

    def help(self):
        QMessageBox.information(self,APP_TITLE,HELP)

    def models(self):
        self.pause()
        def verify():
            files=MODELS
            rows=[]
            for name,value in self.hashes.items():
                path=files/name
                ok=path.is_file() and digest(path)==value
                rows.append(f'{"OK" if ok else "Check"}   {name}')
            return '\n'.join(rows)
        self.background(verify,lambda text:QMessageBox.information(self,'Model Manager · SHA-256',text+'\n\n'+str(MODELS)),'Checking model files…')

    def update_controls(self):
        loaded=self.data is not None
        self.build.setEnabled(self.ready and not self.busy)
        detected=(MODELS/'detector.onnx').is_file()
        self.find.setEnabled(self.ready and not self.busy and detected)
        self.find.setToolTip('Detect a person in the current frame' if detected else 'Requires detector.onnx')
        self.stop.setEnabled(self.worker is not None or self.native_job or getattr(self,'rendering',False))
        self.apply_btn.setEnabled(loaded and not self.busy)
        self.prepare.setEnabled(loaded and not self.busy)
        for item in [self.folder_action,self.save_action,*self.exports]:
            item.setEnabled(loaded and not self.busy)
        self.play_btn.setEnabled(self.ready and not self.busy)
        self.smooth.setEnabled(loaded and not self.busy)
        for b in [self.open_btn,self.backend,self.resources]:
            b.setEnabled(not self.busy)
        self.mode_change()

    def log(self,text):
        self.status.setText(text)
        self.status.setToolTip(text)
        self.console.appendPlainText(text)

    def fail(self,msg):
        self.error=str(msg)
        self.log('Error · '+str(msg))
        self.pause()
        if not self.busy:self.update_controls()

    def background(self,fn,done,title):
        if self.busy:return
        self.busy=True
        self.pause()
        self.update_controls()
        self.log(title)
        task=Task(fn,self)
        self.task=task
        self.after_job=done
        task.success.connect(self.done)
        task.failure.connect(self.failed)
        task.finished.connect(task.deleteLater)
        task.start()

    def done(self,result):
        self.task.wait()
        self.task=None
        self.busy=False
        self.error=None
        self.log('Done')
        try:self.after_job(result)
        except Exception as exc:
            traceback.print_exc()
            self.fail(exc)
        self.update_controls()

    def failed(self,msg):
        self.task.wait()
        self.task=None
        self.native_job=False
        self.busy=False
        self.fail(msg)

    def choose_video(self):
        if self.busy:return
        self.pause()
        path=QFileDialog.getOpenFileName(self,'Open Video','',MOVIES)[0]
        if path:self.open_video(path)

    def choose_take(self,relink=False):
        if self.busy:return
        self.pause()
        path=QFileDialog.getOpenFileName(self,'Open Project',str(HOME/'projects'),FILTER)[0]
        if path:
            video=None
            if relink:
                video=QFileDialog.getOpenFileName(self,'Locate original video','',MOVIES)[0]
                if not video:return
            self.open_take(path,video)

    def dragEnterEvent(self,event):
        urls=event.mimeData().urls()
        if len(urls)==1 and urls[0].isLocalFile() and not self.busy:event.acceptProposedAction()

    def dropEvent(self,event):
        self.open_any(event.mimeData().urls()[0].toLocalFile())

    def open_any(self,path):
        path=Path(path).resolve()
        if path.is_dir():path=path/'take.json'
        if path.suffix.lower() in ('.json','.sk3d'):self.open_take(path)
        else:self.open_video(path)

    def open_video(self,path):
        if self.busy:return
        self.pause()
        self.error=None
        self.ready=False
        self.video_path=Path(path).resolve()
        self.total=0
        self.take=self.motion=self.data=self.raw=self.obs=None
        self.fitted=self.unfitted=self.strong=self.review=self.performance=None
        self.info={}
        self.people.clear()
        self.stage.bind(None)
        self.stage.single_actor_visible=True
        self.video.projected_overlay=None
        self.slider.set_contacts(token=object())
        self.slider.set_media(30.,False)
        self.slider.setValue(0)
        self.count.setText('No actors')
        self.results.setText('No result')
        self.timing.setText('CPU · Local')
        self.bar.setValue(0)
        self.motion_label.clear()
        self.source_fps.clear()
        self.title.setText('Motion Workspace   |   '+self.video_path.name)
        self.setWindowTitle(APP_TITLE+'  |  '+self.video_path.name)
        self.update_controls()
        self.video.open(self.video_path)
        self.log('Opening video…')

    def metadata(self,meta):
        self.total=meta['frames']
        self.rate=float(meta['fps'])
        self.ready=True
        self.source_fps.setText(f'{self.rate:.2f} fps')
        self.speed_label.setText(f"{meta['width']} × {meta['height']}    ·    Original FPS")
        self.slider.setRange(0,self.total-1)
        self.slider.set_media(self.rate,self.data is not None)
        self.frame.setMaximum(self.total)
        self.clip_changed(self.slider.clip_in,self.slider.clip_out)
        self.log('Ready. Find person or click Reconstruct 3D.')
        if self.data is not None:
            if self.total!=len(self.data['joints']):
                self.ready=False
                self.fail('Preview and motion frame counts differ. Check the container.')
                self.stage.bind(None)
                self.data=None
                self.update_controls()
                return
            self.rate=self.info['fps']
            self.slider.set_clip(*self.state.get('clip',[0,self.total]))
            self.jump(self.state.get('index',0))
            self.log('Motion loaded. Play the animation or adjust the video clip range.')
        else:self.jump(0)
        self.update_controls()

    def detect(self):
        if self.busy or not self.ready:return
        index=self.video.index
        path=self.video_path
        def display(boxes):
            if self.obs is None:
                blank=np.full((self.total,4),np.nan)
                if len(boxes)==1:blank[index]=boxes[0]
                self.video.set_observations(dict(boxes=blank,observed=np.isfinite(blank).all(axis=1)))
                self.jump(index)
                self.people.clear()
                if len(boxes)==1:self.actor('Person 1')
                self.count.setText(f'{len(boxes)} found')
            msg='Single subject detected.' if len(boxes)==1 else 'Use one fully visible actor.'
            self.log(f'Frame {index+1} · {len(boxes)} detection(s). {msg}')
        self.background(lambda:detect_one(path,index),display,'Finding people in the displayed frame…')

    def actor(self,name):
        self.people.clear()
        entry=QListWidgetItem(name)
        entry.setFlags(entry.flags()|Qt.ItemIsUserCheckable)
        entry.setCheckState(Qt.Checked)
        entry.setSizeHint(QSize(95,58))
        self.people.addItem(entry)
        self.people.setCurrentRow(0)
        self.stage.actor_name=self.slider.person_name=name
        self.stage.single_actor_visible=True
        self.thumbnail()

    def thumbnail(self):
        if not self.people.count():return
        img=self.video.frame
        if img and not self.video.hide_video:
            img=img.scaled(38,56,Qt.KeepAspectRatio,Qt.SmoothTransformation)
        self.people.item(0).setIcon(self.video.thumbnail_icon(img))

    def visibility(self,item):
        self.stage.single_actor_visible=item.checkState()==Qt.Checked
        self.stage.update()

    def rename(self,item):
        name,ok=QInputDialog.getText(self,'Rename','Actor name',text=item.text())
        if ok and name.strip():
            item.setText(name.strip()[:48])
            self.stage.actor_name=self.slider.person_name=item.text()
            self.stage.update()
            self.slider.update()

    def presented(self,index):
        if not self.ready or getattr(self,'rendering',False):return
        if self.data is not None and index<len(self.data['joints']):
            self.stage.index=self.display_index(index)
            self.stage.update()
        if self.people.count() and self.people.item(0).icon().isNull() and not self.video.hide_video:
            self.thumbnail()

    def draw_face(self,painter,rect):
        if self.motion is None or not self.face.isChecked():return
        pts=self.motion['face']['source_landmarks']['frames'][self.video.index]
        if not pts:return
        painter.save()
        painter.setPen(QPen(QColor('#8be9ec'),1.5))
        for x,y in pts:
            if x is not None and y is not None:
                painter.drawPoint(QPointF(rect.x()+x*rect.width(),rect.y()+y*rect.height()))
        painter.restore()

    def icon(self):
        path=SRC/'assets/icons'/('pause.svg' if self.playing else 'play.svg')
        self.play_btn.setIcon(QIcon(str(path)))

    def pause(self):
        self.timer.stop()
        if self.playback_2x:
            self.playback_2x=False
            self.sample_phase=0
            self.stage.index=self.video.index
            self.stage.bind(self.data,self.floor)
        if self.playing:
            self.stage.playback=False
            self.stage.update()
        self.playing=False
        self.icon()

    def play(self):
        if not self.ready or self.busy or getattr(self,'rendering',False):return
        if self.playing:
            self.pause()
            return
        a,b=self.slider.clip_in,self.slider.clip_out
        if not a<=self.slider.value()<b-1:self.jump(a)
        if self.smooth.isChecked() and self.data is not None:
            from motion_sampling import double_rate
            data,motion=self.data,self.motion
            self.background(lambda:double_rate(data,motion),self.begin_playback,'Preparing 2× 3D playback…')
        else:self.begin_playback()

    def display_index(self,index):
        if not self.playback_2x:return index
        phase=self.sample_phase if index==self.slider.value() and index+1<self.slider.clip_out else 0
        return 2*index+phase

    def begin_playback(self,sampled=None):
        self.sample_phase=0
        if sampled is not None:
            self.playback_2x=True
            self.stage.index=self.display_index(self.video.index)
            self.stage.bind(sampled,self.floor)
        self.start_frame=self.slider.value()
        self.started=time.perf_counter()
        self.playing=True
        self.stage.playback=True
        self.icon()
        self.play_rate=self.rate*float(self.speed.currentText()[:-1])
        self.timer.setSingleShot(True)
        self.timer.start(max(1,round((500 if self.playback_2x else 1000)/self.play_rate)))

    def tick(self):
        a,b=self.slider.clip_in,self.slider.clip_out
        step=2 if self.playback_2x else 1
        elapsed=(time.perf_counter()-self.started)*self.play_rate*step
        i=self.start_frame+int(elapsed)//step
        self.sample_phase=int(elapsed)%step
        self.timer.start(max(1,round((int(elapsed)+1-elapsed)*1000/(self.play_rate*step))))
        if i>=b:
            if self.loop.isChecked():
                i=a+(i-a)%(b-a)
            else:
                self.jump(b-1)
                return
        self.slider.setValue(i)
        if self.playback_2x and self.video.index==i:
            self.stage.index=self.display_index(i)
            self.stage.update()

    def jump(self,index):
        if not self.ready:return
        self.pause()
        index=min(self.total-1,max(0,int(index)))
        if self.slider.value()==index:self.seek(index)
        else:self.slider.setValue(index)

    def step(self,inc):
        self.jump(self.slider.value()+inc)

    def seek(self,index):
        if not self.ready:return
        with QSignalBlocker(self.frame):self.frame.setValue(index+1)
        self.clock.setText(f'{index/self.rate:.2f} / {self.total/self.rate:.2f} s')
        if not getattr(self,'rendering',False):self.video.seek(index)

    def clip_changed(self,a,b):
        self.trim.setText(f'Clip: {a+1}–{b}  |  {(b-a)/self.rate:.2f} s')

    def reconstruct(self):
        if self.busy or not self.ready:return
        self.pause()
        missing=missing_models(self.backend.currentIndex()==0)
        if missing:
            self.fail(f"Missing models in {MODELS}\n"+'\n'.join(missing))
            return
        self.error=None
        self.cancelled=False
        self.busy=True
        self.worker=QProcess(self)
        self.worker.setProcessChannelMode(QProcess.MergedChannels)
        self.buffer=b''
        self.worker.readyReadStandardOutput.connect(self.pull)
        self.worker.finished.connect(self.finished)
        self.worker.errorOccurred.connect(self.process_error)
        self.target=HOME/'projects'/(time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6])
        args=['-B','-X','utf8',str(SRC/'worker.py'),str(self.video_path),str(self.target)]
        if self.backend.currentIndex()==1:args.append('--lite')
        if self.backend.currentIndex()==0 and self.recover.isChecked():args.append('--review-limbs')
        if self.resources.currentIndex():args.append('--eco')
        self.bar.setValue(0)
        self.log('Loading local models…')
        self.update_controls()
        self.worker.start(sys.executable,args)

    def process_error(self,error):
        if error==QProcess.FailedToStart:
            self.worker.deleteLater()
            self.worker=None
            self.busy=False
            self.fail('Could not start the local engine.')

    def pull(self):
        self.buffer+=bytes(self.worker.readAllStandardOutput())
        while b'\n' in self.buffer:
            line,self.buffer=self.buffer.split(b'\n',1)
            line=line.decode('utf-8','replace').strip()
            self.console.appendPlainText(line)
            if line.startswith('@studio '):
                event=json.loads(line[8:])
                if 'error' in event:self.error=event['error']
                if 'percent' in event:self.bar.setValue(event['percent'])
                if 'frame' in event:
                    self.status.setText(f"{event['phase']}   ·   {event['frame']} / {event['total']} frames")
                    self.timing.setText(f"{event['elapsed']:.1f} s   ·   {event['rss']/1048576:.0f} MiB")

    def cancel(self):
        if self.worker is not None:
            self.cancelled=True
            self.worker.kill()
        if self.native_job or getattr(self,'rendering',False):self.cancelled=True

    def finished(self,code,*_):
        self.pull()
        self.worker.deleteLater()
        self.worker=None
        self.busy=False
        if self.cancelled:
            self.log('Cancelled. Previous results kept.')
            self.bar.setValue(0)
        elif code or not (self.target/'take.json').is_file():
            self.fail(self.error or 'Reconstruction failed. See Console.')
        else:self.open_take(self.target/'take.json')
        self.update_controls()

    def open_take(self,path,source=None):
        initial_strong = self.correction_mode.currentIndex() == 1
        self.background(lambda:load_take(path,source,initial_strong=initial_strong),self.attach,'Reading motion and checking the source video…')

    def attach(self,take):
        self.open_video(take['video'])
        for key in ('take','motion','info','raw','state','obs','review','performance'):
            setattr(self,key,take[key])
        self.rate=self.info['fps']
        self.backend.setCurrentIndex(int(self.info['backend']=='mediapipe'))
        self.video.set_observations(self.obs)
        self.video.projected_overlay=self.draw_face
        if take.get('solved_strong'):
            self.strong=self.raw
        else:
            self.fitted=self.raw
        self.correction_mode.setCurrentIndex(int(self.state.get('strong',self.correction_mode.currentIndex())))
        self.actor(self.state.get('actor','Person 1'))
        self.count.setText('1 person')
        self.motion_label.setText(f'Motion {self.rate:.2f} fps')
        self.title.setText(f"Motion Workspace   |   {self.video_path.name}    ·    Project loaded    ·    {self.info['frames']} frames")
        self.bar.setValue(100)
        self.timing.setText(f"Done   ·   {self.info['elapsed']:.1f} s   ·   {self.info['peak_working_set']/1048576:.0f} MiB")
        self.enable.setChecked(self.state.get('enable',True))
        self.lock_preset.setCurrentText(self.state.get('preset','Normal'))
        self.floor_height.setValue(float(self.state.get('floor',0)))
        self.auto_floor.setChecked(self.state.get('automatic',True))
        self.apply_settings(self.state.get('overrides'))
        self.stage.frame_all()
        self.stage.set_view(self.state.get('view','Perspective'))
        self.follow.setChecked(self.state.get('follow',True))
        if 'camera' in self.state:
            yaw,pitch,distance,pan=self.state['camera']
            self.stage.yaw,self.stage.pitch,self.stage.distance=yaw,pitch,distance
            self.stage.pan=np.array(pan,float)
        self.bone.setChecked(self.state.get('bones',True))
        self.face.setChecked(self.state.get('face',True))
        self.set_tint(self.state.get('tint','#b5b5b5'))
        if 'privacy' in self.state:
            pixel,hidden,size=self.state['privacy']
            self.block.setValue(size)
            self.pixel.setChecked(pixel)
            self.hide_video.setChecked(hidden)
        self.overlay.setChecked(self.state.get('overlays',True))
        self.locks.setChecked(self.state.get('locks',True))

    def preview(self):
        if self.data is None or self.busy:return
        self.pause()
        try:
            self.fitted=self.unfitted=self.strong=None
            self.apply_settings(self.slider.overrides[:2])
            self.log('Preview rebuilt from saved tracks.')
        except Exception as exc:self.fail(exc)

    def apply_settings(self,overrides=None):
        if self.raw is None:return
        self.preset=self.lock_preset.currentText()
        self.enabled=self.enable.isChecked()
        if not self.enabled and self.unfitted is None:
            self.unfitted=rig.solve(self.motion,self.review,performance=self.performance,support_fit=False)
        self.level_mode=self.correction_mode.currentIndex()==1
        if self.level_mode and self.strong is None:
            self.strong=rig.solve(self.motion,self.review,performance=self.performance,support_fit='strong')
        if not self.level_mode and self.fitted is None:
            self.fitted=rig.solve(self.motion,self.review,performance=self.performance)
        fitted=self.strong if self.level_mode else self.fitted
        self.raw=fitted if self.enabled else self.unfitted
        self.floor=0. if self.auto_floor.isChecked() else self.floor_height.value()
        self.automatic=self.auto_floor.isChecked()
        automatic=contact.tracks(self.motion,fitted,self.preset)
        if overrides is None and self.slider.contacts_available:overrides=self.slider.overrides[:2]
        edits=overrides or [None,None]
        requested=[automatic[s] if edits[s] is None else edits[s] for s in range(2)]
        locks=contact.effective(self.motion,fitted,requested,self.preset)
        self.slider.set_contacts(locks,automatic,self.enabled,str(self.take),object(),edits)
        self.slider.set_correction_tracks((self.enabled,self.enabled)+(False,)*(len(CONTACT_LABELS)-2))
        self.apply_locks(locks)

    def apply_locks(self,locks):
        if self.playing:self.pause()
        self.data=contact.correct(self.motion,self.raw,locks,self.enabled,self.floor)
        self.stage.bind(self.data,self.floor)
        self.stage.index=min(self.video.index,len(self.data['joints'])-1)
        counts=self.data['active'].sum(0)
        details=np.linalg.norm(self.data['local_rotations'][:,22:].reshape(-1,2,20,3,3)-np.eye(3),axis=(-2,-1))
        hands=((details.max(axis=2)>1.e-4)&self.raw['valid'][:,None]).sum(axis=0)
        self.results.setToolTip('Fingers 统计非默认指节姿势帧，含跨帧保持。Lock 统计两侧估计全掌接触帧。')
        self.results.setText(f"{self.info['backend']}   ·   {self.info['conversion_fps']:.2f} fps\n"
            f"Body {self.raw['valid'].sum()} / {len(self.raw['valid'])}   ·   Face {self.info['audit']['measured_face']}\n"
            f"Fingers   L {hands[0]}   R {hands[1]} frames\n"
            f"Lock   L {counts[0]}   R {counts[1]} frames")
        self.log(f'Applied {self.preset} · L {counts[0]} / R {counts[1]} locked frames')

    def edited(self,overrides,ranges):
        if not self.raw or not self.enabled:return
        locks=contact.effective(self.motion,self.raw,ranges,self.preset)
        self.apply_locks(locks)
        if locks!=ranges[:2]:
            for s in (0,1):
                self.slider.contacts[s]=locks[s]
            self.slider._index_contacts()
            self.log('Excluded unobserved, airborne or raised soles.')

    def reset_locks(self):
        if self.raw:
            self.apply_settings([None,None])

    def save_project(self):
        self.pause()
        name=QFileDialog.getSaveFileName(self,'Save Project As',str(self.take.parent/'edit.sk3d'),'Skeleton Studio (*.sk3d)')[0]
        if not name:return
        try:
            save_json(name,self.snapshot())
            self.log('Saved '+name)
        except Exception as exc:self.fail(exc)

    def snapshot(self):
        return dict(schema='studio-edit/1',take=str(self.take),video=str(self.video_path),
                    actor=self.stage.actor_name,index=self.slider.value(),view=self.stage.view_name,
                    camera=[self.stage.yaw,self.stage.pitch,self.stage.distance,self.stage.pan.tolist()],
                    clip=[self.slider.clip_in,self.slider.clip_out],overrides=self.slider.overrides[:2],
                    enable=self.enabled,strong=self.level_mode,preset=self.preset,floor=self.floor,automatic=self.automatic,
                    follow=self.stage.follow,bones=self.bone.isChecked(),overlays=self.overlay.isChecked(),
                    face=self.face.isChecked(),tint=self.stage.body_color.name(),
                    privacy=[self.pixel.isChecked(),self.hide_video.isChecked(),self.block.value()],
                    locks=self.locks.isChecked())

    def export_stage(self):
        if not self.data or self.busy:return
        self.pause()
        import native_stage
        source=QFileDialog.getOpenFileName(self,'原生舞台 · 选择授权角色原工程（完整录像）',
                    str(HOME),'Blender (*.blend)')[0]
        if not source:return
        blender=shutil.which('blender.exe') or ''
        if not Path(blender).is_file():
            blender=QFileDialog.getOpenFileName(self,'Select Blender','','Blender (blender.exe)')[0]
            if not blender:return
        folder=QFileDialog.getExistingDirectory(self,'选择原生工程与署名视频输出目录',str(self.take.parent))
        if not folder:return
        self.native_job=True
        self.cancelled=False
        take=self.take
        def finish(path):
            self.native_job=False
            self.log(f'Saved {path}' if path else 'Native Stage cancelled. Existing files kept.')
        self.background(lambda:native_stage.export(Path(blender),Path(source),take,Path(folder),
                        lambda:self.cancelled),finish,'Native Stage · Baking, checking contact and rendering full take…')

    def export(self,kind,rate_scale=1):
        if not self.data or self.busy:return
        self.pause()
        prefix='preview-2x' if rate_scale==2 else 'preview'
        name=QFileDialog.getSaveFileName(self,'Export '+kind,str(self.take.parent/(prefix+'.'+kind.lower())),
                                         f'{kind} (*.{kind.lower()})')[0]
        if not name:return
        target=Path(name).resolve()
        if target in (self.video_path,self.take.parent/'performance.npz') or target.suffix.lower()!='.'+kind.lower():
            self.fail('Choose a separate file with the correct extension.')
            return
        if kind=='MP4':
            self.render_to(target,rate_scale=rate_scale)
            return
        blender=None
        if kind=='FBX':
            blender=shutil.which('blender.exe') or ''
            if not Path(blender).is_file():
                blender=QFileDialog.getOpenFileName(self,'Select Blender','','Blender (blender.exe)')[0]
                if not blender:return
        from export_motion import write_bvh,write_fbx
        a,b=self.slider.clip_in,self.slider.clip_out
        data=self.data
        fps=self.rate
        def do_export():
            if kind=='FBX':return write_fbx(target,data,fps,a,b,blender)
            if kind=='BVH':return write_bvh(target,data,fps,a,b)
            channels={k:v[a:b] for k,v in data.items()
                      if k.startswith(('toe_','hand_')) and isinstance(v,np.ndarray)
                      and v.ndim and len(v)==len(data['valid']) and v.dtype.kind in 'bifu'}
            with target.open('wb') as out:
                np.savez_compressed(out,fps=fps,source_frame=np.arange(a,b),names=data['names'],parents=data['parents'],
                                    **channels,
                                    **{k:data[k][a:b] for k in ('joints','rotations','local_rotations','heels','toes','active','valid')})
            return dict(frames=b-a,path=str(target),missing=0)
        self.background(do_export,lambda x:self.log(f"Saved {x['frames']} frames · {x['missing']} held · {x['path']}"),'Exporting '+kind+'…')

    def render_to(self,path,workspace=False,rate_scale=1):
        from render import save_movie
        self.pause()
        self.busy=self.rendering=True
        self.cancelled=False
        self.update_controls()
        old=self.slider.value()
        self.error=None
        try:
            self.log('Rendering…')
            count=save_movie(self,path,workspace,rate_scale=rate_scale)
            self.log(f'Saved {count} frames · {path}')
        except InterruptedError:
            self.log('Export cancelled.')
        except Exception as exc:
            traceback.print_exc()
            self.fail(exc)
        finally:
            self.rendering=self.busy=False
            self.update_controls()
            self.video.set_external_frame(None)
            self.jump(old)

    def closeEvent(self,event):
        if self.busy:
            self.log('Finish or cancel the current job before closing.')
            event.ignore()
            return
        self.pause()
        self.video.shutdown()
        self.console.close()
        super().closeEvent(event)

def create():
    app=QApplication.instance() or QApplication(sys.argv[:1])
    configure_application(app)
    app.setApplicationName('Skeleton 3D Studio')
    app.setApplicationVersion(STUDIO_VERSION)
    app.setStyleSheet(app.styleSheet()+'\nQSplitter::handle{background:#1c1c1c} QProgressBar{background:#191919;border:0} QProgressBar::chunk{background:#6289ad}')
    return app

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('path',nargs='?')
    ap.add_argument('--check',action='store_true')
    ap.add_argument('--receipt',type=Path,help=argparse.SUPPRESS)
    args=ap.parse_args()
    if args.check:os.environ['QT_QPA_PLATFORM']='offscreen'
    app=create()
    window=Studio()
    if args.check:
        window.show()
        app.processEvents()
        receipt={'ready':True,'python':sys.executable,'home':str(HOME)}
        if args.path:
            window.open_any(args.path)
            until=time.monotonic()+120.
            while time.monotonic()<until:
                app.processEvents()
                if window.error:raise RuntimeError(str(window.error))
                if (window.ready and not window.busy and window.data is not None
                        and window.video.frame is not None and window.video.index==window.slider.value()
                        and getattr(window.stage,'mesh_presented_index',None)==window.video.index):
                    break
                time.sleep(.005)
            else:
                raise TimeoutError('Project did not present synchronized video and mesh.')
            receipt.update(project=str(Path(args.path).resolve()),frames=window.total,index=window.video.index)
            window.pause()
        window.close()
        if args.receipt:
            with args.receipt.open('x',encoding='utf-8') as stream:
                json.dump(receipt,stream)
        print('Skeleton 3D Studio ready')
    else:
        window.showMaximized()
        if args.path:window.open_any(args.path)
        raise SystemExit(app.exec())
