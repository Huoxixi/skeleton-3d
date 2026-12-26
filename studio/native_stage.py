# SPDX-License-Identifier: GPL-3.0-only
"""Local, optional full-stage export using the repository Blender toolchain.

The specialized rigs have distinct mesh indices and shape keys. Do not
apply their vertex corrections to an unrelated rig or ship preset assets.
"""
from fractions import Fraction
from pathlib import Path
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid

from studio_paths import REPO


# Same asset identifiers as privacy_skeleton.app_dance_avatars.PRESETS.
PROFILES = {
    'c07c24d1b2fef6aa772ebfa5fe6e733a7b55b9b5e2f8d34fc1d7a194004306e7': ('anon', '千早爱音'),
    'ce7225b1daa10889bd6a7875090dfd4aa3b730a1b616621d098ab551ca6f8605': ('saki', '丰川祥子'),
    '35eb5d75ffe97bbf34e5180b4085db0bc9570850209a7a1cd682b5ad1c61abb1': ('mutsumi', '若叶睦'),
}


def plan(blender, source, take, parent):
    renderer = REPO/'tools/native/render_local_dance_avatar.py'
    with source.open('rb') as stream:
        profile = PROFILES.get(hashlib.file_digest(stream, 'sha256').hexdigest())
    if profile is None:
        raise ValueError('请选择原生角色库中受支持的 source.blend。其他角色可使用 FBX 或 BVH。')
    role, name = profile
    if not blender.is_file() or not renderer.is_file():
        raise FileNotFoundError('请检查 Blender 和 tools/native 的导出脚本。')
    info = json.loads(take.read_bytes())
    motion = take.with_name('motion.json')
    data = json.loads(motion.read_bytes())
    count = info['frames']
    if (not take.with_name('performance.npz').is_file()
            or not all(len(data[k]) == count for k in ('native_hands', 'poses', 'support'))
            or 'face' not in data or not any(data['poses'])):
        raise ValueError('原生导出需要完整的录像动作和表情、手脚数据。')
    target = parent / (role+'-'+time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6])
    command = [str(blender), '--background', '--factory-startup', '--disable-autoexec',
               str(source), '--python-exit-code', '1', '--python', str(renderer),
               '--', role, str(target), str(motion)]
    return target, command, info, name


def encode(target, info, name, cancelled):
    with tempfile.TemporaryDirectory(dir=target,prefix='encoding-') as temp:
        return _encode(target,info,name,cancelled,Path(temp)/'render.mp4')


def _encode(target, info, name, cancelled, temporary):
    import numpy as np
    import av
    from PIL import Image, ImageDraw, ImageFont
    files = sorted((p for p in target.glob('f*.jpg') if re.fullmatch(r'f\d+\.jpg',p.name)),
                   key=lambda p:int(p.stem[1:]))
    ids = [int(p.stem[1:]) for p in files]
    # render_local_dance_avatar.py bakes twelve cloth warm-up frames.
    if not ids or ids != list(range(13,13+info['frames'])):
        raise ValueError('原生帧缺失或顺序异常，请检查原生舞台日志。')
    fps = Fraction(float(info['fps'])).limit_denominator(100000)
    font = ImageFont.truetype(str(Path(os.environ['WINDIR'])/'Fonts/msyh.ttc'), 21)
    with Image.open(files[0]) as pic:
        width,height=pic.size
    with av.open(str(temporary),'w',options={'movflags':'+faststart'}) as movie:
        stream=movie.add_stream('libx264',rate=fps)
        stream.width,stream.height,stream.pix_fmt=width,height,'yuv420p'
        stream.options={'crf':'16','preset':'fast'}
        for i,path in enumerate(files):
            if cancelled():return None
            with Image.open(path) as pic:
                if pic.size!=(width,height):raise ValueError('原生帧尺寸不一致。')
                image=pic.convert('RGB')
            draw=ImageDraw.Draw(image)
            draw.text((width-20,height-15),f'{name}  ·  模型作者 很ying的哈呵',
                      fill='white',anchor='rs',font=font,stroke_width=2,stroke_fill='#242424')
            f=av.VideoFrame.from_ndarray(np.asarray(image),format='rgb24')
            f.pts,f.time_base=i,1/fps
            for packet in stream.encode(f):movie.mux(packet)
        for packet in stream.encode():movie.mux(packet)
    if cancelled():return None
    final = target/'render.mp4'
    temporary.rename(final)
    return final


def stage_input(target,take,info):
    folder=target.with_suffix('.input')
    folder.mkdir()
    motion=json.loads(take.with_name('motion.json').read_bytes())
    width,height=motion['source_size']
    motion['size']=[1080,1920] if height>width else [1920,1080]
    shutil.copyfile(take.with_name('performance.npz'),folder/'performance.npz')
    dst=folder/'motion.json'
    dst.write_text(json.dumps(motion,allow_nan=False),encoding='utf-8')
    return dst


def export(blender, source, take, parent, cancelled):
    target,command,info,name=plan(blender,source,take,parent)
    if cancelled():return None
    command[-1]=str(stage_input(target,take,info))
    log=target.with_suffix('.log')
    with log.open('xb') as stream:
        with subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
                              creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) as process:
            while process.poll() is None:
                if cancelled():
                    process.terminate()
                    return None
                time.sleep(.2)
            if process.returncode or not (target/'editable.blend').is_file():
                raise RuntimeError(f'Blender 未完成原生工程。请查看 {log}')
    return encode(target,info,name,cancelled)
