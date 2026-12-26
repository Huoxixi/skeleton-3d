# SPDX-License-Identifier: GPL-3.0-only
"""Export the exact selected, solved Studio pose range as BVH or a skinned FBX."""
from pathlib import Path
import operator
import os
import subprocess
import tempfile

import numpy as np


def _selection(solved, fps, first, end):
    first, end = operator.index(first), operator.index(end)
    fps = float(fps)
    if not np.isfinite(fps) or fps <= 0 or fps > 120.001:
        raise ValueError("帧率应在 0 至 120 FPS 之间。")
    if not 0 <= first < end <= len(solved["valid"]):
        raise ValueError("请选择有效的导出帧范围。")
    valid = np.asarray(solved["valid"][first:end], dtype=bool)
    if not valid.any():
        raise ValueError("所选范围没有可导出的身体姿势。")
    # BVH and FBX don't share an absent-pose channel. Preserve time, hold
    # within this selection only, and use its first available pose at the head.
    pick = np.maximum.accumulate(np.where(valid, np.arange(first, end), -1))
    pick[pick < 0] = first + int(valid.argmax())
    parents = np.asarray(solved["parents"], dtype=int)
    names = list(map(str, solved["names"]))
    rest = np.asarray(solved["rest_joints"], dtype=float)
    root = np.asarray(solved["joints"])[pick, 0]
    local = np.asarray(solved["local_rotations"])[pick]
    k = len(names)
    if (not k or len(set(names)) != k or parents.shape != (k,) or parents[0] != -1
            or any(not 0 <= p < i for i, p in enumerate(parents[1:], 1))
            or any(not n or not n.replace("_", "").isalnum() for n in names)):
        raise ValueError("导出需要单根、关节名称唯一的有效骨架。")
    if (rest.shape != (k, 3) or root.shape != (len(pick), 3)
            or local.shape != (len(pick), k, 3, 3)
            or not all(np.isfinite(a).all() for a in (rest, root, local))):
        raise ValueError("姿态包含无效坐标或旋转。")
    data = dict(names=np.array(names), parents=parents, rest_joints=rest,
                root=root, local=local, fps=fps)
    return data, int((~valid).sum())


def _zxy(matrices):
    """Intrinsic Z-X-Y angles with a continuous choice of the two Euler branches."""
    m = np.asarray(matrices, dtype=np.float64)
    cx = np.hypot(m[..., 2, 0], m[..., 2, 2])
    x = np.arctan2(m[..., 2, 1], cx)
    y = np.arctan2(-m[..., 2, 0], m[..., 2, 2])
    z = np.arctan2(-m[..., 0, 1], m[..., 1, 1])
    out = np.stack([z, x, y], axis=-1)
    for i in range(len(out)):
        previous = out[i - 1] if i else np.zeros_like(out[i])
        singular = cx[i] < 1e-6
        if singular.any():
            # At +/-90 degrees only z +/- y is observable.
            a = np.arctan2(m[i, singular, 1, 0], m[i, singular, 0, 0])
            prior_y = previous[singular, 2]
            out[i, singular, 0] = a - np.sign(x[i, singular]) * prior_y
            out[i, singular, 2] = prior_y
        if i:
            alt = out[i] * [1., -1., 1.] + np.pi
            candidates = np.stack([out[i], alt]) - previous
            candidates -= 2 * np.pi * np.rint(candidates / (2 * np.pi))
            use_alt = (candidates[1] ** 2).sum(-1) < (candidates[0] ** 2).sum(-1)
            out[i] = previous + np.where(use_alt[:, None], candidates[1], candidates[0])
    return np.degrees(out)


def _skeleton(data):
    names, parents = data['names'], data['parents']
    rest = data['rest_joints'] * 100.
    order, lines = [], ['HIERARCHY']

    def visit(j, level):
        indent = '  ' * level
        order.append(j)
        lines.append(indent + ('JOINT ' if j else 'ROOT ') + names[j])
        lines.append(indent + '{')
        off = rest[j] - rest[parents[j]] if j else np.zeros(3)
        lines.append(indent + '  OFFSET %.8f %.8f %.8f' % tuple(off))
        channels = '6 Xposition Yposition Zposition ' if not j else '3 '
        lines.append(indent + '  CHANNELS ' + channels + 'Zrotation Xrotation Yrotation')
        children = np.flatnonzero(parents == j)
        for c in children:
            visit(int(c), level + 1)
        if not len(children):
            tail = off * (.75 if np.linalg.norm(off) < 5 else .4)
            lines.extend([indent + '  End Site', indent + '  {',
                          indent + '    OFFSET %.8f %.8f %.8f' % tuple(tail),
                          indent + '  }'])
        lines.append(indent + '}')
    visit(0, 0)
    return order, lines


def _result(path, data, missing):
    return dict(path=str(path), frames=len(data['root']), missing=missing,
                bones=len(data['names']), fps=data['fps'], bytes=path.stat().st_size)


def write_bvh(path, solved, fps, first, end):
    """Write [first, end) at the original FPS. BVH units are cm, Y up, +Z toward viewer."""
    data, missing = _selection(solved, fps, first, end)
    path = Path(path)
    order, lines = _skeleton(data)
    n = len(data['root'])
    lines.extend(['MOTION', f'Frames: {n}', 'Frame Time: %.12f' % (1. / data['fps'])])
    angles = _zxy(data['local'])[:, order].reshape(n, -1)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='studio-bvh-', dir=path.parent) as folder:
        tmp = Path(folder) / 'motion.bvh'
        with tmp.open('w', encoding='utf-8', newline='\n') as stream:
            stream.write('\n'.join(lines) + '\n')
            for p, row in zip(data['root'], angles):
                stream.write(' '.join('%.7f' % v for v in np.r_[p * 100., row]) + '\n')
        os.replace(tmp, path)
    return _result(path, data, missing)


def write_fbx(path, solved, fps, first, end, blender):
    """Write a skinned animated FBX from an isolated Blender background process."""
    if not blender or not Path(blender).is_file():
        raise FileNotFoundError("请先选择本机 Blender 可执行文件。")
    data, missing = _selection(solved, fps, first, end)
    for key in ['rest_vertices', 'skin_indices', 'skin_weights', 'faces']:
        data[key] = np.asarray(solved[key])
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    worker = Path(__file__).with_name("fbx_blender.py").resolve()
    with tempfile.TemporaryDirectory(prefix='studio-fbx-', dir=path.parent) as folder:
        tmp = Path(folder) / 'motion.fbx'
        source = Path(folder) / 'take.npz'
        np.savez(source, **data)
        command = [str(Path(blender).resolve()), '--background', '--factory-startup',
                   '--disable-autoexec', '--python-exit-code', '1', '--python', str(worker),
                   '--', str(source), str(tmp)]
        result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if result.returncode or not tmp.is_file() or tmp.stat().st_size < 100:
            detail = result.stdout.decode("utf-8", "replace").strip()[-1200:]
            raise RuntimeError("Blender 导出 FBX 失败。\n" + detail)
        os.replace(tmp, path)
    return _result(path, data, missing)
