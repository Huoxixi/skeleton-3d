# SPDX-License-Identifier: GPL-3.0-only
"""Key the author's face mesh on the same Blender frames as the dancer's body."""
import json
from pathlib import Path
import numpy as np


FACE_MESH = {'anon': 'ano_face_clothes.001', 'saki': 'face', 'mutsumi': 'face'}
MORPHS = ('まばたき', 'あ', 'Dance smile', 'ワ', 'う', '上', '下')


def bind_landmarks(face, role, track, first):
    import bpy
    spec = json.loads((Path(__file__).resolve().parents[2] / 'configs/native-dance-face-landmarks.json').read_bytes())
    if len(face.data.vertices) != spec['vertex_counts'][role]:
        raise ValueError(f'Unexpected {role} face topology for point binding')
    column = spec['fields'].index(role)
    for row in spec['points']:
        label = f'FacePoint.{row[1]:03d}.{row[0]}'
        group = face.vertex_groups.get(label) or face.vertex_groups.new(name=label)
        group.add([row[column]], 1.0, 'REPLACE')
    source = track.get('source_landmarks')
    if source is not None:
        if (source['indices'] != [row[1] for row in spec['points']] or
                len(source['frames']) != len(track['observed'])):
            raise ValueError('Source point references do not match character point binding')
        for sample, observed in zip(source['frames'], track['observed']):
            if sample is None and not observed:
                continue
            xy = np.asarray(sample, dtype=float)
            if (not observed or xy.shape != (len(spec['points']), 2) or
                    not np.isfinite(xy).all() or np.any((xy < 0) | (xy > 1))):
                raise ValueError('Invalid measured face points for this source frame')
        name = 'Dance source face points.json'
        block = bpy.data.texts.get(name) or bpy.data.texts.new(name)
        block.clear()
        block.write(json.dumps(dict(first_blender_frame=first, **source), separators=(',', ':')))
        block.use_fake_user = True


def closed_smile(obj):
    """Lift both corners together, retaining the neutral separation between the lips."""
    keys = obj.data.shape_keys
    if 'Dance smile' in keys.key_blocks:
        return keys.key_blocks['Dance smile']
    base = np.empty((len(obj.data.vertices),3), np.float32)
    wide = np.empty_like(base)
    keys.reference_key.data.foreach_get('co', base.ravel())
    keys.key_blocks['い'].data.foreach_get('co', wide.ravel())
    # Locate the mouth on each of the three meshes from the actual vowel target.
    movement = np.linalg.norm(wide - base, axis=1)
    lip = base[movement > .16 * movement.max()]
    lo, hi = np.percentile(lip, [3,97], axis=0)
    center = (hi + lo) * .5
    radius = max((hi[0] - lo[0]) * .5, .001)
    x,y,z = ((base - center) / radius).T
    corner = np.exp(-((abs(x)-.87)/.46)**2 - (z/.50)**2 - (y/.95)**2)
    shaped = base.copy()
    shaped[:,0] += np.tanh(3*x) * .085 * radius * corner
    shaped[:,2] += .18 * radius * corner
    key = obj.shape_key_add(name='Dance smile', from_mix=False)
    key.data.foreach_set('co', shaped.ravel())
    return key


def apply_face(scene, role, track, first, count):
    expected = ['blink','open','smile','round','brow_up','brow_down']
    values = np.asarray(track['values'], dtype=float)
    if (track['channels'] != expected or values.shape != (count, len(expected)) or
            not np.isfinite(values).all() or np.any((values < 0) | (values > 1))):
        raise ValueError('Invalid source-frame facial animation')
    face = scene.objects[FACE_MESH[role]]
    bind_landmarks(face, role, track, first)
    closed_smile(face)
    keys = face.data.shape_keys
    blink, jaw, smile, rounded, up, down = values.T
    # On these rigs the inner lips initially move together. Clear that contact
    # before scaling the visible gap, while keeping near-closed lips together.
    jaw = np.sqrt(np.clip((jaw - .025) / .975, 0., 1.))
    # Share one opening budget across the open, smiling and rounded mouth.
    smiling_open = jaw * smile
    strengths = [blink, (jaw-smiling_open)*(1-rounded), smile*(1-jaw), smiling_open*(1-rounded),
                 rounded, up, down]
    cut_indices = set(track.get('boundaries', ()))
    for name, channel in zip(MORPHS, strengths):
        key = keys.key_blocks[name]
        for i, value in enumerate(channel):
            if 0 < i < count-1 and i not in cut_indices and i+1 not in cut_indices and channel[i-1] == value == channel[i+1]:
                continue
            key.value = float(value)
            key.keyframe_insert('value', frame=first+i, group='Dance face')
    animation = keys.animation_data
    paths = {keys.key_blocks[name].path_from_id('value') for name in MORPHS}
    for layer in animation.action.layers:
        for strip in layer.strips:
            bag = strip.channelbag(animation.action_slot)
            if bag:
                for curve in bag.fcurves:
                    if curve.data_path in paths:
                        for p in curve.keyframe_points:
                            p.interpolation = 'CONSTANT' if round(p.co.x)-first+1 in cut_indices else 'LINEAR'
    scene['Dance face capture'] = track.get('capture', 'Face Landmarker')
    scene['Source face frames'] = sum(track['observed'])
    scene['Generated blink frames'] = sum(track['generated_blink'])
    scene.frame_set(scene.frame_current)
