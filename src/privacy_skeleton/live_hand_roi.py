# Copyright 2019 The MediaPipe Authors.
# Copyright 2020 The MediaPipe Authors.
# Copyright 2026 The skeleton-privacy Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Current, qualified RTMW hand points -> the existing MediaPipe landmark crop.

Geometry adapted from MediaPipe commit
4a9d08e7469d839e398feb61a9f652b1998e79b6, principally
modules/hand_landmark/calculators/hand_landmarks_to_rect_calculator.cc,
calculators/util/rect_transformation_calculator.cc, and the image/world
projection calculators. See THIRD_PARTY_NOTICES.md for the source list.

Local changes: explicit current-point eligibility, invalid geometry -> None,
pixel-square affine matrices, and NumPy output projection. No tracking/history,
neural inference, handedness assignment, or observation acceptance lives here.
The crop can extend outside the image; sample it with BORDER_REPLICATE, as the
official CPU ImageToTensor default does. Never clamp the rect before projection.
"""

import math

import numpy as np


MODEL_SIZE = 224
NORMALIZE_Z = 0.4
PARTIAL_INDICES = (0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18)
UPSTREAM_COMMIT = '4a9d08e7469d839e398feb61a9f652b1998e79b6'


def _rotation(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array(((c, -s), (s, c)), dtype=np.float64)


def _image_size(width, height):
    size = np.asarray((width, height), dtype=np.float64)
    if not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError('source width and height must be finite and positive')
    return size


def make_hand_roi(points_xy_normalized, width, height, eligibility):
    """Return official fixed-constant hand ROI geometry, or None if unsupported.

    ``eligibility`` is this source frame's 21 Boolean point flags. The twelve
    source points used by the official ROI must all be qualified; other tips
    can stay unknown. This does not qualify the downstream landmark output.

    Matrices use source pixels <-> 224x224 model pixels, without mirroring.
    Rotation is the ROI orientation: positive turns clockwise in image axes
    (x right, y down); rotating the source into the crop uses its negative.
    """
    size = _image_size(width, height)
    try:
        points = np.asarray(points_xy_normalized, dtype=np.float64)
        eligible = np.asarray(eligibility, dtype=bool)
    except (TypeError, ValueError):
        return None
    if points.ndim != 2 or points.shape[0] != 21 or points.shape[1] < 2:
        return None
    if eligible.shape != (21,) or not eligible[list(PARTIAL_INDICES)].all():
        return None
    partial = points[list(PARTIAL_INDICES), :2] * size
    if not np.isfinite(partial).all():
        return None

    # The C++ names say PIP, but its partial indices 4/6/8 actually map to
    # full-hand 5/9/13. Match executable source, not those stale names.
    wrist = partial[0]
    direction = (0.25 * partial[4] + 0.5 * partial[6] +
                 0.25 * partial[8]) - wrist
    if float(direction @ direction) <= np.finfo(np.float64).tiny:
        return None
    angle = math.pi / 2 - math.atan2(-direction[1], direction[0])
    angle = (angle + math.pi) % (2 * math.pi) - math.pi
    rot = _rotation(angle)

    axis_center = (partial.min(axis=0) + partial.max(axis=0)) / 2
    aligned = (partial - axis_center) @ rot
    lower, upper = aligned.min(axis=0), aligned.max(axis=0)
    extent = upper - lower
    if np.any(extent <= np.finfo(np.float64).tiny):
        return None
    center = axis_center + rot @ ((lower + upper) / 2)
    unexpanded_center = center.copy()
    # RectTransformation: shift using original height, then square_long,
    # then scale_x=scale_y=2.0. Do not shift using the expanded square.
    center += rot @ np.array((0.0, -0.1 * extent[1]))
    side = float(2.0 * max(extent))
    to_model_linear = MODEL_SIZE / side * rot.T
    from_model_linear = side / MODEL_SIZE * rot
    midpoint = np.full(2, MODEL_SIZE / 2.0)
    source_to_model = np.column_stack((
        to_model_linear, midpoint - to_model_linear @ center))
    model_to_source = np.column_stack((
        from_model_linear, center - from_model_linear @ midpoint))
    return {
        'source_to_model': source_to_model,
        'model_to_source': model_to_source,
        'rotation': float(angle),
        'side_pixels': side,
        'center_pixels': center,
        'source_size': size,
        'model_size': MODEL_SIZE,
        'rect': {
            'x_center': float(center[0] / size[0]),
            'y_center': float(center[1] / size[1]),
            'width': side / float(size[0]),
            'height': side / float(size[1]),
            'rotation': float(angle),
        },
        'audit': {
            'upstream_commit': UPSTREAM_COMMIT,
            'required_current_indices': list(PARTIAL_INDICES),
            'orientation_full_indices': [0, 5, 9, 13],
            'unexpanded_center_pixels': unexpanded_center.tolist(),
            'unexpanded_size_pixels': extent.tolist(),
            'shift_y': -0.1,
            'square_long': True,
            'scale_x': 2.0,
            'scale_y': 2.0,
            'border_mode': 'replicate',
            'mirrored': False,
            'history_frames': 0,
            'accepts_observation': False,
        },
    }


def hand_roi_pixel_domain(roi):
    """Whether every model sample is supported by this actual source image.

    An affine maps the sample square to a convex quadrilateral: testing its
    four extreme pixel centers covers every interior sample. Do not clamp or
    shrink a failing ROI; border replication is not new image evidence.
    """
    size=np.asarray(roi['source_size'],dtype=np.float64)
    affine=np.asarray(roi['model_to_source'],dtype=np.float64)
    last=float(roi['model_size']-1)
    corners=np.array([[0.,0.],[last,0.],[last,last],[0.,last]])
    source=corners @ affine[:,:2].T+affine[:,2]
    supported=bool(np.isfinite(source).all() and (source>=0).all() and (source<=size-1).all())
    return {'complete_real_pixel_domain':supported,'source_sample_corners':source.tolist(),
            'source_size':size.tolist(),'source_pixel_center_limits':[[0.,0.],(size-1).tolist()],
            'clamped_or_shrunk':False,'replicated_pixels_allowed':False}


def _raw_landmarks(values):
    raw = np.asarray(values, dtype=np.float64)
    if raw.size != 63:
        raise ValueError('expected exactly 21 xyz landmarks')
    raw = raw.reshape(21, 3)
    if not np.isfinite(raw).all():
        raise ValueError('model landmarks must be finite')
    return raw


def restore_hand_landmarks(raw_image_xyz, roi, width=None, height=None):
    """Project raw model output to full-source normalized xyz.

    Identity/tensor165 contains model-pixel xyz, not normalized xyz. Normalize
    x/y by 224 and z by 224*0.4 before ROI projection. A pixel-square crop has
    zero letterbox; source x/y normalize independently by source W/H. As in the
    official rectangle projection, z scales with rect width (side/source W).
    Returned z is a model-relative estimate, not metric camera depth.
    """
    raw = _raw_landmarks(raw_image_xyz)
    size = np.asarray(roi['source_size'], dtype=np.float64)
    if width is not None or height is not None:
        supplied = _image_size(width, height)
        if not np.array_equal(supplied, size):
            raise ValueError('ROI source size differs from landmark source size')
    affine = np.asarray(roi['model_to_source'], dtype=np.float64)
    result = np.empty_like(raw)
    result[:, :2] = (raw[:, :2] @ affine[:, :2].T + affine[:, 2]) / size
    result[:, 2] = (raw[:, 2] / MODEL_SIZE / NORMALIZE_Z *
                    float(roi['side_pixels']) / size[0])
    return result


def restore_hand_world(raw_world_xyz, roi):
    """Rotate model-relative metric world XY back by the ROI angle.

    Identity_3/tensor166 is already meter-scale xyz. Official world projection
    rotates XY by +ROI angle, preserves z, and adds no source/ROI translation
    or crop-size scale. It does not establish a camera-space wrist position.
    """
    result = _raw_landmarks(raw_world_xyz).copy()
    result[:, :2] = result[:, :2] @ _rotation(float(roi['rotation'])).T
    return result
