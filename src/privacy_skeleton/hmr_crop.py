# SPDX-License-Identifier: Apache-2.0
# Adapted 2026-12-17 from Naturalpad-studio/InstantHMR 6b187ea.
# Mohamed Adjel, Kahina Chalabi and Vincent Bonnet.
# Fixed 288-square CPU preprocessing for one BGR frame, no fit or training code.
import math

import cv2
import numpy as np


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CROP_EXPAND = 1.2


def prepare_input(bgr, box, focal):
    image_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    bbox = np.asarray(box, dtype=np.float32)
    h, w = image_rgb.shape[:2]
    x1, y1, x2, y2 = bbox.astype(np.float64)
    cx, cy, size = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1)
    cliff = [math.atan((cx - w / 2) / focal), math.atan((cy - h / 2) / focal), size / focal]
    side = size * CROP_EXPAND
    ix1, iy1 = math.floor(cx - side / 2), math.floor(cy - side / 2)
    ix2, iy2 = math.ceil(cx - side / 2 + side), math.ceil(cy - side / 2 + side)
    s = 288
    sx, sy = (ix2 - ix1) / s, (iy2 - iy1) / s
    m = np.array([[sx, 0, ix1 + 0.5 * sx - 0.5], [0, sy, iy1 + 0.5 * sy - 0.5]], np.float64)
    crop = cv2.warpAffine(image_rgb, m, (s, s), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    return _normalise(crop), np.asarray(cliff,np.float32)


def _normalise(crop: np.ndarray) -> np.ndarray:
    """uint8 HWC -> ImageNet-normalised float32 CHW, the network graphs' input."""
    return np.ascontiguousarray(((crop.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1))
