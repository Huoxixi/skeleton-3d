# SPDX-License-Identifier: GPL-3.0-only
"""Straight-alpha graphics compositing, independent of source-person coverage."""
import numpy as np


def composite_avatar(background_bgr, avatar_bgra):
    if (background_bgr.dtype != np.uint8 or avatar_bgra.dtype != np.uint8 or
        background_bgr.ndim != 3 or background_bgr.shape[2] != 3 or
        avatar_bgra.shape != (*background_bgr.shape[:2], 4)):
        raise ValueError('invalid_avatar_composite')
    alpha=avatar_bgra[:,:,3:4].astype(np.float32)/255
    result=np.rint(avatar_bgra[:,:,:3].astype(np.float32)*alpha+
                   background_bgr.astype(np.float32)*(1-alpha)).astype(np.uint8)
    result[avatar_bgra[:,:,3]==0]=background_bgr[avatar_bgra[:,:,3]==0]
    return result
