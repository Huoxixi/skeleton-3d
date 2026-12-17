# SPDX-License-Identifier: GPL-3.0-only
"""Exact pose normalization with one owned default float64 work array."""
import numpy as np


def normalize_pose_hwc(image, mean, std):
    """Preserve subtraction/division order and dtype without retained buffers.

    The App's ordinary HWC3 arrays and float64 channel parameters can divide
    into their already-owned subtraction result. Other dtype or broadcasting
    contracts keep the original allocation and promotion behavior.
    """
    numerator = image - mean
    if (type(image) is np.ndarray and image.ndim == 3 and image.shape[2] == 3
            and type(mean) is np.ndarray and mean.shape == (3,)
            and mean.dtype == np.float64
            and type(std) is np.ndarray and std.shape == (3,)
            and std.dtype == np.float64 and numerator.dtype == np.float64):
        return np.divide(numerator, std, out=numerator)
    return numerator / std
