# SPDX-License-Identifier: Apache-2.0
# Modified 2026-12-17: retain 2D SimCC only.
from typing import Tuple

import numpy as np


def _combine_axis_scores(max_val_x: np.ndarray, max_val_y: np.ndarray,
                         method: str) -> np.ndarray:
    """Combine the per-axis SimCC max-response values into a single
    per-keypoint confidence score.

    NOTE: `get_simcc_maximum` (2D) and `get_simcc_maximum3d` historically
    used two different, silently-diverging formulas here ('mean' vs 'min'
    respectively). This helper makes that divergence explicit and
    documented in a single place, while preserving the exact numerical
    behavior each call site already had, to avoid silently changing the
    output (and therefore `kpt_thr`-based filtering behavior) of existing
    2D/3D models. Maintainers with ground-truth knowledge of the intended
    scoring semantics for RTMW3D should revisit whether these should
    actually be unified.

    Args:
        max_val_x (np.ndarray): Max SimCC response along the x axis.
        max_val_y (np.ndarray): Max SimCC response along the y axis.
        method (str): Either 'mean' or 'min'.

    Returns:
        np.ndarray: Combined confidence score.
    """
    if method == 'mean':
        return 0.5 * (max_val_x + max_val_y)
    elif method == 'min':
        return np.minimum(max_val_x, max_val_y)
    else:
        raise ValueError(f"method must be 'mean' or 'min': {method!r}")


def get_simcc_maximum(simcc_x: np.ndarray,
                      simcc_y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Get maximum response location and value from simcc representations.

    Note:
        instance number: N
        num_keypoints: K
        heatmap height: H
        heatmap width: W

    Args:
        simcc_x (np.ndarray): x-axis SimCC in shape (K, Wx) or (N, K, Wx)
        simcc_y (np.ndarray): y-axis SimCC in shape (K, Wy) or (N, K, Wy)

    Returns:
        tuple:
        - locs (np.ndarray): locations of maximum heatmap responses in shape
            (K, 2) or (N, K, 2)
        - vals (np.ndarray): values of maximum heatmap responses in shape
            (K,) or (N, K)
    """
    N, K, Wx = simcc_x.shape
    simcc_x = simcc_x.reshape(N * K, -1)
    simcc_y = simcc_y.reshape(N * K, -1)

    # get maximum value locations
    x_locs = np.argmax(simcc_x, axis=1)
    y_locs = np.argmax(simcc_y, axis=1)
    locs = np.stack((x_locs, y_locs), axis=-1).astype(np.float32)
    max_val_x = np.amax(simcc_x, axis=1)
    max_val_y = np.amax(simcc_y, axis=1)

    # combine the per-axis max responses into a single confidence score
    vals = _combine_axis_scores(max_val_x, max_val_y, method='mean')
    locs[vals <= 0.] = -1

    # reshape
    locs = locs.reshape(N, K, 2)
    vals = vals.reshape(N, K)

    return locs, vals
