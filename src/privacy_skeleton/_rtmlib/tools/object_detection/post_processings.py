# SPDX-License-Identifier: Apache-2.0
"""Read already suppressed human detections in the original crop coordinates."""
import numpy as np


def people(batch, threshold):
    if batch.ndim != 3 or batch.shape[0] != 1 or batch.shape[2] != 5:
        raise ValueError("Expected a single batch of XYXY and person score")
    rows = batch[0]
    positive_area = np.all(rows[:, 2:4] > rows[:, :2], axis=1)
    return rows[positive_area & np.isfinite(rows).all(axis=1) & (rows[:, 4] > threshold), :4]
