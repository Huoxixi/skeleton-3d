# SPDX-License-Identifier: GPL-3.0-only
"""Remove isolated reversals in a baked garment relative to its moving waistband."""
import numpy as np


def stabilize_cloth(vertices, centers, fps, units):
    # Each vertex remains paired with itself through the baked cache.
    relative = np.asarray(vertices)-np.asarray(centers)[:,None,:]
    stride = max(1,round(fps/30))
    errors = np.zeros(len(relative))
    for i in range(stride,len(relative)-stride):
        delta = relative[i]-(relative[i-stride]+relative[i+stride])*.5
        errors[i] = np.median(np.linalg.norm(delta,axis=1))
    outliers = np.flatnonzero(errors>.020*units)
    if not len(outliers):
        return np.asarray(vertices), errors
    # Predict only the high-frequency residual of the local motion. Ease the
    # correction into both sides of each spike at native presentation times.
    distance = np.abs(np.arange(len(vertices))[:,None]-outliers).min(1)
    strength = np.clip(1-distance/(.09*fps),0,1)
    strength = strength**2*(3-2*strength)
    result=np.asarray(vertices).copy()
    for k in np.flatnonzero(strength>0):
        idx=np.arange(max(0,k-round(.18*fps)),min(len(vertices),k+round(.18*fps)+1))
        dt=idx-k
        w=np.exp(-.5*(dt/(.071*fps))**2)/(1+(errors[idx]/(.017*units))**2)
        model=np.stack([np.ones(len(dt)),dt,dt**2],axis=1)
        weights=np.linalg.pinv(model*np.sqrt(w[:,None]))[0]*np.sqrt(w)
        predicted=np.tensordot(weights,relative[idx],axes=(0,0))
        result[k] += strength[k]*(predicted-relative[k])
    return result, errors
