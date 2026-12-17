# SPDX-License-Identifier: GPL-3.0-only
"""Real-frame windows for fixed-length research models; no padding or mixing."""
import numpy as np


def windows_and_owners(length,window=27):
    if length<0 or window<1:raise ValueError('invalid_window_length')
    owners=np.full(length,-1,dtype=np.int64)
    if length<window:return [],owners
    starts=list(range(0,length-window+1,window))
    if starts[-1]!=length-window:starts.append(length-window)
    for i in range(length):
        candidates=[j for j,start in enumerate(starts) if start<=i<start+window]
        owners[i]=min(candidates,key=lambda j:abs(starts[j]+(window-1)/2-i))
    return starts,owners


def normalize_width(xy,support,width,height):
    points=np.asarray(xy,dtype=float);support=np.asarray(support,dtype=bool)
    if points.ndim!=3 or points.shape[1:]!=(17,2) or support.shape!=points.shape[:2]:raise ValueError('invalid_h36m_input')
    if min(width,height)<=0:raise ValueError('invalid_image_size')
    normalized=points/float(width)*2-np.array([1.,float(height)/width])
    normalized[~support]=0.
    return np.concatenate([normalized,support[:,:,None].astype(float)],axis=2).astype(np.float32)
