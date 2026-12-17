# SPDX-License-Identifier: GPL-3.0-only
"""Compare each detected wrist with the local motion of the original image."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from privacy_skeleton.body_capture import fit_observation


def local_steps(before, after, points, radius):
    finite = np.isfinite(points).all(axis=1)
    steps = np.full_like(points, np.nan)
    if not finite.any():
        return steps
    offsets = np.array([(x,y) for x in (-1,0,1) for y in (-1,0,1)], np.float32)
    patches = (points[finite,None,:]+radius*offsets).reshape(-1,1,2).astype(np.float32)
    options = dict(winSize=(19,19), maxLevel=3)
    forward, ok, error = cv2.calcOpticalFlowPyrLK(before,after,patches,None,**options)
    back, kept, _ = cv2.calcOpticalFlowPyrLK(after,before,forward,None,**options)
    valid = (ok[:,0]!=0) & (kept[:,0]!=0) & (error[:,0]<32)
    valid &= np.linalg.norm(back-patches,axis=2)[:,0] < 1.8
    vectors = (forward-patches).reshape(-1,9,2)
    for j, selected, samples in zip(np.flatnonzero(finite),valid.reshape(-1,9),vectors):
        if selected.sum() >= 4:
            steps[j] = np.median(samples[selected],axis=0)
    return steps


def measure(source, rows):
    points = np.full((len(rows),17,2), np.nan)
    scores = np.zeros((len(rows),17))
    owners = np.full(len(rows),-1)
    for i,(person,_) in enumerate(rows):
        if person:
            points[i] = np.asarray(person['kpts_xy'][:17])*[640,480]
            scores[i] = np.asarray(person['kpts_score'][:17])*person['joint_eligibility'][:17]
            owners[i] = person['track_id']
    steps = np.full_like(points,np.nan)
    cap = cv2.VideoCapture(str(source))
    try:
        for i in range(len(rows)):
            ok,image = cap.read()
            if not ok:
                raise ValueError(f'Missing source image {i}')
            fitted,_ = fit_observation(image)
            gray = cv2.cvtColor(fitted,cv2.COLOR_BGR2GRAY)
            if i and owners[i]>=0 and owners[i]==owners[i-1]:
                size = np.linalg.norm(points[i-1,5:7].mean(0)-points[i-1,11:13].mean(0))
                steps[i] = local_steps(previous,gray,points[i-1],max(2.,size*.036))
            previous = gray
    finally:
        cap.release()
    return dict(xy=points, scores=scores, step=steps, owners=owners)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('observations',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    cv2.setNumThreads(2)
    data=json.loads(args.observations.read_bytes())
    tracks = measure(args.source, data['rows'])
    with args.output.open('xb') as output:
        np.savez_compressed(output, **tracks)
