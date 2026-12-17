# SPDX-License-Identifier: GPL-3.0-only
"""Recheck incomplete limbs across independent crops and rotations."""
from itertools import groupby

import cv2
import numpy as np


def overlap(a, b):
    a, b = np.asarray(a), np.asarray(b)
    inter = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    return inter / max(1., np.prod(a[2:]-a[:2]) + np.prod(b[2:]-b[:2]) - inter)


def follows_box(a, b):
    a, b = np.asarray(a), np.asarray(b)
    iou = overlap(a,b)
    h = min(a[3]-a[1],b[3]-b[1])
    # Outstretched arms can double the width while the torso stays in place.
    return iou >= .52 or (iou >= .26 and h > 0 and abs((a[3]-a[1])-(b[3]-b[1])) < .15*h
                            and np.linalg.norm((a[:2]+a[2:]-b[:2]-b[2:])/2) < .115*h)


def candidates(poses, rows, cuts):
    result = {}
    for missing, indices in groupby(range(len(poses)), lambda i: poses[i] is None):
        gap = list(indices)
        if not missing:
            continue
        left, right = gap[0]-1, gap[-1]+1
        anchors = [i for i in (left, right) if 0 <= i < len(rows)]
        if not anchors or len({rows[i][0]['track_id'] for i in anchors}) != 1:
            continue
        owner = rows[anchors[0]][0]['track_id']
        for anchor in anchors:
            order = gap if anchor == left else reversed(gap)
            previous = anchor
            box = rows[anchor][0]['box']
            for i in order:
                subject, proposals = rows[i]
                if max(i, previous) in cuts or len(proposals) != 1:
                    break
                p = proposals[0]
                if (p['track_id'] != owner or not follows_box(box, p['box']) or
                        (subject and subject['track_id'] != owner)):
                    break
                result[i] = p
                previous, box = i, p['box']
    return result


def checked_limb_chains(pipeline, fitted, raw, subject):
    flags=subject['joint_eligibility']
    limbs=((5,7,9),(6,8,10),(11,13,15),(12,14,16))
    partial=[chain for chain in limbs if flags[chain[0]] and not all(flags[i] for i in chain)
             and all(raw['joint_eligibility'][i] for i in chain)]
    if not partial: return []
    box=np.asarray(raw['box'])
    lo,hi=box[:2],box[2:]
    size=hi-lo
    new_box=np.r_[np.maximum(0,lo-.09*size),np.minimum([639,479],hi+.09*size)]
    other=pipeline.pose_people(fitted,[{**raw,'box':new_box}])[0]
    xy=np.asarray(raw['kpts_xy'])*[640,480]
    alt=np.asarray(other['kpts_xy'])*[640,480]
    scale=np.linalg.norm(size)
    restored=[]
    for chain in partial:
        ids=list(chain)
        lengths=np.linalg.norm(np.diff(xy[ids],axis=0),axis=1)
        if (all(other['joint_eligibility'][i] and min(raw['kpts_score'][i],other['kpts_score'][i])>=1. for i in ids)
                and np.max(np.linalg.norm(xy[ids]-alt[ids],axis=1))<.045*scale
                and min(lengths)>.055*scale and max(lengths)<.45*scale):
            for i in ids:
                if not flags[i]:
                    flags[i]=True
                    restored.append(i)
    return restored


def recover_rotated_legs(pipeline, image, proposal, subject):
    """Re-estimate overlapping or incomplete legs in independent image orientations."""
    legs=[11,12,13,14,15,16]
    size=np.array(image.shape[1::-1])
    original=np.asarray(subject['kpts_xy'])*size
    box=np.asarray(proposal['box'])
    extent=np.linalg.norm(box[2:]-box[:2])
    if all(subject['joint_eligibility'][k] for k in legs) and np.linalg.norm(original[15]-original[16])>.06*extent:
        return []
    center=(box[:2]+box[2:])/2
    corners=np.array([[box[0],box[1]],[box[2],box[1]],box[2:],[box[0],box[3]]])
    views=[]
    for degrees in (-25,25,55):
        matrix=cv2.getRotationMatrix2D(tuple(center),degrees,1.)
        matrix[:,2]+=np.array([320,320])-center
        rotated=cv2.warpAffine(image,matrix,(640,640))
        points=corners@matrix[:,:2].T+matrix[:,2]
        crop=np.r_[points.min(axis=0),points.max(axis=0)]
        person=pipeline.pose_people(rotated,[{**proposal,'box':crop,'observed':True}])[0]
        if not all(person['joint_eligibility'][k] and person['kpts_score'][k]>=1. for k in legs):continue
        inverse=cv2.invertAffineTransform(matrix)
        xy=(np.asarray(person['kpts_xy'])*640)@inverse[:,:2].T+inverse[:,2]
        if np.max(np.linalg.norm(xy[[5,6,11,12]]-original[[5,6,11,12]],axis=1))>.11*extent:continue
        views.append(xy)
    if len(views)<2:return []
    pairs=[(np.max(np.linalg.norm(a[legs]-b[legs],axis=1)),a,b) for j,a in enumerate(views) for b in views[j+1:]]
    distance,a,b=min(pairs,key=lambda item:item[0])
    if distance>.035*extent:return []
    estimate=(a+b)/2
    lengths=np.linalg.norm(estimate[[13,14,15,16]]-estimate[[11,12,13,14]],axis=1)
    if min(lengths)<.065*extent or max(lengths)>.43*extent or np.linalg.norm(estimate[15]-estimate[16])<.10*extent:return []
    for k in legs:
        subject['kpts_xy'][k]=(estimate[k]/size).tolist()
        subject['joint_eligibility'][k]=True
    return legs
