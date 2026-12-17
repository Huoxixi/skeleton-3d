# SPDX-License-Identifier: GPL-3.0-only
"""Conservative, current-frame display gates. These do not correct observations.

Optional screening for the native backend. Thresholds are unvalidated display heuristics;
missing/contradictory joints stay unknown, with no history or pose freezing.
"""
from copy import deepcopy
import numpy as np
from .hands import HAND_EDGES, qualified_hand
from .feet import qualified_foot


VERSION = 'current-geometry-v1'
HAND_SHORT_EDGE_SUPPORT_VERSION = 'current-hand-short-edge-support-v4'
BODY_BOX_PADDING = .25


def guard_live_geometry(rows, shape, *, hand_short_edge_support=False):
    if type(hand_short_edge_support) is not bool:
        raise ValueError('Hand short-edge support must be an explicit boolean')
    h, w = shape[:2]
    result = deepcopy(rows)
    rejected = {'body': 0, 'hands': 0, 'feet': 0}
    for row in result:
        xy = np.asarray(row['kpts_xy'], float) * [w, h]
        score = np.asarray(row['kpts_score'], float)
        valid = (np.isfinite(xy).all(axis=1) & np.isfinite(score) & (score >= .5)
                 & (xy > 0).all(axis=1) & (xy < [w, h]).all(axis=1))
        valid &= np.asarray(row.get('joint_eligibility', [True]*17), bool)
        before = valid.copy()
        box = np.asarray(row['box'], float)
        size = box[2:] - box[:2]
        if not np.isfinite(box).all() or (size <= 0).any():
            valid[:] = False
        else:
            # RTMPose pads its crop; allow that margin, never clip a point
            # to the box and pretend that clipping was an observation.
            valid &= ((xy >= box[:2] - BODY_BOX_PADDING*size).all(axis=1)
                      & (xy <= box[2:] + BODY_BOX_PADDING*size).all(axis=1))
        shoulder = np.linalg.norm(xy[5]-xy[6]) if valid[5] and valid[6] else 0.
        scale = shoulder if shoulder >= 8 else 0.
        if scale:
            for parent, child in ((5,7),(7,9),(6,8),(8,10),
                                  (11,13),(13,15),(12,14),(14,16)):
                if valid[parent] and valid[child] and np.linalg.norm(xy[parent]-xy[child]) > 3*scale:
                    valid[child] = False
        rejected['body'] += int((before & ~valid).sum())
        row['joint_eligibility'] = valid.tolist()

        for group, sides in (('hands', (('left',9),('right',10))),
                             ('feet', (('left',15),('right',16)))):
            for side, anchor in sides:
                part = row.get(group, {}).get(side)
                geometry = (qualified_hand(part,w,h) if group == 'hands'
                            else qualified_foot(part,w,h))
                if geometry is None:
                    continue
                pixels, flags = geometry
                original = flags.copy()
                # Without a current body wrist/ankle, detached extremities
                # cannot be assigned safely to this person's limb.
                if not valid[anchor] or not flags[0]:
                    flags[:] = False
                elif scale:
                    if np.linalg.norm(pixels[0]-xy[anchor]) > .4*scale:
                        flags[:] = False
                    else:
                        flags &= np.linalg.norm(pixels-xy[anchor],axis=1) <= .9*scale
                if group == 'hands' and flags[0]:
                    lengths = [np.linalg.norm(pixels[a]-pixels[b])
                               for a,b in HAND_EDGES if flags[a] and flags[b]]
                    positive = [length for length in lengths if length > 0]
                    if positive:
                        # A remote fingertip must not make a line across
                        # the frame. Median limits one outlier's influence.
                        limit = max(8., 4*float(np.median(positive)))
                        short_supported = np.zeros(len(flags),dtype=bool)
                        if hand_short_edge_support:
                            for a,b in HAND_EDGES:
                                if flags[a] and flags[b] and np.linalg.norm(pixels[a]-pixels[b]) <= limit:
                                    short_supported[[a,b]] = True
                        rejected_nodes = set()
                        for a,b in HAND_EDGES:
                            if flags[a] and flags[b] and np.linalg.norm(pixels[a]-pixels[b]) > limit:
                                # Use distance to the observed wrist to
                                # reject the remote end, preserving the root.
                                remote = (a if np.linalg.norm(pixels[a]-pixels[0]) >
                                          np.linalg.norm(pixels[b]-pixels[0]) else b)
                                if not hand_short_edge_support or not short_supported[remote]:
                                    rejected_nodes.add(remote)
                        for index in rejected_nodes:
                            flags[index] = False
                rejected[group] += int((original & ~flags).sum())
                part['joint_eligibility'] = flags.tolist()
    return result, rejected
