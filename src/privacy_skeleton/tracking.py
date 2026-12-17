# SPDX-License-Identifier: GPL-3.0-only
"""Bounded online association baseline; session IDs are not real identities."""
import numpy as np
from .tracking_math import assignment, overlap


class OnlineTracks:
    def __init__(self, max_gap=1.0, max_tracks=64):
        self.max_gap, self.max_tracks = max_gap, max_tracks
        self.tracks, self.next_id, self.last_time = {}, 1, None

    def update(self, observations, timestamp):
        if not np.isfinite(timestamp) or (self.last_time is not None and timestamp <= self.last_time):
            raise ValueError('Timestamps must increase')
        self.last_time = timestamp
        self.tracks = {k: v for k, v in self.tracks.items() if timestamp-v['time'] <= self.max_gap}
        if len(observations) > self.max_tracks:
            raise ValueError('Observation capacity exceeded')
        ids = list(self.tracks)
        cost = np.full((len(ids), len(observations)+len(ids)), .8)
        for i, identity in enumerate(ids):
            for j, row in enumerate(observations):
                cost[i, j] = 1-overlap(np.asarray(self.tracks[identity]['box']), np.asarray(row['box']))
        matched = {j: ids[i] for i, j in assignment(cost)
                   if j < len(observations) and cost[i, j] < .8}
        result = []
        for j, row in enumerate(observations):
            identity = matched.get(j)
            if identity is None:
                identity, self.next_id = self.next_id, self.next_id+1
            self.tracks[identity] = {'box': list(row['box']), 'time': timestamp}
            result.append({**row, 'track_id': identity})
        # Keep current observations first, then the freshest dormant tracks.
        active = {r['track_id'] for r in result}
        retained = sorted(self.tracks, key=lambda k: (k in active, self.tracks[k]['time']), reverse=True)
        self.tracks = {k: self.tracks[k] for k in retained[:self.max_tracks]}
        return result


class RecordedPoseTracks(OnlineTracks):
    """Associate recorded dancers after removing overlapping observations of the same pose."""

    @staticmethod
    def _same_pose(a, b):
        if not a.get('observed') or not b.get('observed') or overlap(np.asarray(a['box']), np.asarray(b['box'])) < .45:
            return False
        x, y = (np.asarray(row.get('kpts_xy', ()), float) for row in (a,b))
        if x.shape != (17,2) or y.shape != x.shape:
            return False
        flags = [np.asarray(row.get('joint_eligibility', ()), bool) for row in (a,b)]
        if any(f.shape != (17,) for f in flags):
            return False
        shared = flags[0] & flags[1] & np.isfinite(x).all(1) & np.isfinite(y).all(1)
        torso = [5,6,11,12]
        if not shared[torso].all() or shared[7:11].sum() < 2 or shared[13:].sum() < 2:
            return False
        lengths = [np.linalg.norm(p[[5,6]] - p[[11,12]], axis=1).mean() for p in (x,y)]
        distance = np.linalg.norm(x[shared] - y[shared], axis=1)
        scale = min(lengths)
        return (scale > 0 and np.median(distance) < .045*scale
                and np.quantile(distance,.9) < .10*scale and distance.max() < .18*scale)

    def update(self, observations, timestamp):
        if 1 < len(observations) <= self.max_tracks:
            # Prefer the more complete skeleton, using detector order to break ties.
            order = sorted(range(len(observations)), key=lambda i:
                           -sum(observations[i].get('joint_eligibility', ())))
            kept = []
            for i in order:
                if not any(self._same_pose(observations[i],observations[j]) for j in kept):
                    kept.append(i)
            observations = [observations[i] for i in sorted(kept)]
        return super().update(observations, timestamp)
