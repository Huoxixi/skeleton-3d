# SPDX-License-Identifier: MIT
# Copyright (c) 2026 RGB MoCap contributors. Adapted for Skeleton 3D Studio.
from bisect import bisect_left


def frame_at_time(info, seconds):
    points = info.get('frame_times')
    if points is None:
        return round(seconds * info['fps'])
    key = bisect_left(points, seconds)
    previous = points[key - 1] if key else 0.
    following = points[key] if key < len(points) else info['duration']
    return key - 1 if key and seconds - previous < following - seconds else key
