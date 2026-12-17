# SPDX-License-Identifier: GPL-3.0-only
"""Match decoded pictures to neighbouring native renders and check presentation times."""
import argparse
from pathlib import Path
import json

import cv2
import numpy as np


def signature(image):
    small = cv2.resize(image, (162, 288), interpolation=cv2.INTER_AREA)
    # Exclude the credit and remove low-frequency colour differences from H.264.
    gray = cv2.cvtColor(small[:-18], cv2.COLOR_BGR2GRAY).astype(np.float32)
    return gray - cv2.GaussianBlur(gray, (0, 0), 1.5)


def match_frames(movie, reference, fps):
    reader = cv2.VideoCapture(str(movie))
    if not reader.isOpened():
        raise ValueError(f'Cannot decode {movie}')
    recent = {}
    matches, distances, timestamps = [], [], []
    try:
        for index in range(len(reference)):
            ok, image = reader.read()
            if not ok:
                raise ValueError(f'Video ended before frame {index}')
            timestamps.append(reader.get(cv2.CAP_PROP_POS_MSEC))
            actual = signature(image)
            nearby = range(max(0, index-2), min(len(reference), index+3))
            for j in nearby:
                if j not in recent:
                    pic = cv2.imread(str(reference[j]))
                    if pic is None:
                        raise FileNotFoundError(reference[j])
                    recent[j] = signature(pic)
            errors = {j: float(np.abs(actual-recent[j]).mean()) for j in nearby}
            # A deliberately held final exposure has two equivalent references.
            best = min(errors, key=lambda j: (errors[j], abs(index-j)))
            matches.append(best)
            distances.append([errors[index], errors[best]])
            recent.pop(index-2, None)
        if reader.read()[0]:
            raise ValueError('Unexpected trailing picture')
    finally:
        reader.release()
    matches = np.asarray(matches)
    steps = np.diff(matches)
    return dict(frames=len(matches), fps=fps,
                max_pts_error_ms=float(np.max(np.abs(np.asarray(timestamps)-np.arange(len(matches))*1000/fps))),
                repeats=int(np.sum(steps==0)), omissions=int(len(matches)-len(set(matches))),
                wrong_picture_slots=int(np.sum(matches!=np.arange(len(matches)))),
                repeats_at=np.flatnonzero(steps==0).tolist(), best_indices=matches.tolist(),
                reference_match_mean_abs_error_p95=float(np.percentile(np.asarray(distances)[:, 1],95)))


def render_sequence(native, half=None, ground=None, opening=None):
    whole = sorted(native.glob('f*.jpg'), key=lambda f: int(f.stem[1:]))
    if not whole:
        raise ValueError('Missing native renders')
    first = int(whole[0].stem[1:])
    if any(f.stem[1:] != f'{first+i:04d}' for i, f in enumerate(whole)):
        raise ValueError('Gap in native frame numbers')
    if half is None:
        if ground or opening:
            raise ValueError('Subframe replacements require a half-frame render')
        return whole
    overrides = {}
    last = 2*(first+len(whole)-1)
    for folder, prefix in ((ground, False), (opening, True)):
        if folder is None:
            continue
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        frames = {int(f.stem[1:]): f for f in folder.glob('f*.jpg')}
        if any(not 2*first <= t < last for t in frames):
            raise ValueError(f'Render outside the source timeline in {folder}')
        if prefix and (not frames or sorted(frames) != list(range(2*first, max(frames)+1))):
            raise ValueError('Opening replacements must run contiguously from the start')
        if not prefix and any(t%2==0 for t in frames):
            raise ValueError('Ground corrections must be half frames')
        overrides.update(frames)
    result = []
    for i, image in enumerate(whole):
        t = 2*(first+i)
        between = half / f'f{t+1:04d}.jpg' if i+1<len(whole) else image
        result.extend([overrides.get(t, image), overrides.get(t+1, between)])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('movie', type=Path)
    parser.add_argument('--native', type=Path, required=True)
    parser.add_argument('--half', type=Path)
    parser.add_argument('--ground', type=Path)
    parser.add_argument('--opening', type=Path)
    parser.add_argument('--fps', type=float, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    audit = match_frames(args.movie, render_sequence(args.native, args.half, args.ground, args.opening), args.fps)
    with args.output.open('x', encoding='utf8') as stream:
        json.dump(audit, stream)
    print({k: v for k,v in audit.items() if not isinstance(v,list)}, flush=True)
