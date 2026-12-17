# SPDX-License-Identifier: GPL-3.0-only
"""Source-timed expression and eyelid tracks for the local Blender dance presets."""
import hashlib
from pathlib import Path
import zipfile

import cv2
import numpy as np




CHANNELS = ('blink', 'open', 'smile', 'round', 'brow_up', 'brow_down')
MODEL = Path('face_landmarker.task')
MODEL_SHA = '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'
POINT_INDICES = [33, 159, 133, 145, 263, 386, 362, 374, 70, 105, 107, 300, 334, 336, 1, 61, 13, 291, 14]
# SUBSET only: Copyright 2023 The MediaPipe Authors. Apache-2.0.
# Adapted from FaceBlendshapesGraph into a Python index list for LiteRT.
# See THIRD_PARTY_NOTICES.md and licenses/Apache-2.0.txt.
SUBSET = [
    0,1,4,5,6,7,8,10,13,14,17,21,33,37,39,40,46,52,53,54,55,58,61,63,65,66,67,70,78,80,
    81,82,84,87,88,91,93,95,103,105,107,109,127,132,133,136,144,145,146,148,149,150,152,
    153,154,155,157,158,159,160,161,162,163,168,172,173,176,178,181,185,191,195,197,234,246,
    249,251,263,267,269,270,276,282,283,284,285,288,291,293,295,296,297,300,308,310,311,312,
    314,317,318,321,323,324,332,334,336,338,356,361,362,365,373,374,375,377,378,379,380,381,
    382,384,385,386,387,388,389,390,397,398,400,402,405,409,415,454,466,468,469,470,471,472,
    473,474,475,476,477]


class FaceModels:
    def __init__(self, model_path=MODEL):
        from ai_edge_litert.interpreter import Interpreter
        with Path(model_path).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != MODEL_SHA:
                raise ValueError('Local Face Landmarker model checksum mismatch')
            with zipfile.ZipFile(stream) as archive:
                self.mesh, self.expression = [
                    Interpreter(model_content=archive.read(name + '.tflite'), num_threads=2)
                    for name in ('face_landmarks_detector', 'face_blendshapes')]
        for model in (self.mesh, self.expression):
            model.allocate_tensors()
        self.image = self.mesh.get_input_details()[0]['index']
        self.points, self.presence, _ = [t['index'] for t in self.mesh.get_output_details()]
        self.landmarks = self.expression.get_input_details()[0]['index']
        self.scores = self.expression.get_output_details()[0]['index']

    def observe(self, image, subject, crop, *, landmark_xy=None):
        if not subject or not subject.get('observed', True) or not all(subject['joint_eligibility'][:3]):
            return None
        h, w = image.shape[:2]
        nose, left, right = (np.asarray(subject['kpts_xy'][:3]) * [640,480] - crop[:2]) * [w,h] / crop[2:]
        across = left - right
        eyes = np.linalg.norm(across)
        if not np.isfinite([*nose,*across,eyes]).all() or eyes < 16 or across[0] < .55 * eyes:
            return None
        axis = across / eyes
        down = np.array([-axis[1], axis[0]])
        center = .5 * (left + right) + .28 * eyes * down
        scale = 256 / (4.4 * eyes)
        mat = np.column_stack((np.stack((axis, down)) * scale, [0., 0.]))
        mat[:, 2] = 128 - mat[:, :2] @ center
        rgb = cv2.warpAffine(image, mat, (256,256))[:, :, ::-1]
        self.mesh.set_tensor(self.image, np.ascontiguousarray(rgb[None], dtype=np.float32) / 255.)
        self.mesh.invoke()
        if self.mesh.get_tensor(self.presence).item() < 1.4:  # face-presence logit
            return None
        xy = self.mesh.get_tensor(self.points).reshape(478,3)[:, :2]
        inv = cv2.invertAffineTransform(mat)
        xy = xy @ inv[:, :2].T + inv[:, 2]
        # Check the predicted nose and both orbital centers against this dancer.
        anchors = np.array([xy[1], xy[[263,362]].mean(0), xy[[33,133]].mean(0)])
        if (not np.isfinite(xy).all() or
                np.linalg.norm(anchors - [nose,left,right], axis=1).max() > .53 * eyes or
                np.any(xy.min(0) < 0) or np.any(xy.max(0) >= [w,h])):
            return None
        self.expression.set_tensor(self.landmarks, xy[None, SUBSET].astype(np.float32))
        self.expression.invoke()
        s = self.expression.get_tensor(self.scores)
        def aperture(top, bottom, corner, other):
            return np.linalg.norm(xy[top] - xy[bottom]) / max(1., np.linalg.norm(xy[corner] - xy[other]))

        # The native eyelid morph is bilateral. An open eye vetoes full closure.
        widest = max(aperture(386,374,362,263), aperture(159,145,33,133))
        lid = np.clip((.265 - widest) / .175, 0., 1.)
        blink = min(lid, np.clip((min(s[9], s[10]) - .10) / .42, 0., 1.))
        gap = np.clip((aperture(13,14,78,308) - .05) / .60, 0., 1.)
        jaw = .75 * gap + .25 * s[25]
        scores = np.array([blink, jaw, np.mean(s[[44,45]]), max(s[32],s[38]),
                           max(s[3], np.mean(s[[4,5]])), np.mean(s[[1,2]])])
        if not np.isfinite(scores).all():
            return None
        if landmark_xy is not None:
            landmark_xy[:] = xy / [w, h]
        return np.clip(scores, 0, 1)


def observe_video(source, rows, info, cancelled, *, landmarks=None):
    model = FaceModels(info.get('face_model', MODEL))
    cap = cv2.VideoCapture(str(source))
    raw = np.full((len(rows), len(CHANNELS)), np.nan)
    xy = np.empty((478, 2)) if landmarks is not None else None
    try:
        size = np.array([cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)])
        if min(size) <= 0:
            raise ValueError('Cannot decode dance video for facial capture')
        fit = np.array([640, 480])
        fitted = np.maximum(1, np.rint(size * min(fit / size)).astype(int))
        crop = np.asarray(info.get('crop', [*((fit - fitted) // 2), *fitted]))
        for i, (subject, _) in enumerate(rows):
            if cancelled():
                return None
            ok, image = cap.read()
            if not ok:
                raise ValueError(f'Missing source image for facial capture at frame {i}')
            value = model.observe(image, subject, crop, landmark_xy=xy)
            if value is not None:
                raw[i] = value
                if landmarks is not None:
                    landmarks['frames'][i] = xy[landmarks['indices']].round(6).tolist()
    finally:
        cap.release()
    return raw


def measured_eyelids(scores, direct, fps):
    """Fit a single close/hold/reopen to each supported bilateral closure."""
    result = np.zeros_like(scores)
    support = scores > .12
    relaxed = np.flatnonzero(scores < .40)
    edge = max(1, round(.055 * fps))
    for stretch in np.split(relaxed, np.flatnonzero(np.diff(relaxed) > 1) + 1):
        if len(stretch) >= max(2, round(.15 * fps)):
            support[stretch[edge:-edge]] = False
    active = np.flatnonzero(support)
    if not len(active):
        return result
    for run in np.split(active, np.flatnonzero(np.diff(active) > 1) + 1):
        lids = scores[run]
        peak = int(np.argmax(lids))
        confirmed = lids[peak] >= .80 and (fps <= 12 or np.count_nonzero((lids >= .28) & direct[run]) >= 2)
        if not confirmed:
            # Smiling, a small eye in a wide shot and one noisy estimate can
            # all produce intermediate scores. Keep a sustained narrowing.
            if len(run) >= max(2, round(.12 * fps)):
                radius = max(1, round(.065 * fps))
                kernel = np.bartlett(2 * radius + 3)[1:-1]
                smooth = np.convolve(np.pad(lids, radius), kernel / kernel.sum(), 'valid')
                result[run] = .38 * np.clip((smooth - .18) / .60, 0., 1.)
            continue
        high = np.flatnonzero(lids >= max(.55, .60 * lids[peak]))
        first, last = high[0], high[-1]
        sustained = (last - first) / fps >= .14
        if not sustained:
            first = last = peak
        result[run[:first]] = np.maximum.accumulate(lids[:first])
        result[run[first:last+1]] = lids[peak]
        result[run[last+1:]] = np.minimum.accumulate(lids[last+1:])
        if sustained:
            # Ease the edges of a held expression. At a shot/observation
            # boundary the first or last observed state is already in progress.
            radius = max(1, round(.055 * fps))
            kernel = np.bartlett(2 * radius + 3)[1:-1]
            left = result[run[0]] if run[0] == 0 else 0.
            right = result[run[-1]] if run[-1] == len(scores)-1 else 0.
            padded = np.pad(result[run], radius, constant_values=(left, right))
            result[run] = np.convolve(padded, kernel / kernel.sum(), 'valid')
    return result


def face_animation(raw, owners, cuts, fps):
    """Join short losses within a shot. Longer unreadable intervals can blink on their own."""
    raw = np.asarray(raw, dtype=float)
    owners, cuts = np.asarray(owners), np.asarray(cuts, dtype=bool)
    count = len(owners)
    if raw.shape != (count, len(CHANNELS)) or cuts.shape != (count,) or not np.isfinite(fps) or fps <= 0:
        raise ValueError('Facial capture must match the source picture clock')
    values = np.zeros_like(raw)
    observed = np.isfinite(raw).all(axis=1) & (owners >= 0)
    generated = np.zeros(count, dtype=bool)
    # Repeated exports of a clip must have the same irregular timing.
    rng = np.random.default_rng(73841)
    boundaries = np.flatnonzero(cuts[1:] | (owners[1:] != owners[:-1])) + 1
    for span in np.split(np.arange(count), boundaries):
        if not len(span):
            continue
        ids = span[observed[span]]
        if len(ids):
            for run in np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1):
                x = raw[run].copy()
                radius = min(len(run) - 1, max(1, round(.055 * fps)))
                if radius:
                    kernel = np.bartlett(2 * radius + 3)[1:-1]
                    kernel /= kernel.sum()
                    for k in range(1, x.shape[1]):
                        x[:, k] = np.convolve(np.pad(x[:,k], radius, mode='edge'), kernel, 'valid')
                values[run] = x
            for run in np.split(ids, np.flatnonzero(np.diff(ids) > .10 * fps + 1) + 1):
                frames = np.arange(run[0], run[-1] + 1)
                lids = np.interp(frames, run, raw[run, 0])
                values[run, 0] = measured_eyelids(lids, observed[frames], fps)[run - run[0]]
            # Blend through brief dropouts only between samples from this owner.
            nearest = np.minimum(np.abs(span - ids[np.maximum(0, np.searchsorted(ids,span)-1)]),
                                 np.abs(span - ids[np.minimum(len(ids)-1, np.searchsorted(ids,span))]))
            for k in range(values.shape[1]):
                interpolated = np.interp(span, ids, values[ids,k])
                decay = np.clip(1. - nearest / (fps * (.09 if k == 0 else .18)), 0., 1.)
                for a,b in zip(ids[:-1],ids[1:]):
                    if 1 < b-a <= .10*fps+1:
                        decay[a-span[0]:b-span[0]+1] = 1.
                values[span,k] = interpolated * decay
        missing = span[~observed[span]]
        next_auto_time = span[0] / fps
        closures = ids[values[ids, 0] >= .8]
        for run in np.split(missing, np.flatnonzero(np.diff(missing) > 1) + 1):
            if len(run) < fps * 2.2:
                continue
            seconds = np.arange(len(run)) / fps
            prior = closures[closures < run[0]]
            if len(prior):
                next_auto_time = max(next_auto_time, prior[-1] / fps + 4.)
            at = max(rng.uniform(2.25, 2.65), next_auto_time - run[0] / fps)
            while at + .25 < len(run) / fps:
                duration = rng.uniform(.15, .215)
                start = at
                if duration * fps < 2:
                    # A short blink can otherwise fall entirely between two
                    # exposures of a low-frame-rate recording.
                    start = round((at + .37 * duration) * fps) / fps - .37 * duration
                phase = (seconds - start) / duration
                pulse = np.interp(phase, [0., .31, .44, 1.], [0., 1., 1., 0.], left=0., right=0.)
                pulse = pulse * pulse * (3 - 2 * pulse)
                following = span[(span > run[-1]) & (span <= run[0] + (at + 1.) * fps)]
                if not np.any(values[following, 0] >= .65):
                    values[run,0] = np.maximum(values[run,0], pulse)
                    generated[run[pulse > 0]] = True
                at += rng.uniform(5.0, 8.0)
                next_auto_time = run[0] / fps + at
    # Map the source to a bounded mix of the author's mouth shapes.
    values[:,2] = np.clip((values[:,2] - .09) / .78, 0., 1.)
    values[:,3] = np.clip((values[:,3] - .12) / .8, 0., 1.) * .65
    up, down = (values[:,4] - values[:,5]).copy(), (values[:,5] - values[:,4]).copy()
    values[:,4] = .58 * np.clip((up - .14) / .82, 0., 1.)
    values[:,5] = .5 * np.clip((down - .13) / .75, 0., 1.)
    return dict(channels=list(CHANNELS), values=values.clip(0,1).round(4).tolist(), boundaries=boundaries.tolist(),
                observed=observed.tolist(), generated_blink=generated.tolist())


def capture_track(source, rows, info, cuts, fps, cancelled):
    ids = POINT_INDICES
    landmarks = dict(indices=ids, space='source-image-normalized-xy-top-left',
                     fps=fps, frames=[None] * len(rows))
    try:
        raw = observe_video(source, rows, info, cancelled, landmarks=landmarks)
        capture = 'MediaPipe Face Landmarker float16 v1'
    except (FileNotFoundError, ImportError):
        # Older local installations can still export an animated native preset.
        if info.get('face_model'): raise
        capture = 'Automatic blink only'
        raw = np.full((len(rows), len(CHANNELS)), np.nan)
    if raw is None or cancelled():
        return None
    owners = [person['track_id'] if person else -1 for person,_ in rows]
    track = face_animation(raw, owners, cuts, fps)
    for i, observed in enumerate(track['observed']):
        if not observed:
            landmarks['frames'][i] = None
    return dict(track, capture=capture, source_landmarks=landmarks)
