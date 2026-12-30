# SPDX-License-Identifier: GPL-3.0-only
"""Bounded CPU pipeline for Studio's isolated Native capture worker.

Adapted from the bundled skeleton-3d 0.3.0 capture.collect. Keep the
stateful association and every temporal operation in presentation order.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from threading import local
import time

import cv2
import numpy as np
import onnxruntime as ort
from privacy_skeleton import capture, limb_recovery
from privacy_skeleton.native_dance_evidence import (background_features, fingertip_contour,
                                                        match_background, pixel_hands, two_crop_hand)
from privacy_skeleton.live_geometry import guard_live_geometry
from privacy_skeleton.live_hand_direct import DirectHandLandmarks, MODEL_SIZE


def ordered(pool, function, items, limit):
    """Bound decoded images as well as futures. Propagate failures in input order."""
    queue = deque()
    for item in items:
        queue.append(pool.submit(function, item))
        if len(queue) >= limit:
            yield queue.popleft().result()
    while queue:
        yield queue.popleft().result()


def _body(models):
    # Reuse the original loader, verification, operators and CPU provider.
    body = capture.NativeBody(models)
    for owner, key, name in ((body.detector, 'session', 'detector.onnx'),
                             (body.pose, 'session', 'rtmw.onnx'),
                             (body.hmr, 'net', 'instanthmr-medium.onnx')):
        options = getattr(owner, key).get_session_options()
        options.intra_op_num_threads = 1
        setattr(owner, key, ort.InferenceSession(str(models / name), sess_options=options,
                                                providers=['CPUExecutionProvider']))
    body.hmr.threads = 1
    return body


class CropModel(DirectHandLandmarks):
    """Interpolate BGR once in the original domain, swap channels on just the ROI."""
    def run_crop(self, frame_bgr, roi, *, border_mode=cv2.BORDER_REPLICATE):
        patch = cv2.warpAffine(frame_bgr, roi['source_to_model'], (MODEL_SIZE, MODEL_SIZE),
                               flags=cv2.INTER_LINEAR, borderMode=border_mode)
        rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
        tensor = np.ascontiguousarray(rgb[None].astype(np.float32) / 255.)
        # Each interpreter is private to this execution thread.
        self.interpreter.set_tensor(self.input_index, tensor)
        self.interpreter.invoke()
        outputs = tuple(self.interpreter.get_tensor(k) for k in self.output_indices)
        self.calls += 1
        return outputs, tensor


def _possible_chain(raw, subject):
    """Necessary conditions from checked_limb_chains, before a second pose call."""
    valid = subject['joint_eligibility']
    xy = np.asarray(raw['kpts_xy']) * [640, 480]
    box = np.asarray(raw['box'])
    scale = np.linalg.norm(box[2:] - box[:2])
    partial = False
    for chain in ((5,7,9),(6,8,10),(11,13,15),(12,14,16)):
        if not valid[chain[0]] or all(valid[i] for i in chain):
            continue
        if not all(raw['joint_eligibility'][i] for i in chain):
            continue
        partial = True
        if not all(raw['kpts_score'][i] >= 1. for i in chain):
            continue
        lengths = np.linalg.norm(np.diff(xy[list(chain)], axis=0), axis=1)
        if min(lengths) > .055*scale and max(lengths) < .45*scale:
            return True, False
    return False, partial


class NativePipeline:
    def __init__(self, workers):
        self.workers = workers
        self.seconds = {}
        self.skipped = 0

    def collect(self, path, models, native, review_limbs=False):
        assert native
        start = time.perf_counter()
        body = _body(models)
        hand_model = models / 'hand_landmarker.task'
        thread = local()

        def detect(frame):
            t, image = frame
            fitted, crop = capture.fit_observation(image)
            tiny = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (24,24))
            candidates, aux = body.observe(image, fitted, crop, round(t*1000))
            return t, image, fitted, crop, tiny, candidates, aux

        def associate(detections):
            track = capture.RecordedPoseTracks()
            last, shot, size = None, 0, None
            for t, image, fitted, crop, tiny, candidates, aux in detections:
                if size is not None and image.shape[1::-1] != size:
                    raise ValueError('Variable frame dimensions')
                size = image.shape[1::-1]
                cut = last is not None and cv2.absdiff(last, tiny).mean() > 35
                last = tiny
                if cut:
                    shot += 1
                    track = capture.RecordedPoseTracks()
                candidates = track.update(candidates, t)
                for candidate in candidates:
                    candidate['track_id'] += shot * 1_000_000
                yield t, image, fitted, crop, candidates, aux, cut

        def refine(data):
            t, image, fitted, crop, candidates, aux, cut = data
            base = (t, cut, image.shape[1::-1], crop)
            if len(candidates) != 1:
                return base, None, {'status':'unknown'}, None, None, None, [], False
            if not hasattr(thread, 'hands'):
                thread.hands = capture.RecordedHandRefiner(hand_model)
                if thread.hands.model is None:
                    raise ValueError('Hand model unavailable')
                thread.face = capture.FaceModels(models / 'face_landmarker.task')
            raw = candidates[0]
            screened, changes, skipped = candidates, [], False
            if review_limbs:
                screened, _ = guard_live_geometry(candidates, fitted.shape)
                check, skipped = _possible_chain(raw, screened[0])
                if check:
                    changes = limb_recovery.checked_limb_chains(body, fitted, raw, screened[0])
                changes += limb_recovery.recover_rotated_legs(body, fitted, raw, screened[0])
            person = thread.hands.refine(image, crop, candidates, screened, screened[0], (640,480))
            pred = body.predict(fitted, person, aux)
            xy = np.empty((478,2))
            observed = thread.face.observe(image, person, np.asarray(crop), landmark_xy=xy)
            marks = xy[capture.POINT_INDICES].round(6).tolist() if observed is not None else None
            return base, person, pred, thread.hands.avatar_hands, observed, marks, changes, skipped

        rows, estimates, times, raw_face, landmarks, cuts = [], [], [], [], [], []
        restored, details = {}, {}
        with ThreadPoolExecutor(self.workers) as pool:
            detections = ordered(pool, detect, capture.pictures(path), self.workers*2)
            results = ordered(pool, refine, associate(detections), self.workers*2)
            for i, (base, person, pred, hands, observed, marks, changes, skipped) in enumerate(results):
                t, cut, size, crop = base
                if changes:
                    restored[str(i)] = sorted(set(changes))
                self.skipped += int(skipped)
                if hands is not None:
                    details[i] = hands
                raw_face.append(observed if observed is not None else [np.nan]*6)
                landmarks.append(marks)
                rows.append((person, []))
                estimates.append(pred)
                times.append(t)
                cuts.append(cut)
        if len(times) < 3:
            raise ValueError('Use a continuous clip with at least three frames')
        fps = (len(times)-1)/times[-1]
        if not 1 <= fps <= 120 or np.max(np.abs(np.asarray(times)*fps-np.arange(len(times)))) > .15:
            raise ValueError('Full tracking requires constant frame rate, 1 to 120 FPS')
        info = dict(restored=restored, size=size, crop=crop, hand_model=hand_model)
        owners = [row['track_id'] if row else -1 for row,_ in rows]
        face = capture.face_animation(raw_face, owners, cuts, fps)
        face['source_landmarks'] = dict(indices=capture.POINT_INDICES, frames=landmarks, fps=fps,
                                        space='source-image-normalized-xy-top-left')
        self.seconds['collect'] = time.perf_counter() - start
        return rows, estimates, details, times, fps, info, np.array(cuts), face

    def wrists(self, frames, grip, models):
        thread = local()
        def observe(item):
            i, pair = item
            if not hasattr(thread, 'grip'):
                # Only the interpreter has mutable cross-call state. Outputs are
                # preallocated and each task writes exclusively to its own row.
                thread.grip = copy(grip)
                thread.grip.model = CropModel(threads=2, model_path=models / 'hand_landmarker.task')
            thread.grip.observe(i, pair[1])
            return pair
        start = time.perf_counter()
        with ThreadPoolExecutor(self.workers) as pool:
            yield from ordered(pool, observe, enumerate(frames), self.workers*2)
        self.seconds['wrists_and_flow'] = time.perf_counter() - start

    def extract(self, source, rows, info, destination, *, frames):
        # Split the original native_dance_evidence.extract into independent
        # per-frame observations and the ordered key/reference camera fit.
        start = time.perf_counter()
        w, h = info['size']
        fit = np.array([640, 480])
        crop = np.asarray(info['crop'])
        points,owners=pixel_hands(rows,info,(w,h))
        digits=np.full((*points.shape[:-1],3),np.nan)
        contours=np.full((len(rows),2,8,2),np.nan)
        feet=np.full((len(rows),2,2),np.nan)
        shoe_axes=np.full_like(feet,np.nan)
        framing=np.full((len(rows),4),np.nan)
        validation=np.full((len(rows),2),np.nan)
        cuts=np.zeros(len(rows),bool)

        thread = local()
        sw = 420
        sh = round(h*sw/w)

        def samples():
            last_sample = None
            for i, (subject, _) in enumerate(rows):
                img = next(frames)
                gray = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (sw,sh),
                                  interpolation=cv2.INTER_AREA)
                sample = cv2.resize(gray,(24,24))
                cuts[i] = last_sample is not None and cv2.absdiff(sample,last_sample).mean()>35
                last_sample = sample
                yield i, subject, img, gray

        def observe(item):
            i, subject, img, gray = item
            if not hasattr(thread, 'model'):
                thread.model = CropModel(threads=2, model_path=info['hand_model'])
                thread.detector = cv2.SIFT_create(nfeatures=1500, contrastThreshold=.013)
            model = thread.model
            if subject:
                body=(np.asarray(subject['kpts_xy'])*fit-crop[:2])*[w,h]/crop[2:]
                body[~np.asarray(subject['joint_eligibility'],bool)]=np.nan
                for j,side in enumerate(('left','right')):
                    edges=fingertip_contour(img,points[i,j])
                    if len(edges):contours[i,j,:len(edges)]=edges
                    hand=two_crop_hand(img,points[i,j],body[9+j],body[10-j],body[7+j],model)
                    if hand is not None:digits[i,j]=hand
                    shoe=(subject.get('feet') or {}).get(side) or {}
                    if len(shoe.get('joint_eligibility',()))==4:
                        v=(np.asarray(shoe['kpts_xy'])*fit-crop[:2])*[w,h]/crop[2:]
                        keep=np.asarray(shoe['joint_eligibility'][1:],bool)
                        if keep.sum()>=2:feet[i,j]=np.mean(v[1:][keep],axis=0)
                        if keep.all():shoe_axes[i,j]=v[1:3].mean(axis=0)-v[3]

            if i%3 and i!=len(rows)-1 and not cuts[i]:
                return i, None
            mask=np.full((sh,sw),255,np.uint8)
            if subject and np.isfinite(body).all(1).any():
                coords=body[np.isfinite(body).all(1)]*sw/w
                lo=np.floor(coords.min(0)-[34,49]).astype(int)
                hi=np.ceil(coords.max(0)+[34,33]).astype(int)
                cv2.rectangle(mask,tuple(lo),tuple(hi),0,-1)
            else:mask[int(.12*sh):int(.93*sh),int(.20*sw):int(.80*sw)]=0
            return i, background_features(gray, mask, thread.detector)

        reference = key = None
        key_transform = np.eye(3)
        with ThreadPoolExecutor(self.workers) as pool:
            for i, cur in ordered(pool, observe, samples(), self.workers*2):
                if cuts[i]:
                    reference = key = None
                if cur is None:
                    continue
                if reference is None:
                    if cur[1] is None:continue
                    reference=key=cur;key_transform=np.eye(3)
                    mat=np.eye(3);quality=(0.,len(cur[0]))
                else:
                    match=match_background(reference,cur,sw,sh)
                    if match is None:
                        match=match_background(key,cur,sw,sh)
                        if match is None:continue
                        mat=match[0]@key_transform
                    else:mat=match[0]
                    quality=match[1:]
                key,key_transform=cur,mat
                scale=np.linalg.norm(mat[:2,0])
                center=np.array([sw,sh])*.5
                delta=(mat[:2,:2]@center+mat[:2,2]-center)/[sw,sh]
                framing[i]=[*delta,np.log(scale),np.arctan2(mat[1,0],mat[0,0])]
                validation[i]=quality
        edges=np.r_[0,np.flatnonzero(cuts),len(rows)]
        for a,b in zip(edges,edges[1:]):
            idx=np.arange(a,b); good=idx[np.isfinite(framing[idx,0])]
            if len(good):
                for k in range(4):framing[idx,k]=np.interp(idx,good,framing[good,k])
            else:framing[idx]=0
        np.savez_compressed(destination,photo=points,digits=digits,contours=contours,feet=feet,shoe_axes=shoe_axes,camera=framing,validation=validation,
                            owners=np.array([-1 if o is None else o for o in owners]),cuts=cuts,size=[w,h])
        self.seconds['camera_feet_and_digits'] = time.perf_counter() - start
        return True
