# SPDX-License-Identifier: GPL-3.0-only
"""Current RTMW-guided landmark proposals, bypassing the palm detector.

Uses the existing licensed TFLite component without changing its weights.
This module proposes points; presence and current-joint association are
separate acceptance decisions. It never turns a missing hand into a pose.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import zipfile
import threading
import time

import cv2
import numpy as np


from .live_hand_roi import MODEL_SIZE, make_hand_roi, hand_roi_pixel_domain, restore_hand_landmarks, restore_hand_world

MODEL_SHA256='6acda74af3fbf40e68265c20c7394b2bad81a16a481dcd79ad7a081887c3d6b9'


def serializable_roi(roi):
    return {key:value.tolist() if isinstance(value,np.ndarray) else value
            for key,value in roi.items()}


class DirectHandLandmarks:
    def __init__(self,*,threads=2,model_path='hand_landmarker.task'):
        started=time.perf_counter()
        with zipfile.ZipFile(model_path) as bundle:
            entry = bundle.getinfo('hand_landmarks_detector.tflite')
            if entry.file_size > 8_000_000:
                raise ValueError('Hand model exceeds expected size')
            model = bundle.read(entry)
        if hashlib.sha256(model).hexdigest() != MODEL_SHA256:
            raise ValueError('Hand-landmark component checksum rejected')
        from ai_edge_litert.interpreter import Interpreter
        self.interpreter=Interpreter(model_content=model,num_threads=threads)
        self.interpreter.allocate_tensors()
        inputs=self.interpreter.get_input_details();outputs=self.interpreter.get_output_details()
        if len(inputs)!=1 or inputs[0]['shape'].tolist()!=[1,224,224,3] or inputs[0]['dtype']!=np.float32:
            raise ValueError('hand landmark input contract changed')
        if [row['index'] for row in outputs]!=[165,164,162,166] or [row['shape'].tolist() for row in outputs]!=[[1,63],[1,1],[1,1],[1,63]]:
            raise ValueError('hand landmark output contract changed')
        self.input_index=inputs[0]['index'];self.output_indices=[row['index'] for row in outputs]
        self.lock=threading.Lock();self.threads=threads;self.calls=0
        self.initialization_ms=(time.perf_counter()-started)*1000

    def run_crop(self, frame_bgr, roi, *, border_mode=cv2.BORDER_REPLICATE):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        crop = cv2.warpAffine(rgb, roi['source_to_model'], (MODEL_SIZE, MODEL_SIZE),
                              flags=cv2.INTER_LINEAR, borderMode=border_mode)
        tensor = np.ascontiguousarray(crop[None].astype(np.float32) / 255.)
        with self.lock:
            if self.interpreter is None:
                raise ValueError('direct hand interpreter closed')
            self.interpreter.set_tensor(self.input_index, tensor)
            self.interpreter.invoke()
            outputs = tuple(self.interpreter.get_tensor(index).copy() for index in self.output_indices)
            self.calls += 1
        return outputs, tensor

    def predict(self,frame_bgr,hand):
        if self.interpreter is None:raise ValueError('direct hand interpreter closed')
        if frame_bgr.dtype!=np.uint8 or frame_bgr.ndim!=3 or frame_bgr.shape[2]!=3:
            raise ValueError('current RGB input required')
        height,width=frame_bgr.shape[:2]
        roi=make_hand_roi(hand.get('kpts_xy',[]),width,height,hand.get('joint_eligibility',[]))
        if roi is None:return {'proposal_available':False,'reason':'current_roi_not_supported','inference_ms':0.}
        domain=hand_roi_pixel_domain(roi)
        if not domain['complete_real_pixel_domain']:
            return {'proposal_available':False,'reason':'current_roi_requires_outside_image_pixels',
                    'inference_ms':0.,'roi':serializable_roi(roi),'pixel_domain':domain,
                    'model_sha256':MODEL_SHA256,'history_frames':0,'visibility_verified':False}
        started=time.perf_counter()
        (image,presence,handedness,world),tensor=self.run_crop(frame_bgr,roi)
        if not all(np.isfinite(value).all() for value in (image,presence,handedness,world)):
            raise ValueError('nonfinite hand-landmark output')
        landmarks=restore_hand_landmarks(image.reshape(21,3),roi,width,height)
        world_landmarks=restore_hand_world(world.reshape(21,3),roi)
        points=lambda values:[dict(zip(('x','y','z'),map(float,row))) for row in values]
        return {'proposal_available':True,'presence':float(presence.reshape(-1)[0]),
                'handedness_score_diagnostic':float(handedness.reshape(-1)[0]),
                'landmarks':points(landmarks),'worldLandmarks':points(world_landmarks),
                'inference_ms':(time.perf_counter()-started)*1000,
                'roi':serializable_roi(roi),'pixel_domain':domain,'model_sha256':MODEL_SHA256,
                'model_input_sha256':hashlib.sha256(tensor.tobytes()).hexdigest(),
                'source_bgr_sha256':hashlib.sha256(frame_bgr.tobytes()).hexdigest(),
                'provider':f'LiteRT-2.1.3/XNNPACK-CPU-{self.threads}',
                'image_input':'current frame, official landmark-tracking ROI from qualified current RTMW points',
                'palm_detector_used':False,'history_frames':0,'visibility_verified':False}

    def close(self):
        with self.lock:self.interpreter=None
