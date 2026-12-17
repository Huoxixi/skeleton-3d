# SPDX-License-Identifier: GPL-3.0-only
"""Persistent current-image HMR adapter for the isolated live research chain."""
import hashlib
from pathlib import Path
import time

import cv2
import numpy as np
import onnxruntime as ort

from .hmr_crop import prepare_input


class LiveHMR:
    def __init__(self, folder, provider='cpu', threads=4):
        folder = Path(folder)
        for name, digest in (
            ('instanthmr-medium.onnx', '937dbcc55a9ab6e8236dd5212ff02d57e94fed6e11fcc27d78ca70d81ea9efe5'),
            ('mhr-body.onnx', 'eca2224d724f91b9e4f4bd7c86f6eafc74ab59ff0494bfb462e375cd04dac0fb'),
        ):
            with (folder/name).open('rb') as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest() != digest:
                    raise ValueError(f'Unexpected HMR model: {name}')
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        if provider not in ('cpu', 'dml'):
            raise ValueError('unsupported HMR provider')
        if provider == 'dml':
            if 'DmlExecutionProvider' not in ort.get_available_providers():
                raise ValueError('DirectML unavailable')
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        providers = ['DmlExecutionProvider', 'CPUExecutionProvider'] if provider == 'dml' else ['CPUExecutionProvider']
        self.net = ort.InferenceSession(str(folder / 'instanthmr-medium.onnx'), sess_options=options, providers=providers)
        # MHR is small geometry, left on CPU to avoid repeated tiny GPU transfers.
        body_options = ort.SessionOptions()
        body_options.intra_op_num_threads = 1
        body_options.log_severity_level = 3
        self.body = ort.InferenceSession(str(folder / 'mhr-body.onnx'), sess_options=body_options, providers=['CPUExecutionProvider'])
        self.provider = provider
        self.threads = threads

    def predict(self, bgr, person):
        started = time.perf_counter()
        h, w = bgr.shape[:2]
        focal = 1.05 * np.hypot(w, h)
        image, cliff = prepare_input(bgr, person['box'], focal)
        raw = self.net.run(['mhr_params', 'shape_params', 'cam_trans', 'joints_2d'], {
            'image': image[None], 'cliff_cond': cliff[None]})
        joints = self.body.run(['joints_3d'], {'mhr_params': raw[0], 'shape_params': raw[1]})[0][0]
        if joints.shape != (70, 3) or not np.isfinite(joints).all():
            raise ValueError('invalid HMR joints')
        return {'status': 'current_model_estimate', 'joints_3d_local': joints.tolist(),
                'cam_trans': raw[2][0].tolist(), 'inference_ms': (time.perf_counter() - started) * 1000,
                'uses_future_frames': False, 'provider': self.provider}
