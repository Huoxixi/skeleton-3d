# SPDX-License-Identifier: Apache-2.0
"""Fixed 640 x 480 BGR adapter for the local single-class detector."""
import numpy as np

from ..base import BaseTool
from .post_processings import people


class YOLOX(BaseTool):
    def __init__(self, onnx_model, model_input_size, score_thr, device):
        if model_input_size != (640, 640):
            raise ValueError("Expected a 640 square model input")
        super().__init__(onnx_model, model_input_size, device=device)
        self.threshold = score_thr

    def __call__(self, image):
        if image.shape != (480, 640, 3) or image.dtype != np.uint8:
            raise ValueError("Use fit_observation before detecting people")
        padded = np.pad(image, ((0, 160), (0, 0), (0, 0)), constant_values=114)
        return people(self.inference(padded)[0], self.threshold)
