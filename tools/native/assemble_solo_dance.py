# SPDX-License-Identifier: GPL-3.0-only
"""Interleave native renders and their 3D half frames on a constant-rate video track."""
import argparse
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

if __package__:
    from .check_dance_frame_clock import render_sequence
else:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from check_dance_frame_clock import render_sequence


def credit_masks(reference):
    image = cv2.imread(str(reference))
    if image is None:
        raise FileNotFoundError(reference)
    image = image.astype(np.float32)
    bg = image[0, 0]
    ink = image.reshape(-1, 3)[np.argmax(image.sum(2))] - bg
    if ink @ ink < 1:
        raise ValueError('Empty credit image')
    alpha = np.clip((image - bg) @ ink / (ink @ ink), 0, 1)
    ys, xs = np.nonzero(alpha > .025)
    alpha = np.pad(alpha[ys.min():ys.max()+1, xs.min():xs.max()+1], 4)
    shadow = cv2.dilate(alpha, np.ones((3, 3), np.uint8))
    shadow = cv2.GaussianBlur(shadow, (5, 5), .85) * .72
    return alpha[..., None], shadow[..., None]


def apply_credit(image, alpha, shadow):
    height, width = image.shape[:2]
    h, w = alpha.shape[:2]
    left, top = width-32-w, height-46-h
    if min(left, top) < 0:
        raise ValueError('Credit does not fit on the image')
    area = image[top:top+h, left:left+w]
    layer = area*(1-shadow) + np.array([35, 27, 20], np.float32)*shadow
    area[:] = np.rint(layer*(1-alpha) + np.array([239, 234, 226], np.float32)*alpha)


def assemble(reference, fps, credit, output):
    if output.exists() or output.suffix.lower() != ".mkv":
        raise ValueError("Choose a new .mkv path")
    alpha, shadow = credit_masks(credit)
    first = cv2.imread(str(reference[0]))
    if first is None:
        raise FileNotFoundError(reference[0])
    h, w = first.shape[:2]
    # Give the lossless stream a video clock directly. One write equals one
    # exposure, including the final half interval of the last source picture.
    with NamedTemporaryFile(dir=output.parent, suffix=output.suffix, delete=False) as temp:
        pending = Path(temp.name)
    try:
        sink = cv2.VideoWriter(str(pending), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*'FFV1'), fps, (w, h))
        if not sink.isOpened():
            raise RuntimeError(f'Could not open FFV1 output {output}')
        try:
            for filename in reference:
                image = cv2.imread(str(filename))
                if image is None or image.shape != first.shape:
                    raise ValueError(f'Missing or differently sized render {filename}')
                apply_credit(image, alpha, shadow)
                sink.write(image)
        finally:
            sink.release()
        with pending.open('rb') as source:
            destination = output.open('xb')
            try:
                with destination:
                    shutil.copyfileobj(source, destination)
            except BaseException:
                output.unlink(missing_ok=True)
                raise
    finally:
        pending.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', type=Path, required=True)
    parser.add_argument('--half', type=Path)
    parser.add_argument('--ground', type=Path)
    parser.add_argument('--opening', type=Path)
    parser.add_argument('--source-fps', type=float, required=True)
    parser.add_argument('--credit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    frames = render_sequence(args.native, args.half, args.ground, args.opening)
    assemble(frames, args.source_fps * (2 if args.half else 1), args.credit, args.output)
