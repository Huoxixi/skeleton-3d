# SPDX-License-Identifier: GPL-3.0-only
"""Extract a reusable single-person motion track from a local video."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

MOTION_SCHEMA = "skeleton-motion/v1"
COORDINATES = "mediapipe-world-x-right-y-down-z-away"
LANDMARKS = {
    "nose": 0,
    "left_ear": 7,
    "right_ear": 8,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_pinky": 17,
    "right_pinky": 18,
    "left_index": 19,
    "right_index": 20,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
    "left_heel": 29,
    "right_heel": 30,
    "left_foot_index": 31,
    "right_foot_index": 32,
}
TORSO = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")


def landmark_points(result, threshold):
    if not result.pose_world_landmarks or not result.pose_landmarks:
        return dict.fromkeys(LANDMARKS)

    world = result.pose_world_landmarks[0]
    image = result.pose_landmarks[0]
    points = {}
    for name, index in LANDMARKS.items():
        point, pixel = world[index], image[index]
        xyz = (point.x, point.y, point.z)
        observed = (
            point.visibility is not None and point.visibility >= threshold
            and 0 <= pixel.x <= 1 and 0 <= pixel.y <= 1
            and all(map(math.isfinite, xyz))
        )
        points[name] = [round(value, 7) for value in xyz] if observed else None
    return points


def extract(video, model, threshold, expected_sha256=None):
    import av
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks.python import BaseOptions, vision

    model_bytes = model.read_bytes()
    digest = hashlib.sha256(model_bytes).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256.lower():
        raise ValueError("Pose model SHA-256 mismatch")
    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=model_bytes, delegate=BaseOptions.Delegate.CPU),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    frames = []
    torso_frames = 0
    width = height = 0
    start = previous = None
    last_ms = -1
    with video.open("rb") as stream, av.open(stream) as container:
        if not container.streams.video:
            raise ValueError("The input does not contain a video stream")
        with vision.PoseLandmarker.create_from_options(opts) as landmarker:
            for index, frame in enumerate(container.decode(video=0)):
                if frame.pts is None or frame.time_base is None:
                    raise ValueError(f"Video frame {index} has no presentation timestamp")
                timestamp = frame.pts * frame.time_base
                if previous is not None and timestamp <= previous:
                    raise ValueError(f"Video presentation timestamps must increase (frame {index})")
                previous = timestamp
                if start is None:
                    start = timestamp
                seconds = float(timestamp - start)
                # MediaPipe accepts integer milliseconds. Preserve the exact source
                # timing in the cache, even when adjacent frames round to the same ms.
                last_ms = max(last_ms + 1, round(seconds * 1000))
                rgb = frame.to_ndarray(format="rgb24")
                rotation = frame.rotation
                if rotation % 90:
                    raise ValueError(f"Unsupported display rotation: {rotation}. Export an upright copy first")
                if rotation:
                    rgb = np.ascontiguousarray(np.rot90(rgb, rotation // 90))
                if not frames:
                    height, width = rgb.shape[:2]
                result = landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), last_ms,
                )
                points = landmark_points(result, threshold)
                torso_frames += all(points[name] is not None for name in TORSO)
                frames.append({"frame_id": index, "source_seconds": seconds, "joints": points})
                if (index + 1) % 150 == 0:
                    print(f"Decoded {index + 1} frames", file=sys.stderr)

    if len(frames) < 2:
        raise ValueError("At least two decoded video frames are required")
    if torso_frames < 2:
        raise ValueError("No usable body track. Use a clip with one person and both shoulders and hips visible")

    return {
        "schema": MOTION_SCHEMA,
        "coordinates": COORDINATES,
        "model": {"runtime": f"mediapipe {mp.__version__}", "sha256": digest},
        "min_visibility": threshold,
        "source_size": [width, height],
        "torso_frames": torso_frames,
        "frames": frames,
    }


def write_motion(path, motion):
    output = path.open("x", encoding="utf-8")
    try:
        with output:
            json.dump(motion, output, allow_nan=False, separators=(",", ":"))
            output.write("\n")
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="input local video")
    parser.add_argument("--model", required=True, type=Path, help="MediaPipe Pose Landmarker .task file")
    parser.add_argument("--model-sha256", help="verify the model before inference")
    parser.add_argument("--out", required=True, type=Path, help="new reusable motion JSON")
    parser.add_argument("--min-visibility", default=0.6, type=float, help="joint visibility threshold (0–1)")
    args = parser.parse_args()
    if not 0 <= args.min_visibility <= 1:
        parser.error("--min-visibility must be between 0 and 1")
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")

    try:
        motion = extract(args.video, args.model, args.min_visibility, args.model_sha256)
        write_motion(args.out, motion)
    except ModuleNotFoundError as error:
        if error.name in {"av", "mediapipe"}:
            parser.exit(1, "Install the video dependencies with: python -m pip install \".[mocap]\"\n")
        raise
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Motion extraction failed: {error}\n")

    print(f"Saved {len(motion['frames'])} frames ({motion['torso_frames']} with torso observations) to {args.out}")


if __name__ == "__main__":
    main()
