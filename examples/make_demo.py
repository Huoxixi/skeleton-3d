# SPDX-License-Identifier: GPL-3.0-only
"""Create a synthetic eight-frame pose-observation/v1 input for the CLI."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


POSE = {
    "nose": (318, 84),
    "left_eye": (313, 80),
    "right_eye": (325, 80),
    "left_ear": (305, 85),
    "right_ear": (334, 85),
    "left_shoulder": (278, 129),
    "right_shoulder": (359, 125),
    "left_elbow": (249, 168),
    "right_elbow": (388, 166),
    "left_wrist": (236, 202),
    "right_wrist": (401, 198),
    "left_hip": (298, 220),
    "right_hip": (341, 219),
    "left_knee": (294, 307),
    "right_knee": (354, 300),
    "left_ankle": (291, 388),
    "right_ankle": (364, 392),
}
FRAME_COUNT = 8
FPS = 30


def make_frames():
    settings = {"pose": POSE, "frames": FRAME_COUNT, "fps": FPS, "image_size": [640, 480]}
    provenance = {
        "model": "synthetic-wrist-lift-demo",
        "parameters_sha256": sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest(),
        "exporter_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    frames = []
    for frame_id in range(FRAME_COUNT):
        joints = {
            name: {
                "xy": [x + frame_id, y - 3 * frame_id if name == "right_wrist" else y],
                "score": 1.0,
                "kind": "observed",
                "eligible": True,
            }
            for name, (x, y) in POSE.items()
        }
        if frame_id == 3:
            joints["right_wrist"] = None
        frames.append({
            "schema": "pose-observation/v1",
            "frame_id": frame_id,
            "source_seconds": frame_id / FPS,
            "clock": "source-video",
            "image_size": settings["image_size"],
            "coordinates": "image-pixels-x-right-y-down",
            "provenance": provenance,
            "people": [{"track_id": "person-1", "joints": joints}],
        })
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(make_frames(), stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"Wrote {FRAME_COUNT} synthetic frames to {args.output}")


if __name__ == "__main__":
    main()
