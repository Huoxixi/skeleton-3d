# SPDX-License-Identifier: GPL-3.0-only
"""Estimate relative 3D depth from a tracked pose-observation/v1 sequence."""
import argparse
import json
import math
from pathlib import Path

from .pose_observation import JOINTS, validate_frame
from .skeleton_temporal_3d import fit, prepare


def estimate(frames, track_id, config):
    if not frames or not any(person["track_id"] == track_id
                             for frame in frames for person in validate_frame(frame)["people"]):
        raise ValueError("The requested track is absent")
    samples = []
    previous = None
    for frame in frames:
        validate_frame(frame)
        frame_id, seconds = frame["frame_id"], frame["source_seconds"]
        if previous is not None and (frame_id <= previous[0] or seconds <= previous[1]):
            raise ValueError("Frame numbers and source timestamps must increase")
        previous = (frame_id, seconds)
        width, height = frame["image_size"]
        person = next((person for person in frame["people"] if person["track_id"] == track_id), None)
        points = [person["joints"][name] if person is not None else None for name in JOINTS]
        selected = [point is not None and point["eligible"] for point in points]
        observation = {
            "track_id": track_id, "width": width, "height": height, "joint_eligibility": selected,
            "kpts_xy": [[point["xy"][0] / width, point["xy"][1] / height] if eligible else [0, 0]
                        for point, eligible in zip(points, selected)],
        }
        samples.append({"track_id": track_id, "source_seconds": seconds, "squat_observation": observation})
    data = prepare({"samples": samples})
    solution = fit(data, config)
    z = solution["selected"]["z"] * data["scale_px"]
    result = []
    for i, frame in enumerate(frames):
        joints = {}
        for j, name in enumerate(JOINTS):
            if data["valid"][i, j]:
                x, y = data["original_px"][i, j].tolist()
                depth = float(z[i, j])
                if not math.isfinite(depth):
                    raise ValueError("Depth solver returned a non-finite result")
                joints[name] = [x, y, depth]
            else:
                joints[name] = None
        result.append({"frame_id": frame["frame_id"], "source_seconds": frame["source_seconds"], "joints": joints})
    return {"schema": "pose-3d/v1", "track_id": track_id, "measured_3d": False,
            "coordinates": "image-pixels-xy-relative-depth-pixel-equivalent",
            "depth_reference": "left-hip-per-frame", "model": solution["version"], "frames": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("--track", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    data = estimate(json.loads(args.observations.read_bytes()), args.track,
                    json.loads(args.config.read_bytes()))
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
