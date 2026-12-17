# SPDX-License-Identifier: GPL-3.0-only
"""Create a two-second synthetic arm raise for testing Blender without a video."""

import argparse
import math
from pathlib import Path

from privacy_skeleton.motion_cli import COORDINATES, LANDMARKS, MOTION_SCHEMA, write_motion


def make_motion():
    frames = []
    for index in range(61):
        angle = (1 - math.cos(index * math.pi / 30)) * .43 * math.pi
        joints = dict.fromkeys(LANDMARKS)
        for side, sign in (("left", 1), ("right", -1)):
            joints[side + "_hip"] = [sign * .10, 0, 0]
            joints[side + "_knee"] = [sign * .10, .45, -.02]
            joints[side + "_ankle"] = [sign * .10, .9, 0]
            joints[side + "_heel"] = [sign * .10, .95, 0]
            joints[side + "_foot_index"] = [sign * .10, .95, -.2]
            arm = angle if side == "left" else .18
            for name, length in (("shoulder", 0), ("elbow", .28), ("wrist", .55),
                                 ("index", .68), ("pinky", .66)):
                joints[side + "_" + name] = [
                    sign * (.21 + length * math.sin(arm)), -.5 + length * math.cos(arm), 0,
                ]
        frames.append({"frame_id": index, "source_seconds": index / 30, "joints": joints})
    return {"schema": MOTION_SCHEMA, "coordinates": COORDINATES,
            "model": {"runtime": "synthetic-demo"}, "torso_frames": len(frames), "frames": frames}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    write_motion(parser.parse_args().output, make_motion())
