# SPDX-License-Identifier: GPL-3.0-only
"""Explicitly fetch and check Google's pose, hand and face models. No video access."""

import argparse
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen


URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
       "pose_landmarker_full/float16/1/pose_landmarker_full.task")
SIZE = 9_398_198
SHA256 = "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1"


BUNDLES = {
    "pose_landmarker_full.task": (URL, SIZE, SHA256),
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        7819105, "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"),
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        3758596, "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"),
}


def verify(data, size=SIZE, digest=SHA256):
    if len(data) != size or sha256(data).hexdigest() != digest:
        raise ValueError("Wrong model size or SHA-256. Check the file or choose a new output name.")


def fetch(path, url=URL, size=SIZE, digest=SHA256):
    if path.exists():
        with path.open("rb") as model:
            verify(model.read(size + 1), size, digest)
        return
    with urlopen(url, timeout=60) as response:
        data = response.read(size + 1)
    verify(data, size, digest)
    output = path.open("xb")
    try:
        with output:
            output.write(data)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--out", type=Path, default=Path("pose_landmarker_full.task"))
    group.add_argument("--full", type=Path, metavar="DIR", help="Get the pose, hand and face task files")
    args = parser.parse_args()
    try:
        if args.full:
            args.full.mkdir(parents=True, exist_ok=True)
            for name, bundle in BUNDLES.items():
                fetch(args.full / name, *bundle)
                print(f"Verified {name}  {bundle[2]}")
            return
        fetch(args.out)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Model setup failed: {error}\n")
    print(f"Verified {args.out}  {SHA256}")


if __name__ == "__main__":
    main()
