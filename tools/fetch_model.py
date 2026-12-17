# SPDX-License-Identifier: GPL-3.0-only
"""Explicitly fetch and check Google's Pose Landmarker Full v1. No video access."""

import argparse
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen


URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
       "pose_landmarker_full/float16/1/pose_landmarker_full.task")
SIZE = 9_398_198
SHA256 = "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1"


def verify(data):
    if len(data) != SIZE or sha256(data).hexdigest() != SHA256:
        raise ValueError("Wrong model size or SHA-256. Check the file or choose a new output name.")


def fetch(path):
    if path.exists():
        with path.open("rb") as model:
            verify(model.read(SIZE + 1))
        return
    with urlopen(URL, timeout=60) as response:
        data = response.read(SIZE + 1)
    verify(data)
    output = path.open("xb")
    try:
        with output:
            output.write(data)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("pose_landmarker_full.task"))
    args = parser.parse_args()
    try:
        fetch(args.out)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Model setup failed: {error}\n")
    print(f"Verified {args.out}  {SHA256}")


if __name__ == "__main__":
    main()
