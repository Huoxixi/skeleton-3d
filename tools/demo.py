# SPDX-License-Identifier: GPL-3.0-only
"""Create and check an animated Blender example without a camera, network or model."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blender", default="blender", help="path to Blender")
    parser.add_argument("--out", type=Path, default=Path("output/demo"), help="new directory")
    args = parser.parse_args()
    blender = shutil.which(args.blender)
    if not blender:
        parser.error("Blender not found. Specify the executable with --blender.")
    folder = args.out.resolve()
    if folder.exists():
        parser.error("This output directory already exists. Choose another with --out.")
    folder.mkdir(parents=True)
    rig, track, result = (folder / name for name in ("demo.blend", "raise.json", "raise.blend"))
    command = [blender, "--background", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1"]
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples")]
    from make_demo_motion import make_motion
    from privacy_skeleton.motion_cli import write_motion

    write_motion(track, make_motion())
    subprocess.run([*command, "--python", ROOT / "examples/make_demo_rig.py", "--", "--out", rig], check=True)
    subprocess.run([*command, "--python", ROOT / "tools/retarget_blender.py", "--",
                    "--character", rig, "--motion", track, "--out", result], check=True)
    subprocess.run([*command, result, "--python", ROOT / "tests/verify_blend.py", "--", track], check=True)
    print(f"Open {result} in Blender and press Space.")


if __name__ == "__main__":
    main()
