# SPDX-License-Identifier: GPL-3.0-only
"""Shared locations for Studio, its capture process and the optional Blender stage."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
BUNDLED = (ROOT / "engine/sources/src/privacy_skeleton").is_dir()
REPO = ROOT / "engine/sources" if BUNDLED else ROOT.parent
HOME = Path(os.environ.get("SKELETON_STUDIO_HOME", ROOT if BUNDLED else Path.home() / "Skeleton3DStudio")).expanduser().resolve()
MODELS = Path(os.environ.get("SKELETON_STUDIO_MODELS", (ROOT / "engine" if BUNDLED else REPO) / "models")).expanduser().resolve()


def use_engine():
    # Match the checked-out source even when a different wheel is installed.
    if BUNDLED:
        sys.path.insert(0, str(ROOT / "qt"))
    sys.path.insert(0, str(REPO / "src"))


# Same file names and hashes as tools/fetch_model.py and the NativeBody,
# LiveHMR, PortableBody, and FaceModels loaders. No automatic downloads.
MODEL_HASHES = {
    "detector.onnx": "332e09ea9696e3401049b6c5314851db020b6430f85da159e65f37034ab3aee8",
    "face_landmarker.task": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    "hand_landmarker.task": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    "instanthmr-medium.onnx": "937dbcc55a9ab6e8236dd5212ff02d57e94fed6e11fcc27d78ca70d81ea9efe5",
    "mhr-body.onnx": "eca2224d724f91b9e4f4bd7c86f6eafc74ab59ff0494bfb462e375cd04dac0fb",
    "pose_landmarker_full.task": "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1",
    "rtmw.onnx": "bd033156e5104c4f5d2edfe0453e02661e30a2f3da453ec93c8764d561b83054"
}


def expected_models(native):
    if native:
        return [name for name in MODEL_HASHES if not name.startswith("pose_")]
    return [name for name in MODEL_HASHES if name.endswith(".task")]


def missing_models(native):
    return [name for name in expected_models(native) if not (MODELS / name).is_file()]
