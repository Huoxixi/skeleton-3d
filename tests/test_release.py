# SPDX-License-Identifier: GPL-3.0-only
"""Offline tests for the installed package. No camera, model or video required."""

import importlib
from importlib.metadata import distribution
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from privacy_skeleton import motion_cli, pose_3d_cli
from privacy_skeleton.avatar_spatial import SpatialRig
from privacy_skeleton.live_avatar import LiveAvatarDecoder


ROOT = Path(__file__).resolve().parents[1]


class PackageTests(unittest.TestCase):
    def test_import_every_published_module(self):
        for source in (ROOT / "src/privacy_skeleton").rglob("*.py"):
            with self.subTest(source=source.name):
                module = importlib.import_module(".".join(source.relative_to(ROOT/"src").with_suffix("").parts).removesuffix(".__init__"))
                self.assertEqual(Path(module.__file__).read_bytes(), source.read_bytes())

    def test_wheel_licenses(self):
        package = distribution("skeleton-3d")
        self.assertEqual(package.metadata["License-Expression"], "GPL-3.0-only")
        for name in ("LICENSE", "licenses/Apache-2.0.txt", "THIRD_PARTY_NOTICES.md",
                     "licenses/rtmlib-LICENSE", "licenses/rtmlib-NOTICE.md", "licenses/InstantHMR-LICENSE"):
            matches = [p for p in package.files if str(p).endswith(".dist-info/licenses/" + name)]
            self.assertEqual(len(matches), 1)
            self.assertEqual(matches[0].read_binary(), (ROOT / name).read_bytes())

    def test_explicit_research_rig(self):
        rig = SpatialRig({"bones": {"hips": {
            "parent": None, "bind_quat": [0, 0, 0, 1], "offset": [0, 0, 0],
        }}})
        decoder = LiveAvatarDecoder(rig)
        pose = decoder.decode(None, {}, None, 0, 0, 30)
        self.assertFalse(pose["subject_supported"])


class VideoTests(unittest.TestCase):
    def test_no_detection(self):
        empty = SimpleNamespace(pose_world_landmarks=[], pose_landmarks=[])
        self.assertEqual(motion_cli.landmark_points(empty, .6), dict.fromkeys(motion_cli.LANDMARKS))

    def test_visibility_and_frame_bounds(self):
        points = [SimpleNamespace(x=.4, y=.3, z=-.1, visibility=.8) for _ in range(33)]
        pixels = [SimpleNamespace(x=.5, y=.2) for _ in range(33)]
        points[11].visibility = .59
        points[12].z = float("nan")
        pixels[13].y = 1.2
        result = SimpleNamespace(pose_world_landmarks=[points], pose_landmarks=[pixels])
        output = motion_cli.landmark_points(result, .6)
        for key in ("left_shoulder", "right_shoulder", "left_elbow"):
            self.assertIsNone(output[key])
        self.assertEqual(output["right_elbow"], [.4, .3, -.1])

    def test_output_exclusive_and_partial_cleanup(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.json"
            with self.assertRaises(ValueError):
                motion_cli.write_motion(path, {"bad": float("nan")})
            self.assertFalse(path.exists())
            motion_cli.write_motion(path, {"ok": 1})
            with self.assertRaises(FileExistsError):
                motion_cli.write_motion(path, {})
            self.assertEqual(json.loads(path.read_bytes()), {"ok": 1})

    def test_bad_model_never_overwritten(self):
        with TemporaryDirectory() as tmp, patch("urllib.request.urlopen") as network:
            fetch = runpy.run_path(str(ROOT / "tools/fetch_model.py"))["fetch"]
            path = Path(tmp) / "pose.task"
            path.write_bytes(b"unexpected")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                fetch(path)
            network.assert_not_called()
            self.assertEqual(path.read_bytes(), b"unexpected")

    def test_synthetic_motion(self):
        track = runpy.run_path(str(ROOT / "examples/make_demo_motion.py"))["make_motion"]()
        self.assertEqual(track["schema"], motion_cli.MOTION_SCHEMA)
        self.assertEqual(track["coordinates"], motion_cli.COORDINATES)
        self.assertEqual(track["frames"][-1]["source_seconds"], 2)
        self.assertEqual(track["frames"][0]["joints"], track["frames"][-1]["joints"])
        self.assertGreater(track["frames"][0]["joints"]["left_wrist"][1],
                           track["frames"][30]["joints"]["left_wrist"][1])


class DepthTests(unittest.TestCase):
    def setUp(self):
        self.frames = runpy.run_path(str(ROOT / "examples/make_demo.py"))["make_frames"]()
        self.config = json.loads((ROOT / "configs/skeleton-temporal-3d-research.json").read_bytes())

    def test_depth_leaves_missing_points_empty(self):
        result = pose_3d_cli.estimate(self.frames, "person-1", self.config)
        self.assertEqual(len(result["frames"]), 8)
        self.assertFalse(result["measured_3d"])
        self.assertIsNone(result["frames"][3]["joints"]["right_wrist"])
        self.assertEqual(result["frames"][0]["joints"]["right_wrist"][:2], [401, 198])

    def test_reject_duplicate_timestamps(self):
        self.frames[1]["source_seconds"] = self.frames[0]["source_seconds"]
        with self.assertRaisesRegex(ValueError, "increase"):
            pose_3d_cli.estimate(self.frames, "person-1", self.config)

    def test_reject_unknown_track(self):
        with self.assertRaisesRegex(ValueError, "absent"):
            pose_3d_cli.estimate(self.frames, "person-2", self.config)
