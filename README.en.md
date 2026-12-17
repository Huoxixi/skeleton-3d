# Skeleton 3D

[中文](README.md) · [Releases](https://github.com/Huoxixi/skeleton-3d/releases/latest) · [GPL-3.0-only](LICENSE)

Extract a reusable motion track from one person's video on your CPU. Apply the
same track to several rigged characters and edit the rotation keys in Blender.
The video stays on your computer.

## Try it without a video

Unzip the source release. From the project root, with Python 3.12 and Blender
on your PATH, run `python3.12 tools/demo.py`. On Windows use
`py -3.12 tools/demo.py --blender "C:\path\to\blender.exe"`.
Open `output/demo/raise.blend` and press Space. The demo builds its own skinned
rig and a synthetic 61-sample arm raise. It needs no network or model.

## Use a video

Use one continuous clip with the shoulders, hips and feet in view. Use Blender
4.5+ and Python 3.12 with an available [MediaPipe wheel](https://pypi.org/project/mediapipe/0.10.32/#files).
The full workflow has been exercised locally on Windows x64 with Blender 5.2.4.
Review [Google's model information](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker#models)
before fetching the separate model. Setup needs network access.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install ".[mocap]"
.venv/bin/python tools/fetch_model.py
.venv/bin/skeleton-mocap clip.mp4 --model pose_landmarker_full.task --out motion.json
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python tools/retarget_blender.py -- --character output/demo/demo.blend --motion motion.json --out animated.blend
```

On Windows use `py -3.12`, `.venv\Scripts\python.exe` and
`.venv\Scripts\skeleton-mocap.exe`. Run the demo first to create the character
used above, or supply your own trusted skinned .blend, .fbx, .glb or .gltf.
The target should stand upright on Z with positive uniform scale and FK bones.
Mixamo-style names are recognized. See the [bone map example](README.md#给自定义骨架填写映射)
for custom rigs. A fresh output name is required for every run.

The JSON stores 23 estimated landmarks per frame, timestamps relative to the
first frame and nulls for missing observations. Single-camera depth can be
wrong. During gaps Blender keeps the preceding local rotation, or the initial
rest rotation if the bone has no previous sample. Expect in-place body motion
with optional hand and foot directions. Root travel, accurate foot contact,
finger articulation, facial capture and rendered video are outside this release.

[Validation](docs/validation.md) · [Contributing](CONTRIBUTING.md) ·
[Report security issues privately](SECURITY.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
