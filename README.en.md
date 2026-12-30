# Skeleton 3D

[中文](README.md) · [Releases](https://github.com/Huoxixi/skeleton-3d/releases/latest) · [GPL-3.0-only](LICENSE)

Extract a reusable motion track from one person's video on your CPU. Apply the
same track to several rigged characters and edit the rotation keys in Blender.
The video stays on your computer.

## Windows desktop viewer

[Download the Studio source](https://github.com/Huoxixi/skeleton-3d/archive/refs/tags/studio-v0.2.15.zip)
or clone this repository. Studio 0.2.15 runs on the v0.3.0 capture engine.
Use Python 3.12 and the MSVC x64 build tools. In a clean environment, install
`python -m pip install ".[capture,studio]"`, run `studio\native\build.cmd`
and start `python studio/studio.py`. See [setup and model requirements](studio/RUN.md)
and [validation](docs/studio-validation.md). Supply your own licensed model files.
Native capture can now process frames in parallel. Strong correction refines
fast wrist turns, landings and short tracking gaps while retaining the video clock.
**Help → Licenses and Notices** opens the [project license](LICENSE) first.
The second tab lists [component credits and license texts](studio/COMPONENTS.md) for offline use.
The desktop code lives in the source tree. The CLI wheel remains separate.

## Try it without a video

Unzip the source release. From the project root, with Python 3.12 and Blender
on your PATH, run `python3.12 tools/demo.py`. On Windows use
`py -3.12 tools/demo.py --blender "C:\path\to\blender.exe"`.
Open `output/demo/raise.blend` and press Space. The demo builds its own skinned
rig and a synthetic 61-sample arm raise. It needs no network or model.

## Capture fingers, expressions and foot contact

Use one continuous constant-rate video of one person. Keep the shoulders,
hips, hands, face and feet visible. Install Python 3.12 and Blender 4.5+.
The source ZIP includes the Blender tools. The wheel contains the Python
package and CLI only. Review [model terms](THIRD_PARTY_NOTICES.md) first.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install ".[capture]"
.venv/bin/python tools/fetch_model.py --full models
.venv/bin/skeleton-capture clip.mp4 --models models --out take
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python examples/make_demo_rig.py -- --detail --out hero.blend
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python tools/retarget_blender.py -- --character hero.blend --motion take/motion.json --out animated.blend
```

On Windows use `py -3.12`, `.venv\Scripts\python.exe` and
`.venv\Scripts\skeleton-capture.exe`. Open `animated.blend` and press Space.
For a second rig, reuse the JSON and choose a new output file. Supply a
trusted skinned .blend, .fbx, .glb or .gltf with upright Z, uniform positive
scale and FK bones. Mixamo names or a [bone map](README.md#给自定义骨架填写映射)
are supported. Map shape keys with `--face-map`. Foot adjustment uses the
lowest evaluated foot vertices at Z=0. Use `--no-ground` if a rig is parented
or its modifiers change topology.

The default uses three separately downloaded Google tasks. For research with
additional licensed RTMW and InstantHMR assets, see [native mode](docs/full-capture.md).
It uses the same v2 motion format. Monocular depth can be wrong. The six
facial channels distinguish tracked frames from generated blinks. A keyed
finger may be estimated during gaps. Horizontal foot anchoring, cloth and
hair tools require specific local rigs. Models, characters, personal motion
tracks and videos are excluded. Keep generated data private.

The v1 body-only command `skeleton-mocap clip.mp4 --model models/pose_landmarker_full.task --out motion.json` remains available.

[Validation](docs/validation.md) · [Contributing](CONTRIBUTING.md) ·
[Report security issues privately](SECURITY.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
