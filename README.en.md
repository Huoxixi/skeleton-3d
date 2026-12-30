# Skeleton 3D Studio

Turn a video of one person into editable 3D animation on Windows. **Scrub the video and the character together, inspect a wrist turn or a landing, then take the motion into Blender.** Once the models are installed, processing stays on your computer.

[![Front-facing jumping jacks with the original video on the left and the corresponding 3D body, skeleton and foot locks on the right](docs/images/jumping-jacks.webp)](https://github.com/Huoxixi/skeleton-3d/raw/main/docs/images/jumping-jacks.mp4)

**The video on the left drives the 3D motion on the right.** Studio 0.2.15 reconstructed seven consecutive jumping jacks. Both views play in sync at the original speed. [Watch the HD MP4](https://github.com/Huoxixi/skeleton-3d/raw/main/docs/images/jumping-jacks.mp4).

Footage from [Jumping Jacks](https://www.youtube.com/watch?v=GcfADxQr0kI) by Paul Sandburg Fitness ([CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)). We trimmed, cropped, resized and muted the excerpt and added the 3D view. [Source and capture settings](studio/COMPONENTS.md#真人动作对照)

[中文](README.md) · [Studio 0.2.15 source ZIP](https://github.com/Huoxixi/skeleton-3d/releases/download/studio-v0.2.15/skeleton-3d-studio-v0.2.15.zip) · [Use an AI agent](#install-and-use-studio-with-an-ai-agent) · [Studio guide](studio/RUN.md) · [Model terms](THIRD_PARTY_NOTICES.md) · [CLI and Blender](#try-it-without-a-video) · [Changelog](CHANGELOG.md)

**Thanks to [toyxyz and the RGB MoCap contributors](https://github.com/toyxyz/toyxyz_RGBMocap).** RGB MoCap inspired the synchronized video and 3D views and the workflow for editing each foot’s contact intervals on the timeline. Studio also adapts video, viewport and timeline controls under the MIT license and reuses three icons. Skeleton 3D supplies the capture pipeline, pose solver and mannequin renderer. [Component credits and changes](studio/COMPONENTS.md) · [Original license](studio/licenses/RGB-MoCap-LICENSE.txt) · [Upstream third-party notices](studio/licenses/RGB-MoCap-THIRD_PARTY_NOTICES.md)

## Inspect the motion frame by frame

![Studio with a synthetic clip, a 3D skeleton, foot locks and the two contact tracks](docs/images/studio-workspace.png)

The left panel shows the input video. Orbit the 3D view on the right and toggle the skeleton overlay. Cyan marks a lock on the actor’s left foot and orange marks the right. Check the video to judge weight bearing. The workspace screenshot and [two-angle preview](docs/images/studio-motion.gif) use synthetic motion.

## Make your first animation

1. Drop in a short video of one person. Start with 5–30 seconds from a steady camera. Keep the face, hands and shoes in view.
2. Choose **Lite** or **Native**, then **Reconstruct 3D**. The body, fingers, expressions and feet share the video clock.
3. Press Space to pause, step with the arrow keys and drag the viewport to inspect posture in profile. To correct sliding, right-click a foot track, adjust the lock interval and select **Apply Correction**.
4. Save a `.sk3d` project with Ctrl+S. Keep the video and results folder with it. From **File**, export BVH, NPZ, FBX or a silent comparison MP4. FBX export requires Blender.

## Install and use Studio with an AI agent

Open the project folder in a local coding agent such as Codex that can use your terminal and files. If you have no checkout yet, start in an empty folder. Paste this request.

```text
Install and launch Skeleton 3D Studio on this Windows PC.
Use an existing checkout or clone https://github.com/Huoxixi/skeleton-3d into a new folder.
Read AGENTS.md and docs/AGENT_GUIDE.en.md first. If missing, read them on the main branch.
Inspect my environment and existing models.
Start with Lite. Preserve my models, projects and settings. Run the checks and open Studio.
Tell me what passed, how to start it next time, and which terms or files need my attention.
```

To capture a video, add this request with your own file path.

```text
Use Studio in Lite mode to capture motion from "D:\Videos\my clip.mp4".
Keep the video on this computer and write the result to a fresh directory.
Reopen the project and verify that the video and 3D preview are in sync.
Report tracked frames, extraction time and the full path to take.json. Open it for review.
```

If you have the licensed Native models, request “Native with occluded limb review” instead of Lite. The [agent guide](docs/AGENT_GUIDE.en.md) covers commands, model checks, troubleshooting and exports.

## Install on Windows

The [Studio release](https://github.com/Huoxixi/skeleton-3d/releases/tag/studio-v0.2.15) contains desktop source for Windows x64. Install 64-bit Python 3.12, Visual Studio Build Tools with Desktop development with C++, and the Windows SDK. Unzip the source and open PowerShell beside `pyproject.toml`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install ".[capture,studio]"
.\studio\native\build.cmd
.\.venv\Scripts\python.exe -B -X utf8 studio/studio.py --check
```

After `Skeleton 3D Studio ready`, review the [model terms](THIRD_PARTY_NOTICES.md). For a first run, download and verify the three Lite tasks from Google, then launch Studio.

```powershell
.\.venv\Scripts\python.exe tools/fetch_model.py --full models
.\.venv\Scripts\python.exe -B -X utf8 studio/studio.py
```

| Mode | Use it for | Models to supply in `models/` |
| --- | --- | --- |
| **Lite** | Your first capture, preview and export | MediaPipe pose, hand and face tasks |
| **Native** | Limb recovery, local hand reconstruction and parallel capture where resources allow | Hand and face tasks plus separately licensed `detector.onnx`, `rtmw.onnx`, `instanthmr-medium.onnx` and `mhr-body.onnx` |

Weights are distributed separately. Check the files in **Model Manager**. [Paths and model list](studio/RUN.md#选择模式) · [CLI release v0.3.0](https://github.com/Huoxixi/skeleton-3d/releases/tag/v0.3.0)

## How it works

- **Body and hands.** Native uses wrist crops to estimate 21 points per hand in 3D. The solver handles palm orientation and finger curl separately. The head, neck, chest and pelvis can rotate independently.
- **Stance and contacts.** Strong correction targets persistent forward lean with a level camera. It preserves observed wrist reversals and adjusts knee and ankle motion together at landings. Overlapping hands, long occlusions and people crossing paths still need review.
- **Face and animation.** Edit facial and bone keys in Blender. Double-rate preview interpolates between valid 3D poses while preserving clip duration. [Native stage tools](docs/full-capture.md#原生舞台与出片) for cloth and hair require compatible rigs.

## Processing time

We ran each version once on the same **7.93-second** video on Windows x64 with a Ryzen 7 8745H. Native capture with limb review processed all 238 frames on each of three passes. Studio 0.2.15 merges parallel results in video order.

| One run per version | Studio 0.2.14 | Studio 0.2.15 |
| --- | ---: | ---: |
| Extraction through writing motion files | 304.94 s | **88.27 s** |
| Capture process peak working set | 838 MiB | 1,746 MiB |

Extraction took about **71% less time** on this clip. In 0.2.15 the first pose appeared **93.67 seconds** after clicking Reconstruct. The two runs were on different days. Timing depends on resolution, memory and CPU load. Choose Eco when memory is tight. [Test conditions and motion evaluation](docs/studio-validation.md)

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
hair tools require specific local rigs. The repository excludes model weights, custom rigs, personal motion
tracks and private recordings. Keep generated data private.

The v1 body-only command `skeleton-mocap clip.mp4 --model models/pose_landmarker_full.task --out motion.json` remains available.

Open **Help → Licenses and Notices** to read the [GPL-3.0-only license](LICENSE) and component notices offline.

[CI](https://github.com/Huoxixi/skeleton-3d/actions/workflows/ci.yml) · [Validation](docs/validation.md) · [Contributing](CONTRIBUTING.md) ·
[Report security issues privately](SECURITY.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
