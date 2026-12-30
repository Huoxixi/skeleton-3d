# Third-party notices / 第三方声明

Skeleton 3D descends from the skeleton-privacy project. This distribution is
licensed as a whole under [GPL-3.0-only](LICENSE). The following components retain
their original terms and notices.

## Code included in the source and wheel

[`src/privacy_skeleton/live_hand_roi.py`](src/privacy_skeleton/live_hand_roi.py)
is a modified Python/NumPy adaptation of geometry from
[MediaPipe at 4a9d08e](https://github.com/google-ai-edge/mediapipe/tree/4a9d08e7469d839e398feb61a9f652b1998e79b6/mediapipe),
under the [Apache License 2.0](licenses/Apache-2.0.txt).

- Copyright 2019 The MediaPipe Authors.
- Copyright 2020 The MediaPipe Authors.
- Copyright 2026 The skeleton-privacy Authors.

Upstream paths relative to `mediapipe/`

- `modules/hand_landmark/calculators/hand_landmarks_to_rect_calculator.cc`
- `calculators/util/rect_transformation_calculator.cc`
- `calculators/tensor/image_to_tensor_utils.cc`
- `calculators/tensor/tensors_to_landmarks_calculator.cc`
- `calculators/util/world_landmark_projection_calculator.cc`

The adaptation uses an explicit valid-point mask, returns no crop for
unsupported hands, and computes pixel-space affine mappings and world
projection in NumPy. The v2 pipeline uses this geometry for hand crops.

- The SUBSET index list in `native_dance_face.py` follows
  [FaceBlendshapesGraph](https://github.com/google-ai-edge/mediapipe/blob/4a9d08e7469d839e398feb61a9f652b1998e79b6/mediapipe/tasks/cc/vision/face_landmarker/face_blendshapes_graph.cc).
  Copyright 2023 The MediaPipe Authors, Apache-2.0. The list is adapted for
  Python indexing. The surrounding tracking and eyelid logic is project code.
- `src/privacy_skeleton/_rtmlib` contains a reduced
  [rtmlib](https://github.com/Tau-J/rtmlib) adapter.
  [Apache-2.0 license](licenses/rtmlib-LICENSE) and
  [source fingerprint and changes](licenses/rtmlib-NOTICE.md).
- `hmr_crop.py` adapts cropping and normalization from
  [InstantHMR inference.py](https://github.com/Naturalpad-studio/InstantHMR/blob/6b187eada5cf1deac6a2eaa1a85edcad7bfba660/instanthmr/inference.py)
  by Mohamed Adjel, Kahina Chalabi and Vincent Bonnet for a fixed 288-square
  input. [Apache-2.0](licenses/InstantHMR-LICENSE). No upstream training
  assets, SAM body graph, checkpoints or training scripts are included.

`coco_lift_input.py` implements the COCO to H36M coordinate convention
independently, with dependency checks for derived joints. Reference
[OpenMMLab MMPose v1.3.2](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/apis/inference_3d.py),
Copyright (c) OpenMMLab, Apache-2.0. No MMPose source or weights are bundled.

## Separately installed software and data

| Component | Use | Licensing information |
| --- | --- | --- |
| [NumPy](https://numpy.org/doc/stable/license.html) | Array operations | BSD-3-Clause and bundled notices |
| [PyAV 16.1.0](https://pypi.org/project/av/16.1.0/) | Video frames and timestamps | BSD-3-Clause. The [FFmpeg build](https://ffmpeg.org/legal.html) installed with PyAV has separate terms. |
| [MediaPipe 0.10.32](https://pypi.org/project/mediapipe/0.10.32/) | Python inference runtime | Apache-2.0, see the installed distribution for additional components |
| [Pose Landmarker Full v1](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker#models) | User-supplied model | Review the model card and download terms separately. No model is embedded. |
| [OpenCV](https://github.com/opencv/opencv-python#licensing) | Image tracking and render checks | See installed package and native component notices |
| [Blender](https://www.blender.org/about/license/) | Runs the character and retargeting scripts | GPL, distributed separately by Blender |
| [Hand](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) and [Face](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) Landmarker v1 | Separately downloaded tasks | Check each model's terms before downloading or using it |
| [LiteRT 2.1.3](https://pypi.org/project/ai-edge-litert/2.1.3/) and [ONNX Runtime 1.20.1](https://github.com/microsoft/onnxruntime/tree/v1.20.1) | Local inference | Refer to the installed runtimes and their component notices |
| RTMW, YOLOX, [InstantHMR medium and MHR](https://huggingface.co/momolesang/InstantHMR/tree/fcde80ffe1181c946ef99251484c80083e8faede) | Optional research weights | Bring your own authorized copies. Check dataset and model restrictions including the SAM license and noncommercial medium terms. |

The Blender profiles refer to local assets by 很ying的哈呵. The profiles
contain compatibility identifiers only. The original assets require separate
permission, attribution and noncommercial use. Do not redistribute the assets.

本项目整体采用 GPL-3.0-only，手部几何、面部索引和部分推理适配保留 Apache-2.0。安装依赖、取得模型、导入角色和使用视频分别适用各自的条款。再次打包运行环境时，请逐项检查实际随附的组件和许可。

个人输入视频、录音、专用角色、贴图、模型权重及由个人素材生成的动作文件均不随本项目分发。用户需自行取得相关使用及传播权利。上游项目未为本项目提供背书。

## Skeleton 3D Studio

See [Studio components and modifications](studio/COMPONENTS.md) for
the RGB MoCap UI components and icons, their original notices and the
[neutral preview mesh](studio/rig_assets/SOURCE.md). The static mesh is
derived from CC0 source data. It contains no user recording or motion.
PySide6 Essentials, Shiboken6, Pillow and psutil are installed separately.
The source distribution excludes proprietary models, specialized character
assets, compiled libraries, private media and personal motion data.

## README video

The [animated preview](docs/images/jumping-jacks.webp) and [MP4](docs/images/jumping-jacks.mp4)
include footage from [Jumping Jacks](https://www.youtube.com/watch?v=GcfADxQr0kI) by Paul Sandburg Fitness
([Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Jumping_Jacks-GcfADxQr0kI.webm), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)).
We excerpted, cropped, resized and muted the footage and added titles and
a synchronized 3D reconstruction. The original footage retains its own
license. No endorsement is implied. [Details](studio/COMPONENTS.md#真人动作对照).
