# Third-party notices / 第三方声明

Skeleton 3D descends from the skeleton-privacy project. This distribution is
licensed as a whole under [GPL-3.0-only](LICENSE). The following file retains
its own license. The original source notices remain in that file.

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
projection in NumPy. The file is a research utility independent of the video
CLI. The license and source notices accompany the distribution.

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
| [OpenCV](https://github.com/opencv/opencv-python#licensing) | Optional research helpers | See installed package and native component notices |
| [Blender](https://www.blender.org/about/license/) | Runs the character and retargeting scripts | GPL, distributed separately by Blender |

本项目只发布源码和示例生成程序。手部几何文件沿用 Apache-2.0，整套项目沿用 GPL-3.0-only。安装依赖、取得模型、导入角色和使用视频分别适用各自的条款。再次打包运行环境时，请逐项检查实际随附的组件和许可。

输入视频、录音、角色、贴图、模型权重及由个人素材生成的动作文件均不随本项目分发。用户需自行取得相关使用及传播权利。上游项目未为本项目提供背书。
