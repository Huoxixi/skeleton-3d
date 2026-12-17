# Skeleton 3D · 单人视频动捕

[![CI](https://github.com/Huoxixi/skeleton-3d/actions/workflows/ci.yml/badge.svg)](https://github.com/Huoxixi/skeleton-3d/actions/workflows/ci.yml)
[English](README.en.md) · [下载正式版](https://github.com/Huoxixi/skeleton-3d/releases/latest) · [更新记录](CHANGELOG.md) · [GPL-3.0-only](LICENSE)

从一段单人视频提取动作，在 Blender 里驱动自己的人形角色。**换角色时可以复用同一份动作文件**。计算在本机 CPU 上完成，输入视频无需上传。

| 步骤 | 输入 | 得到什么 |
| --- | --- | --- |
| ① 提取 | 侧重全身入画的单人视频 | `motion.json`，含原视频时间戳、23 个身体关键点及缺测标记 |
| ② 绑定 | 这份 JSON 和已蒙皮的 FK 人形骨架 | 新的 `.blend` 工程，旋转关键帧可以继续编辑 |
| ③ 换角色 | 同一份 JSON 和另一套兼容骨架 | 独立工程，无需重跑视频 |

单目推理会估计深度。当前输出是原地的躯干与四肢动作，支持手掌和脚掌朝向。相机运动、多人交错、离开画面或长时遮挡会影响结果。逐指、表情、根节点移动、足底锁定和成片渲染不在本版自动处理范围内。

## 没有素材也能试

下载 Release 中的 **skeleton-3d-v0.2.0.zip** 并解压，在含 `pyproject.toml` 的目录打开终端。安装 Python 3.12 和 Blender 后即可试用。Windows 请把路径换成本机的 `blender.exe`。

```powershell
$blender = "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"
py -3.12 tools/demo.py --blender $blender
```

macOS 或 Linux 在 Blender 命令已加入 PATH 时运行 `python3.12 tools/demo.py`，也可传入 `--blender /Applications/Blender.app/Contents/MacOS/Blender`。

打开 **`output/demo/raise.blend`** 后按空格，几何人形会抬起左臂再放下。这个例子在本机生成 61 帧合成动作、测试骨架并复开检查，无需模型或视频。再次运行时加 `--out output/demo2`。要识别真实视频，请从下面第 1 步开始。

## 1. 准备环境和输入

- **软件**　Python 3.12 和 Blender 4.5 LTS 或更新版本。请先确认 [MediaPipe 0.10.32](https://pypi.org/project/mediapipe/0.10.32/#files) 有适用的系统安装包。本流程在 Windows x64、Python 3.12 和 Blender 5.2.4 LTS 实测。
- **真人视频**　建议先用一段 5–30 秒的 MP4 或 MOV，画面里只有一位动作主体，尽量让肩、髋、双手和双脚全程入画。动作提取在本机 CPU 上运行，无需独立显卡或云端账号。
- **角色模型**　准备带骨骼和蒙皮的 `.blend`、`.fbx` 或 glTF 2.0（`.glb` 或 `.gltf`）。没有角色时可以直接复用演示生成的 `output/demo/demo.blend`。角色应在 Blender 的 Z 轴方向站立，骨架缩放应为正且均匀。

下载并解压源码，进入含 `pyproject.toml` 的目录。下方沿用该目录，并假设输入视频已命名为 `人像视频.mp4`，第一个角色已命名为 `角色甲.fbx`。可替换成你自己的文件路径，有空格时加双引号。

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install ".[mocap]"
& $python tools/fetch_model.py
```

**macOS / Linux**

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install ".[mocap]"
./.venv/bin/python tools/fetch_model.py
```

请先核对 [Google 模型说明与使用条件](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker#models)。下载脚本只请求官方 Pose Landmarker Full v1，并在落盘前校验大小和摘要。已存在同名文件时只校验，校验失败会停止。该文件的 SHA-256 为 `5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1`，安装依赖和首次取得模型文件后，可离线处理自己的输入。

## 2. 导入视频并提取一次动作

**Windows PowerShell**

```powershell
& $python -m privacy_skeleton.motion_cli "人像视频.mp4" --model pose_landmarker_full.task --out motion.json
```

**macOS / Linux**

```bash
./.venv/bin/python -m privacy_skeleton.motion_cli "人像视频.mp4" --model pose_landmarker_full.task --out motion.json
```

成功后终端会打印已解码的帧数和有躯干观测的帧数。`motion.json` 保存相对于视频首帧的时间戳和每帧可用的身体关键点，遮挡或置信度不足的关键点为空。这个文件可以独立保存，换角色时直接复用。

## 3. 用动作驱动角色并保存 Blender 工程

**Windows PowerShell**

把 `$blender` 改成电脑上 `blender.exe` 的实际路径。

```powershell
$blender = "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"
& $blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python tools/retarget_blender.py -- --character "角色甲.fbx" --motion motion.json --out "角色甲-动画.blend"
```

**macOS / Linux**

以下命令假设 `blender` 已在 `PATH` 中。macOS 也可换成 `/Applications/Blender.app/Contents/MacOS/Blender`。

```bash
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python tools/retarget_blender.py -- --character "角色甲.fbx" --motion motion.json --out "角色甲-动画.blend"
```

在 Blender 打开 `角色甲-动画.blend`，按空格播放，用时间轴查看各帧。选中角色的骨架，在动画摄影表的动作编辑器里打开 `Video Motion`，可编辑旋转关键帧。默认输出时间轴为 30 FPS，想使用其他项目帧率时加 `--fps 60` 等，动作仍按视频原速播放。

## 4. 换角色，直接复用同一份动作

只换 `--character` 和 `--out`，继续使用 `--motion motion.json`。如果第二个角色使用自定义骨骼名，传入它的骨骼映射文件。

```powershell
& $blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python tools/retarget_blender.py -- --character "角色乙.glb" --map "角色乙骨骼.json" --motion motion.json --out "角色乙-动画.blend"
```

macOS 或 Linux 使用相同参数，以 `blender` 替换 `& $blender`。

### 给自定义骨架填写映射

常见 Mixamo 骨骼名（含 `mixamorig` 前缀）和使用下方语义名称的骨架可直接识别。其他人形骨架可以先列出实际骨骼名。

```powershell
& $blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python tools/retarget_blender.py -- --character "角色乙.glb" --list-bones
```

保存以下 JSON 为 `角色乙骨骼.json`，将右侧值换成你模型里的精确骨骼名。左侧的 10 项都需要填写；手脚可按需加入 `left_hand`、`right_hand`、`left_foot`、`right_foot`。

```json
{
  "hips": "Pelvis",
  "spine": "Spine01",
  "left_upper_arm": "UpperArm.L",
  "left_forearm": "Forearm.L",
  "right_upper_arm": "UpperArm.R",
  "right_forearm": "Forearm.R",
  "left_thigh": "Thigh.L",
  "left_shin": "Shin.L",
  "right_thigh": "Thigh.R",
  "right_shin": "Shin.R"
}
```

如果模型有多个骨架，加 `--armature "骨架对象名"`。映射到可直接做 FK 旋转的变形骨。对依赖 IK、控制器或驱动的骨架，先导出或准备一份保持蒙皮的 FK 骨架。模型有外部纹理时，保留纹理路径；分享 Blender 工程前可在 Blender 中打包资源。

### 结果范围和常见问题

- 当前流程输出躯干和四肢的局部旋转。手掌和脚掌方向可选，缺测时保持上一帧已有旋转。根节点留在角色原位置，面部、逐指动作、脚底贴地修正、音频和成片渲染可在 Blender 中另行处理。
- 若提示找不到骨骼，先用 `--list-bones` 核对骨架名和左右侧，再传入 JSON 映射。若找不到动作，优先选光线清楚、全身入画的连续单人视频。`--min-visibility` 默认 `0.6`，降低会接纳置信度更低的点。
- 命令会保护现有 `motion.json` 和 `.blend` 文件。重复运行时使用新的输出名。动作文件可以用文本编辑器查看，工程用 Blender 打开，输入角色文件保持原样。
- 可用的源视频格式取决于 PyAV 内置解码器。读取失败或视频没有有效时间戳时，可先另存一份能正常播放的 H.264 MP4。

## 已有二维关键点时如何使用

已有 `pose-observation/v1` 数据时，可继续使用原来的 `pose_3d_cli`。用 `python -m pip install .` 安装该入口所需的依赖。完整的样例与格式见 [二维关键点使用说明](docs/2d-cli.md)。

## 验证与许可

[本版验证记录](docs/validation.md)列出了真实片段、合成动作和工程复开的检查范围。安装包内的研究函数另见[模块说明](docs/validation.md#研究接口)。

代码整体采用 [GNU GPL v3.0 only](LICENSE)，手部几何适配文件保留 Apache-2.0。[第三方声明](THIRD_PARTY_NOTICES.md)列出依赖和例外。请仅处理有权使用的素材。动作文件可能包含可识别的个人运动特征，请留在本机并妥善保管。

[贡献指南](CONTRIBUTING.md) · [私下报告安全问题](SECURITY.md) · [代码来源](SOURCE.json) · [资料采用记录](docs/外部资料采用记录.md)
