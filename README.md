# Skeleton 3D · 单人视频动捕

[![CI](https://github.com/Huoxixi/skeleton-3d/actions/workflows/ci.yml/badge.svg)](https://github.com/Huoxixi/skeleton-3d/actions/workflows/ci.yml)
[English](README.en.md) · [下载 Studio 源码](https://github.com/Huoxixi/skeleton-3d/archive/refs/tags/studio-v0.2.15.zip) · [命令行发行版](https://github.com/Huoxixi/skeleton-3d/releases/tag/v0.3.0) · [更新记录](CHANGELOG.md) · [GPL-3.0-only](LICENSE)

用一段单人录像，在 [**Skeleton 3D Studio**](studio/RUN.md) 里同步查看原片、三维人形与脚底接触，也可以驱动 Blender 人形。**身体、十指、表情和足底共用视频时间轴**。换角色时复用动作文件，旋转、表情和垂直位移可在 Blender 里继续编辑。视频在本机处理，无需上传。

**Studio 0.2.15** 新增 Native 并行提取，改进头颈显示、站姿、快速转腕、落地和短暂遮挡后的动作衔接。详见[验证结果与适用范围](docs/studio-validation.md)。

| 想做什么 | 入口 | 得到什么 |
| --- | --- | --- |
| 在 Windows x64 上使用可视化工作台 | [Studio 0.2.15 安装与使用](studio/RUN.md) | 逐帧回看、旋转视角、修订脚部锁定区间、导出动作和视频 |
| 先看一个离线示例 | `tools/demo.py` | 程序生成的几何人形和 61 帧抬臂动画，无需视频或模型 |
| 从自己的视频提取动作 | **`skeleton-capture`** | `motion.json`、`performance.npz`，包含逐指、眼睑、口型、眉部和足部支撑 |
| 使用 RTMW 与 InstantHMR | `skeleton-capture --native` | 沿用相同的动作格式，需另行取得四个指定 ONNX 文件及相应使用权 |
| 只需身体关键点 | `skeleton-mocap` | 兼容 v0.2 的 23 点动作文件 |
| 研究原生舞台与渲染 | [原生工具](docs/full-capture.md#原生舞台与出片) | 特定绑定的布料、发束、接触、相机、补帧、原声封装与复核脚本 |

## Windows 桌面版

[下载含 Studio 的源码](https://github.com/Huoxixi/skeleton-3d/archive/refs/tags/studio-v0.2.15.zip) 或克隆当前仓库。Studio 0.2.15 使用 v0.3.0 录像引擎，两个版本号独立维护。准备 Python 3.12、Visual Studio C++ x64 构建工具和所需模型后，按[运行指南](studio/RUN.md)编译预览组件并启动。模型由用户另行取得，操作只读写本机文件。

从 **Help → 许可协议与第三方声明 / Licenses and Notices** 可离线查看[项目许可](LICENSE)及[组件来源与改动](studio/COMPONENTS.md)。

工作台分开求解头颈、胸腔和脊柱。Native 模式会从腕部裁片估计每只手的 21 个三维点，分别处理握姿和掌面转动。手指遮挡、交叠和支撑仍需复核。见[实测结果与限制](docs/studio-validation.md)。

## 命令行与 Blender

下载 [**skeleton-3d-v0.3.0.zip**](https://github.com/Huoxixi/skeleton-3d/releases/download/v0.3.0/skeleton-3d-v0.3.0.zip) 并解压，在含 `pyproject.toml` 的目录打开终端。此版本 ZIP 包含 Blender 工具、示例和测试。桌面版请用上方 Studio 源码。单独的 wheel 只提供 Python 模块与命令行。

- 安装 **Python 3.12** 和 **Blender 4.5 或更新版**。本机实测 Windows x64 和 Blender 5.2.4 LTS。请先确认平台支持 [MediaPipe](https://pypi.org/project/mediapipe/0.10.32/#files) 和 [LiteRT](https://pypi.org/project/ai-edge-litert/2.1.3/#files)。
- 建议先选 5–30 秒的恒定帧率视频，主体单一，尽量让肩髋、双手、鞋底和脸清晰入镜。可先用下方原创测试人形，手指和表情均已绑定。
- 阅读 [模型与第三方条款](THIRD_PARTY_NOTICES.md)。下方下载脚本仅从 Google 获取姿态、手部和面部三个模型并校验 SHA-256。下载后可离线运行。

### Windows PowerShell

把第一行换成本机 Blender 的路径。若只想看无素材示例，执行前两行后打开 `output/demo/raise.blend`，按空格播放。继续运行其余命令可用自己的录像驱动详细人形。

```powershell
$blender = "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"
py -3.12 tools/demo.py --blender $blender
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install ".[capture]"
& $python tools/fetch_model.py --full models
& $python -m privacy_skeleton.capture "我的视频.mp4" --models models --out take
& $blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python examples/make_demo_rig.py -- --detail --out hero.blend
& $blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python tools/retarget_blender.py -- --character hero.blend --motion take/motion.json --out animated.blend
```

### Linux 或其他有对应安装包的平台

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install ".[capture]"
.venv/bin/python tools/fetch_model.py --full models
.venv/bin/skeleton-capture clip.mp4 --models models --out take
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python examples/make_demo_rig.py -- --detail --out hero.blend
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python tools/retarget_blender.py -- --character hero.blend --motion take/motion.json --out animated.blend
```

在 Blender 里打开 **`animated.blend`**，播放并选中骨架查看 `Video Motion` 关键帧。终端会报告指骨数、实际匹配的表情通道和足底处理帧数。重复操作请换新的输出文件和目录。默认工程时间轴为 30 FPS，`--fps 60` 可改时间轴刻度，原片时长保持不变。渲染中间帧另见[完整流程](docs/full-capture.md)。

## 换自己的角色

使用可信的、已蒙皮的 `.blend`、`.fbx`、`.glb` 或 `.gltf`。模型要 Z 轴直立，骨架正向等比缩放。只换 `--character` 和 `--out`，继续使用 `--motion take/motion.json`。有自定义骨骼时加 `--map`，有自定义表情时加 `--face-map`。

```powershell
& $blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python tools/retarget_blender.py -- --character "角色乙.glb" --map "角色乙骨骼.json" --motion take/motion.json --out "角色乙-动画.blend"
```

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

指骨按 `left_index_1` 到 `left_index_3` 这样的名称从近到远映射，默认表情名称是 `blink`、`open`、`smile`、`round`、`brow_up` 和 `brow_down`。脚底修正需要双脚有蒙皮权重，默认以 Z=0 为地面。用 `--no-ground` 可关闭。[自定义映射与足底约束](docs/full-capture.md)列出了完整要求。

**能力边界**　单目深度是估计值。遮挡和多人交错可能导致跟踪中断，自动补眨与实测分开标记。通用骨架做垂直贴地，水平锁脚、衣物和发束碰撞依赖指定绑定。素材、权重及个人动作文件均未打包。请保管好本机生成的面部、动作记录与工程。

## 兼容入口

仅需 23 点身体动作时，可安装 `python -m pip install ".[mocap]"`，用 `python tools/fetch_model.py` 下载姿态模型，再运行 `python -m privacy_skeleton.motion_cli clip.mp4 --model pose_landmarker_full.task --out motion.json`。生成的 v1 JSON 仍可用上面的导出工具打开。已有二维观测时见 [二维关键点使用说明](docs/2d-cli.md)。

## 验证与许可

查看[实测与复开检查](docs/validation.md)、[贡献指南](CONTRIBUTING.md)和[安全反馈](SECURITY.md)。项目整体采用 [GPL-3.0-only](LICENSE)，上游适配保留各自许可。详见[第三方声明](THIRD_PARTY_NOTICES.md)、[代码来源](SOURCE.json)与[资料采用记录](docs/外部资料采用记录.md)。
