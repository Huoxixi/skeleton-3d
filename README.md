# Skeleton 3D Studio

用一段单人视频制作可编辑的三维动画。**在 Windows 上逐帧对照原片和三维人形，检查转腕、落脚和表情，再把动作带进 Blender。** 模型就绪后，视频和动作数据都在本机处理。

[![正面全身开合跳。左侧为真人原片，右侧为同帧三维人形、骨架和分脚接触圈](docs/images/jumping-jacks.webp)](https://github.com/Huoxixi/skeleton-3d/raw/main/docs/images/jumping-jacks.mp4)

**左边是真人原片，右边是 Studio 0.2.15 从同一段录像生成的三维动作。** 连续 7 次开合跳，原速同步播放。点击画面[查看高清 MP4](https://github.com/Huoxixi/skeleton-3d/raw/main/docs/images/jumping-jacks.mp4)。

原片为 Paul Sandburg Fitness 的 [Jumping Jacks](https://www.youtube.com/watch?v=GcfADxQr0kI)（[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)）。节选后裁去两侧背景、静音并加入动捕画面。[素材来源与生成设置](studio/COMPONENTS.md#真人动作对照)

[English](README.en.md) · [下载 Studio 0.2.15 源码](https://github.com/Huoxixi/skeleton-3d/releases/download/studio-v0.2.15/skeleton-3d-studio-v0.2.15.zip) · [交给 AI 安装和使用](#让-ai-帮你安装和使用) · [使用指南](studio/RUN.md) · [模型与许可](THIRD_PARTY_NOTICES.md) · [命令行与 Blender](#命令行与-blender) · [更新记录](CHANGELOG.md)

**致谢 [toyxyz 的 RGB MoCap](https://github.com/toyxyz/toyxyz_RGBMocap) 及其贡献者。** 我们借鉴了原片与三维视口同步回放、在时间轴上分脚编辑接触区间的设计。Studio 还在 MIT 许可下改写了部分视频、视口和时间轴控件，沿用了三个图标。下文的动作提取、姿态解算与人形渲染使用 Skeleton 3D 的实现。[组件与改动](studio/COMPONENTS.md) · [原始许可](studio/licenses/RGB-MoCap-LICENSE.txt) · [上游第三方声明](studio/licenses/RGB-MoCap-THIRD_PARTY_NOTICES.md)

## 在工作台里逐帧检查

![Skeleton 3D Studio 工作台，左侧为示例画面，右侧为三维骨架与足底接触圈，下方为双脚锁定时间轴](docs/images/studio-workspace.png)

工作台左侧显示输入视频，右侧可以旋转视角、叠加骨架。**青色圈表示人物左脚锁定，橙色圈表示右脚锁定。** 实际承重需要对照原片判断。上图使用合成动作演示界面，也可以[查看双视角动图](docs/images/studio-motion.gif)。

## 用自己的录像做第一段动画

1. **导入视频。** 拖入一段单人全身录像，先试 5–30 秒。尽量固定机位，让脸、双手和鞋底都在画面内。
2. **提取动作。** 选 Lite 或 Native，点击 **Reconstruct 3D**。身体、手指、面部和脚部支撑共用原片时间轴。
3. **逐帧检查。** 空格暂停，方向键前后逐帧。拖动三维视口检查侧面的躯干倾角。脚底滑动时，在对应脚轨上右击调整锁定区间，再点 **Apply Correction**。
4. **保存与导出。** 用 Ctrl+S 保存 `.sk3d` 工程，保留原片和结果目录。通过 **File** 导出 BVH、NPZ、FBX 或静音对照 MP4。FBX 需要 Blender。换角色时可以复用同一份动作。

## 让 AI 帮你安装和使用

在能操作本机文件和终端的 AI 编程助手（如 Codex）中打开项目文件夹，复制下面的指令。还没下载源码时，也可以从空文件夹开始。

```text
请在这台 Windows 电脑上安装并启动 Skeleton 3D Studio。
项目地址是 https://github.com/Huoxixi/skeleton-3d 。已有源码就复用，否则克隆到新目录。
先读 AGENTS.md 和 docs/AGENT_GUIDE.md，旧版缺少文档时从仓库 main 分支读取。
检查本机环境与已有模型。
首次使用选 Lite。保留现有模型、工程和设置，完成自检后打开工作台。
告诉我哪些检查已通过、下次怎么启动。需要我接受条款或手动准备文件时，说明具体步骤。
```

要让 AI 直接处理视频，把下面这段也发给它，换成你的文件路径。

```text
请用 Studio 把“D:\Videos\我的录像.mp4”转成三维动作，使用 Lite 模式。
视频只在本机处理，结果存到新目录。完成后重开工程，核对原片和三维预览是否同步。
请告诉我跟踪到多少帧、提取用时和 take.json 的完整路径，并打开结果供我回看。
```

已有授权的 Native 模型时，把上面的模式改为“Native，开启遮挡肢体复核”。[AI 操作指南](docs/AGENT_GUIDE.md)包含命令、模型核对、故障处理和导出方法。

## 在 Windows 上安装

本次提供 **Windows x64 桌面源码**。准备 Python 3.12 x64、Visual Studio Build Tools 的「使用 C++ 的桌面开发」和 Windows SDK。[下载并校验源码包](https://github.com/Huoxixi/skeleton-3d/releases/tag/studio-v0.2.15)，解压后在含 `pyproject.toml` 的目录打开 PowerShell。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install ".[capture,studio]"
.\studio\native\build.cmd
.\.venv\Scripts\python.exe -B -X utf8 studio/studio.py --check
```

看到 `Skeleton 3D Studio ready` 后，阅读[模型使用条件](THIRD_PARTY_NOTICES.md)。第一次试用建议从 Lite 开始。下面两行会从 Google 下载并校验三个模型，然后启动 Studio。

```powershell
.\.venv\Scripts\python.exe tools/fetch_model.py --full models
.\.venv\Scripts\python.exe -B -X utf8 studio/studio.py
```

| 模式 | 适合的工作 | 需要准备的模型 |
| --- | --- | --- |
| **Lite** | 跑通导入、预览与导出 | MediaPipe 姿态、手部、面部三个任务文件 |
| **Native** | 复核遮挡肢体和腕部局部细节，按可用资源并行提取 | 手部和面部任务文件，另需自备有使用权的 `detector.onnx`、`rtmw.onnx`、`instanthmr-medium.onnx`、`mhr-body.onnx` |

权重需单独取得。将文件放在 `models/`，打开 **Model Manager** 核对文件摘要。[模型清单与路径设置](studio/RUN.md#选择模式) · [命令行独立发行版 v0.3.0](https://github.com/Huoxixi/skeleton-3d/releases/tag/v0.3.0)

## 动作是怎样生成的

- **身体与手部。** Native 从原片裁出腕部区域，估计每只手的 21 个三维点。解算时分别处理掌面朝向和手指弯曲，头颈、胸腔和腰胯也可以独立转动。
- **站姿与落地。** 固定水平机位可用 Strong 校正持续前倾。快速翻掌时保留有观测支持的反向点，落地时联动处理膝踝。双手重叠后仍可能跳变，长时间遮挡和多人交错会影响跟踪。
- **表情与出片。** 在 Blender 中可以继续编辑眨眼、眉部、口型和骨骼关键帧。双倍帧率预览在相邻有效姿势之间计算三维中间姿势，保留原片时长。[专用绑定的布料、发束和原生渲染](docs/full-capture.md#原生舞台与出片)需要自备相应角色工程。

## 处理一段视频需要多久

在 Windows x64、Ryzen 7 8745H 上，两版分别处理同一段 **7.93 秒**录像，均使用 Native 并开启遮挡复核。0.2.15 按原帧顺序合并并行结果，三遍处理各保留 238 帧。

| 同片单次实测 | Studio 0.2.14 | Studio 0.2.15 |
| --- | ---: | ---: |
| 从读取原片到写出动作文件 | 304.94 秒 | **88.27 秒** |
| 提取进程峰值工作集 | 838 MiB | 1,746 MiB |

这段录像的提取用时缩短约 **71%**。新版从点击重建到看到首帧共 **93.67 秒**。两次测试在不同日期进行，实际耗时随分辨率、可用内存和处理器负载变化。内存紧张时可以选 Eco。[完整测试条件和动作复测](docs/studio-validation.md)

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

**能力边界**　单目深度是估计值。遮挡和多人交错可能导致跟踪中断，自动补眨与实测分开标记。通用骨架做垂直贴地，水平锁脚、衣物和发束碰撞依赖指定绑定。专用角色、权重及个人动作文件均未打包。请保管好本机生成的面部、动作记录与工程。

## 兼容入口

仅需 23 点身体动作时，可安装 `python -m pip install ".[mocap]"`，用 `python tools/fetch_model.py` 下载姿态模型，再运行 `python -m privacy_skeleton.motion_cli clip.mp4 --model pose_landmarker_full.task --out motion.json`。生成的 v1 JSON 仍可用上面的导出工具打开。已有二维观测时见 [二维关键点使用说明](docs/2d-cli.md)。

## 验证与许可

在 **Help → 许可协议与第三方声明** 中可离线查阅项目和各组件的许可原文。查看[持续集成结果](https://github.com/Huoxixi/skeleton-3d/actions/workflows/ci.yml)、[实测与复开检查](docs/validation.md)、[贡献指南](CONTRIBUTING.md)和[安全反馈](SECURITY.md)。项目整体采用 [GPL-3.0-only](LICENSE)，上游适配保留各自许可。详见[第三方声明](THIRD_PARTY_NOTICES.md)、[代码来源](SOURCE.json)与[资料采用记录](docs/外部资料采用记录.md)。
