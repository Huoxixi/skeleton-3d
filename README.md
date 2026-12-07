# 3D 骨架

用本地真人视频提取全身动作，将同一份动作应用到不同的带骨角色，并保存为可以继续编辑的 Blender 工程。

[下载源码 ZIP](https://github.com/Huoxixi/skeleton-3d/archive/refs/heads/main.zip) · [查看许可证](LICENSE)

如果试用后觉得有帮助，欢迎在 GitHub 仓库右上角点个 ⭐ Star。

## 1. 准备环境和输入

- **软件**　Python 3.12 和 Blender 4.5 LTS 或更新版本。Windows x64、Linux x64（glibc 2.28+）与 Apple Silicon Mac 有对应的 MediaPipe 安装包。本流程在 Windows x64、Python 3.12 和 Blender 5.2.4 LTS 实测。
- **真人视频**　建议先用一段 5–30 秒的 MP4 或 MOV，画面里只有一位动作主体，尽量让肩、髋、双手和双脚全程入画。动作提取在本机 CPU 上运行，无需独立显卡或云端账号。
- **角色模型**　准备带骨骼和蒙皮的 `.blend`、`.fbx` 或 glTF 2.0（`.glb` 或 `.gltf`）。角色应在 Blender 的 Z 轴方向站立，骨架缩放应为正且均匀。

下载并解压源码，进入含 `pyproject.toml` 的目录。下方沿用该目录，并假设输入视频已命名为 `人像视频.mp4`，第一个角色已命名为 `角色甲.fbx`。可替换成你自己的文件路径，有空格时加双引号。

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install ".[mocap]"
curl.exe -fL "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task" -o pose_landmarker_full.task
```

**macOS / Linux**

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install ".[mocap]"
curl -fL "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task" -o pose_landmarker_full.task
```

上面下载的是 Google 官方的 Pose Landmarker Full v1。该文件的 SHA-256 为 `5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1`，安装依赖和首次取得模型文件后，可离线处理自己的输入。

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
- 命令会保护现有 `motion.json` 和 `.blend` 文件。重复运行时使用新的输出名。两个输出文件可分别在 Blender 里检查，输入角色文件保持原样。
- 可用的源视频格式取决于 PyAV 内置解码器。读取失败或视频没有有效时间戳时，可先另存一份能正常播放的 H.264 MP4。

## 开发者入口：从二维关键点估算相对深度

已有 `pose-observation/v1` 数据时，可继续使用原来的 `pose_3d_cli`。用 `python -m pip install .` 安装该入口所需的依赖。完整的样例与格式见 [二维关键点使用说明](docs/2d-cli.md)。

核心代码来源见 [SOURCE.json](SOURCE.json)。外部资料和第三方许可见 [采用记录](docs/外部资料采用记录.md)、[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 和 [LICENSE](LICENSE)。
