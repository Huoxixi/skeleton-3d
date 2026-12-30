# 从源码运行 Skeleton 3D Studio

Studio 0.2.15 面向 Windows x64，使用本仓库的录像引擎。请下载或克隆**完整源码**，保留 `studio/`、`src/` 和 `tools/` 的相对位置。单独安装命令行 wheel 不包含桌面程序。预览使用中性人形，模型权重及 Blender 需另外准备。

## 项目许可与组件来源

从 **Help → 许可协议与第三方声明 / Licenses and Notices** 打开本项目的 [GPL-3.0-only 全文](../LICENSE)。切换到「组件与第三方声明」可查看[界面控件和图标](COMPONENTS.md)、[预览人形](rig_assets/SOURCE.md)及[录像引擎依赖](../THIRD_PARTY_NOTICES.md)的来源和使用范围。窗口从随附文件读取原文，离线可查。

## 安装并启动

准备 Python 3.12 x64、Visual Studio Build Tools 的“使用 C++ 的桌面开发”及 Windows SDK。在仓库根目录打开 PowerShell，每次启动都可直接使用虚拟环境中的 Python。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install ".[capture,studio]"
.\studio\native\build.cmd
.\.venv\Scripts\python.exe -B -X utf8 studio/studio.py --check
```

构建步骤会生成 `studio/surface.dll`。如果未找到编译器，在 Visual Studio 的 x64 Native Tools 命令提示符中切到同一目录，再运行 `studio\native\build.cmd`。自检成功显示 `Skeleton 3D Studio ready`。自检只验证程序与视口能初始化，模型需单独检查。

请先阅读[模型来源与使用条件](../THIRD_PARTY_NOTICES.md)。使用 **Lite** 时，可按下面的命令从 Google 下载并核对三个任务文件。已有文件时脚本只检查大小和 SHA-256。准备好依赖及模型后，转换和出片均在本机完成。

```powershell
.\.venv\Scripts\python.exe tools/fetch_model.py --full models
.\.venv\Scripts\python.exe -B -X utf8 studio/studio.py
```

## 选择模式

| 模式 | 需要放在仓库根目录 `models/` 中的文件 |
| --- | --- |
| Lite | `pose_landmarker_full.task`、`hand_landmarker.task`、`face_landmarker.task` |
| Native | `hand_landmarker.task`、`face_landmarker.task`，另需自备授权的 `detector.onnx`、`rtmw.onnx`、`instanthmr-medium.onnx`、`mhr-body.onnx` |

若 Lite 文件齐全而 Native 文件有缺失，启动后会自动选中 Lite。**Model Manager** 会显示所有已知文件的 SHA-256 核对结果。仅使用 Lite 时，四个 ONNX 可以缺省，依赖检测器的 **Find person** 会停用。各文件的预期摘要见 [studio_paths.py](studio_paths.py)。Native 的腕部局部重建和遮挡肢体复核需要重新转换原片才能获得新的观测。

默认工程目录为 `$HOME\Skeleton3DStudio\projects`。需要更换模型或应用数据目录时，在启动前设置以下环境变量。路径可以包含中文或空格。

```powershell
$env:SKELETON_STUDIO_MODELS = "$HOME\Motion\models"
$env:SKELETON_STUDIO_HOME = "$HOME\Motion\Studio"
```

## 转换和回放

1. 按 Ctrl+O 或拖入单人全身录像。建议使用光线充足、鞋底清楚的恒帧率录像。
2. 选 **Lite** 或 **Native**，点击 **Reconstruct 3D**。每次生成单独的结果目录。Eco 最多使用四个逻辑处理器。
3. 按空格播放或暂停，左右方向键逐帧查看。拖动三维视口旋转，双击恢复全身视角。关闭 **Follow Actor** 可在固定镜头观察身体和手脚。
4. 结合原片检查脚下圆圈。青色代表人物左脚，橙色代表右脚。锁定和触地依据估计的支撑与鞋底高度。右击脚轨调整区间，点击 **Apply Correction**。固定水平机位可用 Strong，俯拍或机位不明可用 Conservative。
5. Ctrl+S 保存 `.sk3d` 工程。Ctrl+Shift+O 重开工程或结果目录中的 `take.json`。移机时一并保留原片与完整结果目录。**Relink Project** 可重选同一视频。工程含本机路径和个人动作数据，请勿提交到公开仓库。

**File** 菜单可导出 BVH、NPZ、FBX 或静音对照 MP4。FBX 需要本机 Blender，程序先从 PATH 查找，也可在弹窗中选择。双倍帧率 MP4 保留原片时长和原始姿势，在相邻有效姿势间生成三维补间。遇到切镜、换人和短缺测时会保持原姿势。**Native Stage** 依赖[受支持的角色原工程](../tools/native/render_local_dance_avatar.py)和 Blender，走完整录像的角色绑定与布料流程，不使用中性人形的预览裁切。

## 速度与动作校正

在 Windows 上，Native 根据可用处理器、内存及视频尺寸自动选择并行度，最多 10 个工作线程。按原帧顺序关联人物并写入结果。Eco、Lite 和资源不足的情况沿用串行提取。要对照串行结果，启动前在 PowerShell 设置 `$env:SK3D_SERIAL = '1'`，恢复自动选择用 `Remove-Item Env:SK3D_SERIAL`。并行运行的 `take.json` 记录线程数和阶段用时。

使用 Native 和 Strong 复看快速转腕或跳跃时，保留完整复核，先在固定视角看清锁脚和站姿。已有工程重开时会按所选模式重新解算。只有原来保留的观测能参与校正，重新提取才会运行新的视频处理流程。长时间全身失锁或手脚相互遮挡时仍需检查原片。

## 只运行转换

在仓库根目录执行以下命令。将 `clip.mp4` 改成你的视频路径，输出目录必须尚未创建。将 `--lite` 换成 `--review-limbs` 即使用 Native 并复核遮挡肢体。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 studio/worker.py clip.mp4 outputs/take --lite
.\.venv\Scripts\python.exe -B -X utf8 studio/studio.py --check outputs/take/take.json
.\.venv\Scripts\python.exe -B -X utf8 studio/studio.py outputs/take/take.json
```

带 `take.json` 的自检还会尝试加载原片、求解骨骼并验证画面和网格在同一帧显示。单目深度、遮挡后指向和实际支撑仍有误差。请参阅[评估结果](../docs/studio-validation.md)。
