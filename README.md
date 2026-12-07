# 3D 骨架

从带时间戳的二维人体关键点序列估算相对三维姿态。输入和输出均为 JSON，适合将已有的二维姿态检测结果接到后续的三维分析流程。

[下载源码 ZIP](https://github.com/Huoxixi/skeleton-3d/archive/refs/heads/main.zip) · [查看许可证](LICENSE)

如果下载试用后觉得有帮助，欢迎在 GitHub 仓库右上角点个 ⭐ Star。

## 安装

使用 Python 3.12。命令行在 CPU 上运行，无需独立显卡。安装时需要联网下载 NumPy 和构建依赖。示例使用程序生成的二维关键点。

下载并解压 ZIP 后，在包含 `pyproject.toml` 的目录打开终端。也可用 `git clone https://github.com/Huoxixi/skeleton-3d.git` 下载源码，再进入 `skeleton-3d` 目录。

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
```

### macOS / Linux

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install .
```

## 跑通第一个示例

在同一个目录运行以下两条命令。第一条生成带有 `person-1` 的 8 帧合成二维骨架，第二条用仓库提供的参数估算三维姿态。

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe examples/make_demo.py observations.json
.\.venv\Scripts\python.exe -m privacy_skeleton.pose_3d_cli observations.json --track person-1 --config configs/skeleton-temporal-3d-research.json --out poses.json
```

**macOS / Linux**

```bash
./.venv/bin/python examples/make_demo.py observations.json
./.venv/bin/python -m privacy_skeleton.pose_3d_cli observations.json --track person-1 --config configs/skeleton-temporal-3d-research.json --out poses.json
```

用编辑器打开生成的 `poses.json`。顶层 `schema` 应为 `pose-3d/v1`，`track_id` 为 `person-1`，`frames` 包含 8 帧，`frame_id` 从 `0` 到 `7`。展开任一帧的 `joints`，例如 `left_shoulder`，即可查看 `[x, y, z]`。第 4 帧（`frame_id` 为 `3`）的 `right_wrist` 应为 `null`，前后帧仍有数值。

`x`、`y` 使用原图像素坐标，原点在左上角。`z` 是以每帧左髋为参考的相对深度，单位为像素等效值。`measured_3d: false` 表示深度来自模型估算。示例用于检验数据格式、求解和缺失点处理。

## 使用自己的数据

先用二维姿态检测工具提取各帧关键点并为同一个人分配稳定的 `track_id`，再按 `pose-observation/v1` 输出一个 JSON 帧数组。[示例生成脚本](examples/make_demo.py) 提供了完整的写法。

| 输入字段 | 填写方法 |
| --- | --- |
| `schema`、`clock`、`coordinates` | 分别填 `pose-observation/v1`、`source-video`、`image-pixels-x-right-y-down` |
| `frame_id`、`source_seconds` | 非负整数帧号与源视频秒数，两者都应严格递增 |
| `image_size` | `[图像宽度, 图像高度]`，单位为像素 |
| `provenance` | 记录模型名 `model`，以及模型参数与导出器的 `parameters_sha256`、`exporter_sha256`，SHA-256 以 64 位小写十六进制填写 |
| `people` | 当前帧人物数组。每个人提供唯一的 `track_id` 和带全部 COCO-17 键名的 `joints`，没有检测到人时可填 `[]` |
| `joints` 中的值 | 缺点填 `null`。有值时填写 `xy`、范围为 0 到 1 的 `score`、`kind` 和布尔值 `eligible`。`kind` 可填 `observed`、`derived` 或 `interpolated`。只有图像范围内的实际观测点可以标为 `eligible: true` |

把命令中的 `observations.json` 换成自己的文件，并把 `--track person-1` 改为目标人物的 ID。保留 `--config` 指向示例配置即可开始。路径包含空格时用双引号括起来。

## 常见问题

- **找不到 Python 3.12**。在 Windows 运行 `py -3.12 --version`，在 macOS 或 Linux 运行 `python3.12 --version`。安装后重新打开终端。
- **提示 `The requested track is absent`**。检查输入 `people` 中的 `track_id`，确认与 `--track` 完全一致。
- **提示 `FileExistsError`**。示例与 CLI 都会保护现有输出，重新运行时可改用新的输入、输出文件名。
- **提示 `no_current_body_and_leg_geometry`**。确认目标人物至少有一帧同时提供双肩、双髋，以及任意一侧的膝和踝，并将这些点标为合格观测。
- **输出中的关节为 `null`**。检查输入是否缺点、`eligible` 是否为 `false`，以及躯干和腿部是否有足够的观测点。此配置针对身体关节，眼、耳位置也会留空。

浏览器工作台、直接读取视频的姿态检测和 Blender 角色导出由原项目的集成层负责。本仓提供三维拟合、角色绑定和重定向等核心源码。公开命令行的入口是二维关键点 JSON，输出是相对三维姿态 JSON。

代码来源见 [SOURCE.json](SOURCE.json)，许可证和第三方组件信息见 [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
