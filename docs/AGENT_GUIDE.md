# 让 AI 助手运行 Skeleton 3D Studio

[English](AGENT_GUIDE.en.md) · [给 AI 的可复制指令](../README.md#让-ai-帮你安装和使用) · [工作台操作](../studio/RUN.md) · [模型与许可](../THIRD_PARTY_NOTICES.md)

面向可以读写本机文件、执行命令的 AI 助手。以下命令用于 **Windows x64、PowerShell、Studio 0.2.15**。在包含 `pyproject.toml`、`studio/`、`src/` 和 `tools/` 的源码根目录运行。同一次任务沿用同一个终端，切换终端后重新设置路径变量。

| 用户要做什么 | 执行范围 |
| --- | --- |
| 安装、启动 | 先检查环境，按需安装，核对模型后打开工作台 |
| 把新视频转成动作 | 复用可用环境，核对模型，执行转换、验证和回放 |
| 打开或导出已有工程 | 确认 Studio 能启动，直接跳到[重开和导出](#重开和导出) |

只处理用户指定的视频。原片、姿态数据和带路径的日志留在本机。保留用户已有模型、工程、设置和未提交改动。命令失败时先定位原因，避免覆盖原结果或切换到用户未选择的模式。

## 检查现有环境

已打开源码时直接使用。没有源码时，在用户的工作目录执行 `git clone https://github.com/Huoxixi/skeleton-3d.git`，再进入新目录。独立的命令行 wheel 不含 Studio。旧版 ZIP 中若没有这份指南，可从 [main 分支](https://github.com/Huoxixi/skeleton-3d/blob/main/docs/AGENT_GUIDE.md)阅读，先确认所用版本。

```powershell
Get-Location
Get-PSDrive -PSProvider FileSystem | Select-Object Name, Free
Get-CimInstance Win32_ComputerSystem | Select-Object NumberOfLogicalProcessors, TotalPhysicalMemory
Get-Command py, python, uv -ErrorAction SilentlyContinue
Get-Item -LiteralPath .\.venv\Scripts\python.exe, .\studio\surface.dll -ErrorAction SilentlyContinue
Get-Item Env:SKELETON_STUDIO_HOME, Env:SKELETON_STUDIO_MODELS -ErrorAction SilentlyContinue
```

已有虚拟环境时，用它的实际路径替换下方示例。新环境建好后也要执行这项检查。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -B -c "import struct,sys; print(sys.executable, sys.version); assert sys.version_info[:2] == (3,12) and struct.calcsize('P') == 8"
if ($LASTEXITCODE -ne 0) { throw 'Expected Python 3.12 x64' }
```

Studio 使用 CPU。检查源码盘、模型盘和结果盘的剩余空间。预览组件需要 Visual Studio Build Tools 中的「使用 C++ 的桌面开发」和 Windows SDK。若已安装且启动检查通过，跳过安装和编译。

## 安装和启动

**仅新建环境时选择下面一种方式。** 已有 `.venv` 时先检查版本和依赖。若与本项目不兼容，另选空目录并在后续命令中同步替换路径。

常规安装使用 Python 3.12 x64 和 pip。

```powershell
if (Test-Path -LiteralPath .venv) { throw 'Inspect the existing environment first' }
py -3.12 -m venv .venv
if ($LASTEXITCODE -ne 0) { throw 'Environment creation failed' }
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install ".[capture,studio]"
if ($LASTEXITCODE -ne 0) { throw 'Package installation failed' }
& $python -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency check failed' }
```

当 `py -3.12` 找不到已安装的解释器，但本机有 uv 和可用的 3.12 x64 时，填入该解释器的真实路径。依赖都在 uv 缓存中时，可在 `uv venv` 和 `uv pip install` 后加 `--offline`。

```powershell
if (Test-Path -LiteralPath .venv) { throw 'Inspect the existing environment first' }
$py312 = 'D:\Tools\Python312\python.exe'
uv venv --python $py312 .venv
if ($LASTEXITCODE -ne 0) { throw 'Environment creation failed' }
$python = '.\.venv\Scripts\python.exe'
uv pip install --python $python ".[capture,studio]"
if ($LASTEXITCODE -ne 0) { throw 'Package installation failed' }
uv pip check --python $python
if ($LASTEXITCODE -ne 0) { throw 'Dependency check failed' }
```

缺少 `studio/surface.dll` 或需要为当前源码重建时，先保存工程，待占用该文件的 Studio 关闭后再编译。若找不到编译器，检查上面的 C++ 组件和 SDK，可在 x64 Native Tools 环境中重试。

```powershell
.\studio\native\build.cmd
if ($LASTEXITCODE -ne 0) { throw 'Renderer build failed' }
```

检查程序能否离屏初始化。

```powershell
& $python -B -X utf8 studio/studio.py --check
if ($LASTEXITCODE -ne 0) { throw 'Studio startup failed' }
```

输出 `Skeleton 3D Studio ready` 表明窗口和视口可以初始化。接下来单独检查模型。

## 核对模型

优先采用现有 `SKELETON_STUDIO_MODELS`，默认为仓库根目录下的 `models/`。以下命令只读文件，并按[当前版本清单](../studio/studio_paths.py)计算 SHA-256。

```powershell
$python = '.\.venv\Scripts\python.exe'
$modelDir = if ($env:SKELETON_STUDIO_MODELS) {
    $env:SKELETON_STUDIO_MODELS
} else {
    Join-Path (Get-Location).Path 'models'
}
@'
import hashlib, sys
sys.path.insert(0, 'studio')
from studio_paths import MODELS, MODEL_HASHES, expected_models
print(MODELS)
for name, expected in MODEL_HASHES.items():
    path = MODELS / name
    status = 'missing'
    if path.is_file():
        with path.open('rb') as f:
            status = 'OK' if hashlib.file_digest(f, 'sha256').hexdigest() == expected else 'MISMATCH'
    modes = [m for m in ('Lite', 'Native') if name in expected_models(m == 'Native')]
    print('/'.join(modes), name, status)
'@ | & $python -B -X utf8 -
if ($LASTEXITCODE -ne 0) { throw 'Model inspection failed' }
```

- **Lite** 需要姿态、手部和面部三个 `.task` 文件。所需行全为 `OK` 即可使用。若缺文件，在确认用户允许下载且适用[模型条件](../THIRD_PARTY_NOTICES.md)后，执行下面的获取命令。已有文件会先校验。
- **Native** 需要手部、面部两个任务文件及四个 ONNX，具体名称见[模式表](../studio/RUN.md#选择模式)。这四个文件需由用户提供有使用权的版本。明确报告缺少的名称和目录。下方命令只获取 Lite 文件。
- 遇到 `MISMATCH`，保留原文件，检查目录与模型版本。需要改路径时只在当前终端设置 `$env:SKELETON_STUDIO_MODELS`，然后重新运行检查。

```powershell
& $python -B -X utf8 tools/fetch_model.py --full $modelDir
if ($LASTEXITCODE -ne 0) { throw 'Lite setup failed' }
```

只需打开工作台时运行下一行。进行后台转换时跳过这一步。

```powershell
& $python -B -X utf8 studio/studio.py
```

## 转换新视频

将示例路径换成用户的单人原片，保留引号。不要把首页已并排的对照视频当成单人输入。根据用户选择，将 `$mode` 设为 `Lite` 或 `Native`。Native 在这里启用遮挡肢体复核。资源紧张时可在命令末尾加 `--eco`。输出父目录可以存在，每次转换使用全新子目录。

```powershell
$clip = (Resolve-Path -LiteralPath 'D:\Videos\my clip.mp4' -ErrorAction Stop).Path
$mode = 'Lite'
$root = if ($env:SKELETON_STUDIO_HOME) {
    $env:SKELETON_STUDIO_HOME
} else {
    Join-Path $HOME 'Skeleton3DStudio'
}
$parent = Join-Path $root 'projects'
New-Item -ItemType Directory -Path $parent -Force -ErrorAction Stop | Out-Null
$take = Join-Path $parent ([guid]::NewGuid().ToString('N'))
$flags = switch ($mode) {
    'Lite'   { '--lite' }
    'Native' { '--review-limbs' }
    default  { throw 'Choose Lite or Native' }
}
& $python -B -X utf8 studio/worker.py $clip $take $flags
if ($LASTEXITCODE -ne 0) { throw "Capture failed in $take" }
```

等待进程正常退出。查看 `@studio` 进度事件。失败时保留报错和已有文件，修复原因后换新目录再跑。输出目录已存在时，先检查是否为可重开的工程。

## 验证结果

延续上一步的 `$take`。核对四个文件、三遍处理的帧数和跟踪覆盖。再让 Studio 加载原片并确认视频和三维网格能显示在同一帧。

```powershell
foreach ($file in 'take.json','motion.json','review.json','performance.npz') {
    $item = Get-Item -LiteralPath (Join-Path $take $file) -ErrorAction Stop
    if ($item.Length -eq 0) { throw "Empty file: $file" }
}
$project = Join-Path $take 'take.json'
$info = Get-Content -LiteralPath $project -Raw -Encoding UTF8 | ConvertFrom-Json
if ($info.frames -lt 1 -or $info.passes.Count -ne 3 -or
    @($info.passes | Where-Object { $_ -ne $info.frames }).Count -ne 0) {
    throw 'Unexpected frame counts'
}
if ($info.audit.body_frames -lt 1) { throw 'No tracked body' }
$info | Select-Object backend, frames, fps, elapsed, passes
Write-Output "Tracked frames: $($info.audit.body_frames) / $($info.frames)"
& $python -B -X utf8 studio/studio.py --check $project
if ($LASTEXITCODE -ne 0) { throw "Preview check failed: $project" }
Write-Output $project
```

报告实际模式、有效身体帧数与总帧数、`elapsed` 提取秒数、`take.json` 完整路径和重开结果。跟踪有缺口时说明缺失帧数。重开检查只验证加载和同步显示，动作幅度、手指姿态和脚底滑动还需对照原片回看。

## 重开和导出

刚完成转换时直接沿用 `$project`。用户提供已有 `.sk3d` 或 `take.json` 时，设置 `$python` 后执行下面两步。原片移动时用 **Relink Project** 关联同一段视频。移机时保留原片、完整结果目录和另存的工程。

```powershell
$project = (Resolve-Path -LiteralPath 'D:\Motion\project.sk3d' -ErrorAction Stop).Path
& $python -B -X utf8 studio/studio.py --check $project
if ($LASTEXITCODE -ne 0) { throw 'Project check failed' }
```

用户需要交互回看时启动窗口。空格播放或暂停，方向键逐帧检查。正常打开后窗口会保持运行。

```powershell
& $python -B -X utf8 studio/studio.py $project
```

在 **File** 菜单导出 BVH、NPZ、FBX 或静音对照 MP4。FBX 需要 Blender。批量绑定自备角色时，使用 [Blender 命令和骨架映射](../README.md#命令行与-blender)，直接复用本次的 `motion.json`。检查实际导出文件和所选时长，再告诉用户文件位置。只生成了工程时，明确说明尚未导出视频。
