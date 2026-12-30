# Running Skeleton 3D Studio with a local AI agent

[中文](AGENT_GUIDE.md) · [Copyable prompts](../README.en.md#install-and-use-studio-with-an-ai-agent) · [Studio controls](../studio/RUN.md) · [Model terms](../THIRD_PARTY_NOTICES.md)

For agents with access to local files and a terminal. These commands target **Windows x64, PowerShell and Studio 0.2.15**. Work from the source root containing `pyproject.toml`, `studio/`, `src/` and `tools/`. Run related commands in one shell or set the path variables again when switching shells.

| Request | What to do |
| --- | --- |
| Install and launch | Inspect the environment, install what is missing, check models and open Studio. |
| Capture a new recording | Reuse a working setup, verify the models, run capture and validate playback. |
| Open or export an existing project | Verify Studio starts, then go to [reopen and export](#reopen-and-export). |

Process only the requested clips. Keep recordings, motion data and logs containing paths local. Preserve existing models, projects, settings and local edits. Diagnose errors before retrying. Keep the requested mode and never overwrite an existing result.

## Inspect the environment

Reuse a checkout if available. Otherwise run `git clone https://github.com/Huoxixi/skeleton-3d.git` in the user's workspace and enter the new directory. The standalone CLI wheel omits Studio. For older source ZIPs without this guide, consult the [main branch copy](https://github.com/Huoxixi/skeleton-3d/blob/main/docs/AGENT_GUIDE.en.md) and check the version first.

```powershell
Get-Location
Get-PSDrive -PSProvider FileSystem | Select-Object Name, Free
Get-CimInstance Win32_ComputerSystem | Select-Object NumberOfLogicalProcessors, TotalPhysicalMemory
Get-Command py, python, uv -ErrorAction SilentlyContinue
Get-Item -LiteralPath .\.venv\Scripts\python.exe, .\studio\surface.dll -ErrorAction SilentlyContinue
Get-Item Env:SKELETON_STUDIO_HOME, Env:SKELETON_STUDIO_MODELS -ErrorAction SilentlyContinue
```

For an existing environment, substitute its interpreter below. Run the same check after creating an environment.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -B -c "import struct,sys; print(sys.executable, sys.version); assert sys.version_info[:2] == (3,12) and struct.calcsize('P') == 8"
if ($LASTEXITCODE -ne 0) { throw 'Expected Python 3.12 x64' }
```

Studio uses the CPU. Check available space on the source, model and output drives. The renderer build requires Visual Studio Build Tools with Desktop development with C++ and the Windows SDK. Skip installation and compilation when the current setup passes the startup check.

## Install and launch

**Choose one route for a new environment.** Inspect an existing `.venv` before any changes. For an incompatible environment, choose an unused directory and update all subsequent paths.

Use a standard 64-bit Python 3.12 installation and pip.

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

If the Python launcher misses an existing 3.12 x64 interpreter and uv is available, use its actual path below. With cached dependencies, add `--offline` after `uv venv` and `uv pip install`.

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

Build when `studio/surface.dll` is missing or the renderer needs rebuilding for this source version. Preserve unsaved work and wait for any Studio instance using the DLL to close. If the compiler cannot be located, check the C++ tools and SDK or retry in an x64 Native Tools environment.

```powershell
.\studio\native\build.cmd
if ($LASTEXITCODE -ne 0) { throw 'Renderer build failed' }
```

Check that the window and viewport initialize offscreen.

```powershell
& $python -B -X utf8 studio/studio.py --check
if ($LASTEXITCODE -ne 0) { throw 'Studio startup failed' }
```

`Skeleton 3D Studio ready` confirms startup. Model readiness is a separate check.

## Check models

Respect `SKELETON_STUDIO_MODELS` if set. It defaults to `models/` under the source root. This read-only check compares each file’s SHA-256 with the [versioned model list](../studio/studio_paths.py).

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

- **Lite** needs the pose, hand and face tasks. Each required line must say `OK`. When files are missing, use the command below if the user allows downloading and the [model terms](../THIRD_PARTY_NOTICES.md) are suitable. It verifies existing files.
- **Native** needs the hand and face tasks plus four separately licensed ONNX files listed in the [mode table](../studio/RUN.md#选择模式). Report exact missing names and directory. The downloader below fetches Lite files only.
- For `MISMATCH`, keep the file and check the path and model version. To change the model folder, set `$env:SKELETON_STUDIO_MODELS` in this session and run the check again.

```powershell
& $python -B -X utf8 tools/fetch_model.py --full $modelDir
if ($LASTEXITCODE -ne 0) { throw 'Lite setup failed' }
```

For an interactive launch, run the next line. Skip it for a background capture.

```powershell
& $python -B -X utf8 studio/studio.py
```

## Capture a new recording

Substitute the user's single-person source clip, keeping the quotes. The README comparison already contains two views and is unsuitable as single-person input. Set `$mode` to `Lite` or `Native` as requested. Native enables occluded limb review here. Append `--eco` to the worker command to limit resource use. Create only the parent folder. Each run needs a new result directory.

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

Monitor `@studio` events and wait for the process to exit. If it fails, preserve the error and partial files. Resolve the cause and retry with a fresh directory. For a directory that already exists, check whether it contains a project to reopen.

## Verify the result

Keep `$take` from capture. Check four files, frame counts for all three passes and tracking coverage. Ask Studio to load the source and present the video and 3D mesh at the same frame.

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

Report the backend used, tracked and total frames, extraction time in seconds from `elapsed`, full path to `take.json` and the reopen result. Flag missing frames. The reopen check establishes synchronized display at a frame. Review motion range, finger poses and foot sliding against the video separately.

## Reopen and export

For a fresh capture reuse `$project`. For an existing `.sk3d` or `take.json`, set `$python` and supply the path below. If the source moved, use **Relink Project** with the same recording. Keep the source, complete result folder and saved project together.

```powershell
$project = (Resolve-Path -LiteralPath 'D:\Motion\project.sk3d' -ErrorAction Stop).Path
& $python -B -X utf8 studio/studio.py --check $project
if ($LASTEXITCODE -ne 0) { throw 'Project check failed' }
```

For interactive review, launch Studio. Use Space to play or pause and the arrow keys to step through frames. The window stays open until closed.

```powershell
& $python -B -X utf8 studio/studio.py $project
```

Use **File** to export BVH, NPZ, FBX or a silent comparison MP4. FBX needs Blender. For character retargeting, reuse the generated `motion.json` with the [Blender commands](../README.en.md#capture-fingers-expressions-and-foot-contact). Check the resulting file and selected duration before reporting a completed export. If only a project was generated, tell the user that no video has been exported yet.
