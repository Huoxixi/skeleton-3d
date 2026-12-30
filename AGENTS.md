# Skeleton 3D Studio

处理安装、视频动捕或导出时，先读[中文操作指南](docs/AGENT_GUIDE.md)。按用户指定的任务选步骤，已有环境和工程优先复用。

For installation, capture or export, start with the [English operating guide](docs/AGENT_GUIDE.en.md). Follow only the steps needed for the requested task.

- Studio runs from the full source tree on Windows x64. Start at the folder containing `pyproject.toml`. Check [studio/RUN.md](studio/RUN.md) and [model terms](THIRD_PARTY_NOTICES.md) for the current requirements.
- Use an isolated Python 3.12 environment. Preserve existing models, projects, settings and local edits. Keep recordings and generated data local unless the user explicitly asks to share them.
- For a new Studio capture, use `studio/worker.py` and a fresh output directory. To open an existing result, use `studio/studio.py` with its `take.json` or `.sk3d` file.
- Report which commands actually passed. Distinguish startup, model availability, capture, synchronized preview and exported files. Flag gaps in tracking.
- For source changes, see [CONTRIBUTING.md](CONTRIBUTING.md) and [CI](.github/workflows/ci.yml). Use synthetic fixtures in tests and keep private recordings, tracks and weights out of commits.
