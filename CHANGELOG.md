# Changelog

## [0.2.0](https://github.com/Huoxixi/skeleton-3d/releases/tag/v0.2.0) · 2026-12-17

首次将单人视频动捕和 Blender 重定向作为正式 Release 发布，包含 12 月 7 日进入主分支的视频流程。

- 从视频提取带时间戳和缺测标记的 23 点动作，复用到多套 FK 骨架。新增 `skeleton-mocap` 命令及可选的 `--model-sha256` 校验。
- `tools/demo.py` 生成合成动作和蒙皮人形，导出并复开工程。模型下载独立运行并核验 SHA-256。
- 清理研究接口对未发布配置的依赖。调用 `LiveAvatarDecoder` 时传入 `SpatialRig`，离线研究函数接收显式 `decoder=`。视频 CLI 参数保持兼容。
- 增加安装包许可元数据、Apache-2.0 原文、第三方署名、测试、文件检查和中英文说明。

## [0.1.0](https://github.com/Huoxixi/skeleton-3d/tree/v0.1.0) · 2026-12-03

公开导入三维估计和角色驱动研究模块。该标签早于视频动捕流程。
