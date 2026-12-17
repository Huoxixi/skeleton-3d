# Changelog

## [0.3.0](https://github.com/Huoxixi/skeleton-3d/releases/tag/v0.3.0) · 2026-12-17

- 新增 `skeleton-capture` 和 v2 动作格式。整段视频按同一时间轴提取身体、掌面、逐指、六路表情和足部支撑。保留 v1 入口。
- 提供默认 MediaPipe 和可选 RTMW / InstantHMR 输入，模型文件分开取得。新增腕部复核、局部手指跟踪、眼睑连续性和足部短缺口处理。
- 通用 Blender 导出支持 30 根指骨、形态键和按实际蒙皮顶点计算的垂直贴地。加入可生成的详细测试人形和工程复开检查。
- 发布原生舞台绑定、碰撞、布料、运镜、补帧、署名合成、原声复制及帧时钟核验工具。绑定专用脚本与通用流程的适用条件见[详细说明](docs/full-capture.md)。
- 补齐第三方声明和许可文件。录像、声音、角色资产、权重和个人轨迹继续由使用者自行保管。

## [0.2.0](https://github.com/Huoxixi/skeleton-3d/releases/tag/v0.2.0) · 2026-12-17

首次将单人视频动捕和 Blender 重定向作为正式 Release 发布，包含 12 月 7 日进入主分支的视频流程。

- 从视频提取带时间戳和缺测标记的 23 点动作，复用到多套 FK 骨架。新增 `skeleton-mocap` 命令及可选的 `--model-sha256` 校验。
- `tools/demo.py` 生成合成动作和蒙皮人形，导出并复开工程。模型下载独立运行并核验 SHA-256。
- 清理研究接口对未发布配置的依赖。调用 `LiveAvatarDecoder` 时传入 `SpatialRig`，离线研究函数接收显式 `decoder=`。视频 CLI 参数保持兼容。
- 增加安装包许可元数据、Apache-2.0 原文、第三方署名、测试、文件检查和中英文说明。

## [0.1.0](https://github.com/Huoxixi/skeleton-3d/tree/v0.1.0) · 2026-12-03

公开导入三维估计和角色驱动研究模块。该标签早于视频动捕流程。
