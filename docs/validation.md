# v0.2.0 验证范围

2026-12-17 在 Windows x64 上使用 Python 3.12.14、PyAV 16.1.0、MediaPipe 0.10.32、Blender 5.2.4 LTS 完成以下检查。模型为 Google Pose Landmarker Full float16 v1，SHA-256 见 [下载脚本](../tools/fetch_model.py)。

| 检查 | 输入及方法 | 结果 |
| --- | --- | --- |
| 安装包 | 在隔离环境安装后运行 [单元测试](../tests/test_release.py) | 11 项通过，覆盖模块导入、许可文件、缺测与时间戳、已有输出保护等 |
| 真实视频 | [MOTION-004](外部资料采用记录.md) 的一段正面深蹲，15 FPS，逐帧对比解码时间戳 | 476/476 帧有双肩双髋观测，帧时刻与原片相对时间一致 |
| 复用动作 | 两套自制几何人形，第二套臂长为第一套的 80%。分别输出 30 与 60 FPS | 每套驱动 14 根骨骼、56 条四元数分量曲线。每条 476 个关键点，结束于第 951 和 1901 帧，原始角色校验值不变 |
| 合成演示 | [程序生成抬臂动作](../examples/make_demo_motion.py)，不使用真人或模型 | 61 个样本，30 FPS，复开工程后首帧、中间帧、末帧能检出网格位移 |

[复开检查](../tests/verify_blend.py)核对动作文件摘要、各曲线的采样数、每个关键点时刻和有限数值，并抽样检查蒙皮位移。输出帧率改变的是时间轴刻度。两次导出复用同一段录像，仅算一个真实样本。该验证不提供关节真值误差或跨人物精度结论。仓库仅附合成示例生成程序。

## 研究接口

`motion_cli.py` 提取视频动作，`tools/retarget_blender.py` 在 Blender 内运行。另一个独立的 [二维关键点入口](2d-cli.md) 使用不同的数据格式。

其余 `avatar_*`、`live_*`、`offline_avatar_sequence` 及手部、时间窗和深度辅助模块保留为研究代码。使用 `LiveAvatarDecoder(rig)` 需自己传入 VRM 1 坐标系的 `SpatialRig`，各骨骼提供 `parent`、`offset`、`bind_quat`。离线研究函数需传入 `decoder=`。图像辅助函数使用 OpenCV。视频 CLI 不要求私有角色或实验配置。模块可导入只验证依赖完整性。
