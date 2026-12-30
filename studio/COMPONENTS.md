# Studio 组件来源与改动

Studio 0.2.15 随 Skeleton 3D 源码发布。整体许可为 [GPL-3.0-only](../LICENSE)。下列组件保留各自的许可和署名。安装方法见[从源码运行](RUN.md)，另行安装的库及模型见[第三方说明](../THIRD_PARTY_NOTICES.md)。

## STUDIO-UI-001　RGB MoCap 桌面控件

采用 [toyxyz/toyxyz_RGBMocap](https://github.com/toyxyz/toyxyz_RGBMocap/tree/02d07f104cec54d2896d242fb2f6acb262263ecd) 的部分界面源码，固定提交 `02d07f104cec54d2896d242fb2f6acb262263ecd`。Copyright (c) 2026 RGB MoCap contributors，原作代码适用 [MIT 许可](licenses/RGB-MoCap-LICENSE.txt)。

* [rgb/](rgb/) 源自上游 `mocap/`。保留单人原片视图、视口相机、地面网格、脚下接触圈、时间轴及编辑控件，裁去不使用的后端接口，改用系统字体。界面设置使用 Studio 自己的数据目录。Studio 的 [Stage](viewport.py) 负责调用本地渲染器绘制中性人形和骨骼，并把分脚圈定位到变形后的鞋底。
* [assets/icons/](assets/icons/) 保留上游同路径的 `check.svg`、`pause.svg` 和 `play.svg`。三个图标仅含 SVG 路径，已核对原文件。字体、示例视频、模型权重及专用角色均未随附。
* [上游第三方声明](licenses/RGB-MoCap-THIRD_PARTY_NOTICES.md) 按原文保留，文中的相对路径指向[上游源码树](https://github.com/toyxyz/toyxyz_RGBMocap/tree/02d07f104cec54d2896d242fb2f6acb262263ecd)。声明列出的可选后端有各自的许可，Studio 使用本仓库的录像引擎。

## STUDIO-RIG-001　中性预览人形

[neutral.npz](rig_assets/neutral.npz) 由 [MakeHuman Community 的 CC0 基础数据](rig_assets/SOURCE.md) 离线生成，包含静态网格、骨架与蒙皮权重。附有[生成脚本](tools/make_neutral.py)及输入清单。已用相同基础数据重建并核对 SHA-256。

## 真人动作对照

[首页预览](../docs/images/jumping-jacks.webp)和[高清 MP4](../docs/images/jumping-jacks.mp4)均取自 Paul Sandburg Fitness 于 2020 年发布的 [Jumping Jacks](https://www.youtube.com/watch?v=GcfADxQr0kI)。[Wikimedia Commons 文件页](https://commons.wikimedia.org/wiki/File:Jumping_Jacks-GcfADxQr0kI.webm)标注 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。保留作者署名，作者未参与本项目，示例不表示其推荐本软件。

- **原片。** 从 1920 × 1080 的视频取连续 256 帧，在横向第 640 至 1599 像素处固定裁成 960 × 1080，保留全高。将这段录像直接送入 Studio。两栏均展示原文件中从零计数的第 389 至 577 帧，约 12.98 至 19.29 秒。
- **生成。** 使用公开版 [Studio 0.2.15](https://github.com/Huoxixi/skeleton-3d/tree/studio-v0.2.15) 的 Native 模式、遮挡肢体复核、Strong 校正与 Normal 自动脚锁。右侧用中性人形和固定正面机位渲染，开启骨架和锁脚圈。未手调姿势、补帧或变速。
- **播放。** 逐帧并排、缩放、静音并加上栏名和署名。MP4 共 189 帧，1728 × 1044，帧率为 30000/1001。WebP 保留相同的 189 帧。此例便于查看手脚开合节奏，快速腾空的高度和手指姿态仍有偏差。

**Recording and settings.** The example uses a muted 6.31-second excerpt of the credited footage, cropped to the full-height central subject and resized. We added labels and paired each frame with its automatic Native reconstruction using limb review, Strong correction and Normal foot locks. The camera stays fixed. All 189 poses play at source speed, with no manual edits or interpolation. Jump height and finger poses remain approximate.

## 合成动作演示

[工作台截图](../docs/images/studio-workspace.png)和[视口动画](../docs/images/studio-motion.gif)使用上述中性人形和 Studio 视口。示例由程序生成 180 帧抬臂、转身和交替抬脚的姿势及脚锁区间，截图展示第 89 帧。动图左侧固定视角，右侧转动相机并显示骨骼。两侧使用同一条合成动作。

## 本地渲染器

[surface.cpp](native/surface.cpp) 和 [build.cmd](native/build.cmd) 是本项目的 GPL-3.0-only 源码。Windows x64 上执行 `studio\native\build.cmd`，用 MSVC 编译 `studio/surface.dll`，供 Stage 逐帧调用 `skin` 和 `surface`。编译产物留在本机。已在 Windows x64 上验证编译、动态库加载及 Qt 离屏绘制。
