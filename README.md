# 3D 骨架

[下载源码 ZIP](https://github.com/Huoxixi/skeleton-3d/archive/refs/heads/main.zip) · [查看许可证](LICENSE)

如果你下载试用后觉得有帮助，欢迎在 GitHub 仓库右上角点个 ⭐ Star。

独立仓管理原有三维姿态拟合、角色绑定、骨长约束、手部细化和离线角色重定向。原仓修订和代码清单见 `SOURCE.json`。

本仓公开 3D 核心模块的源码。运行下面的命令需要另外取得并安装 `skeleton-pose-core==0.1.0`，该依赖目前由项目团队单独维护。

使用 Python 3.12。构建 `python -m pip wheel --no-deps .`。安装本仓 wheel 及 `skeleton-pose-core==0.1.0` 后，可执行 `python -m privacy_skeleton.pose_3d_cli observations.json --track person-1 --config configs/skeleton-temporal-3d-research.json --out poses.json`。

输入是共享 `pose-observation/v1` 帧数组。输出 `pose-3d/v1` 沿用原视频时钟和原图二维坐标。相对深度来自现有几何求解器，不作有标定的三维测量。没有合格观测的点保持为空。浏览器实时／录像工作台仍由原仓整合，角色模型、私有视频和实验结果各自受控存放。
