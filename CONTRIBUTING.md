# Contributing / 参与开发

请先用 [README](README.md) 的合成示例复现问题。一般错误可提交 Issue，安全问题请走[私密报告](SECURITY.md)。欢迎用中文或英文描述复现命令、适用平台、实际行为和预期行为。

## 开发与测试

在仓库根目录创建并激活 Python 3.12 虚拟环境后运行以下命令。测试会比对已安装模块与源码，改过源码请先重装。

```sh
python -m pip install ".[capture]"
python -X utf8 -m unittest discover -s tests -v
python -m pip check
skeleton-capture --help
skeleton-mocap --help
```

用 `python tools/demo.py --out output/check` 检查 Blender 导出。需要时指定 `--blender`。提交前暂存本次文件并运行 `python tools/check_public_tree.py`。文件检查只检查暂存快照的路径、大小、编码及常见敏感模式，仍需人工核对来源、权限和内容。

## 提交边界

- 保留输入时间戳、缺测标记与不覆盖已有输出的行为。性能或精度主张请提供可复现实验条件和局限。
- 只提交有权贡献的代码和合成测试。记录借用代码的作者、位置、版本、许可与改动。贡献默认沿用对应文件的许可证。
- Studio 使用固定摘要的 CC0 衍生中性人形。只有这个审核过的静态网格可作为 NPZ 入仓。桌面版的编译与运行见 [Studio](studio/RUN.md)。
- 禁止提交私人路径、凭据、原始影像、角色、权重、动作缓存和 Blender 工程。发日志前请脱敏。
- 讨论聚焦可复现的行为，尊重参与者和出镜者的隐私。

Please submit small, reproducible changes with tests. Use synthetic inputs only.
Preserve license notices, document upstream sources, and remove personal data
and credentials from examples and logs.
