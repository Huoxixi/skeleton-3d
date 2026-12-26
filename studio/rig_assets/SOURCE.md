# 中性人形与重建方法

**STUDIO-RIG-001**　[MakeHuman Community MPFB 2 核心数据](https://github.com/makehumancommunity/mpfb2/tree/30c159e4632ce72a6c0c6ec9650987cf432608cc/src/mpfb/data) 固定在提交 `30c159e4632ce72a6c0c6ec9650987cf432608cc`。HM08 的 `base.obj` 文件头列出作者 Data Collection AB、Joel Palmius、Jonas Hauquier，2020 年 9 月以 [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) 释出。参见[核心数据许可说明](https://static.makehumancommunity.org/mpfb/faq/can_i_sell_models.html)。

[生成脚本](../tools/make_neutral.py) 提取体表、眼球与关节位置，混合六份成人基础体型和两份运动体型，重塑训练服轮廓并独立生成骨架和蒙皮绑定。生成的 `neutral.npz` 沿用 CC0，含 13,524 个顶点、27,036 个三角面、62 个关节，每个顶点最多四个蒙皮权重。它不含动作记录、MPFB 程序、贴图、专用角色或 SMPL 模型数据。

## 可选重建

运行 Studio 可直接使用随附的 `neutral.npz`。若要核查生成过程，从上述版本的 `src/mpfb/data/` 取下列九个文件，保留文件名，放在同一个 `hm08` 目录中。

| 目录 | 文件 |
| --- | --- |
| `3dobjs/` | `base.obj` |
| `targets/macrodetails/` | `african-female-young.target.gz`、`asian-female-young.target.gz`、`caucasian-female-young.target.gz` |
| `targets/macrodetails/` | `african-male-young.target.gz`、`asian-male-young.target.gz`、`caucasian-male-young.target.gz` |
| `targets/macrodetails/` | `universal-female-young-maxmuscle-averageweight.target.gz`、`universal-male-young-maxmuscle-averageweight.target.gz` |

在仓库根目录使用已安装 NumPy 的 Python 执行以下命令，输出到单独的目录以保留原件。

```powershell
python studio/tools/make_neutral.py hm08 --out build/neutral.npz
Get-FileHash build/neutral.npz, studio/rig_assets/neutral.npz
```

脚本打印每份输入的 SHA-256。2026-12-26 本机离线重建和随附文件的 SHA-256 均为 `4152fe9a2ae933c9b265c3dfaccc6f59c93033a7afb4459cb2cfd7a4205a2ea6`。不同的数值库或压缩库版本可能影响输出字节。
