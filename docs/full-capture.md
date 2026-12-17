# 完整动捕与 Blender 工作流

从[快速开始](../README.md)生成 `take/motion.json` 和 `take/performance.npz`。选一个有权处理的恒定帧率单人片段，至少 3 帧，1–120 FPS，时间戳连续递增、尺寸固定。建议先试一段短片。流程会多次解码原片，期间请勿改动文件。画面过暗、遮挡、镜头切换或多人出现时可能缺测。

## 选择推理方式

默认 `skeleton-capture clip.mp4 --models models --out take` 使用 [Google 的三个任务模型](../tools/fetch_model.py)。Pose 提供三维身体估计，手模型按腕部匹配左右侧，每只脚只有一个脚尖观测。快转、远景手指和长时遮挡尤其需要回看。

`skeleton-capture clip.mp4 --models models --native --out take2` 使用原生录像流程的人员检测、RTMW-L 全身点和 InstantHMR 三维估计，再接同一套时间序列、手部、表情和足部处理。此模式面向已具备对应模型使用权的研究者。除手和脸的任务模型外，在同一目录自行准备下表文件。脚本在使用前验证完整 SHA-256，不会代为下载这四个文件。

| 文件 | 规格与来源 | 校验位置 |
| --- | --- | --- |
| `detector.onnx` | YOLOX 人体检测，640 方形，图内已完成抑制 | [NativeBody](../src/privacy_skeleton/body_capture.py) |
| `rtmw.onnx` | [RTMW-L 384×288 Cocktail14](https://github.com/open-mmlab/mmpose/blob/main/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-l_8xb320-270e_cocktail14-384x288.py)，133 点 | [NativeBody](../src/privacy_skeleton/body_capture.py) |
| `instanthmr-medium.onnx`、`mhr-body.onnx` | [InstantHMR 固定修订](https://huggingface.co/momolesang/InstantHMR/tree/fcde80ffe1181c946ef99251484c80083e8faede)，另有 SAM 许可及 medium 非商业限制 | [LiveHMR](../src/privacy_skeleton/live_hmr.py) |

前两项的名称和网络结构不足以确认文件版本，未经核对的同名导出可能不匹配。没有相应授权或版本时使用默认模式。两种输入精度可能不同。

原生模式可加 `--review-limbs` 尝试额外的几何筛选、扩框复核和旋转视角腿部重估。它会改变入选观测，`audit.rechecked_joints` 记录复核后重新接纳的关节，默认关闭。另加 `--review-data` 可保留本机复核用的 `review.json`，其中有源文件摘要、二维轨迹和人物编号。

## 看懂输出

- **身体**　`frames` 按原片相对时间排列。两种后端均按相机右、下、远的轴顺序提供局部估计。`poses` 是固定骨长解码、遮挡处理与时间稳定后的角色目标。单目数据不提供真实世界绝对位置。
- **手部**　每手 21 点经过腕周筛选、局部手模型融合、轮廓与双向光流核对。每侧 15 段指骨在掌面坐标中各有方向和权重。缺测时允许短时延续和渐退。查看 `native_hands`、`audit.hand_frames`（左、右）和 `bridged_hands`。有关键帧不保证手指清晰可见。
- **表情**　`face.values` 的列顺序见 `face.channels`。`observed` 表示该帧有可用脸部观测，`generated_blink` 单列自动补眨，`source_landmarks` 的 19 个原片参考点在缺测帧留空。输出是两眼共用的闭合量和嘴部、眉部驱动。
- **脚部**　`support`、`foot_evidence`、`foot_continuity` 记录支撑、腾空、鞋底方向、同人短缺口和切镜。用 `performance.npz` 回看双裁剪指点、鞋轴、脚点和背景相机移动。该文件须与同次导出的 JSON 配对，通用骨架只需 JSON。

这些轨迹可能用于识别出镜者。请把视频、JSON、NPZ、工程和缓存留在授权范围内。反馈问题时仅使用自己生成的合成数据。

## 映射指骨、脸和脚掌

自动匹配常用的 Mixamo 和项目语义骨骼名。显式传入 `--map` 时，除[必需的十根骨骼](../README.md#给自定义骨架填写映射)外，在同一 JSON 里完整列出要驱动的可选骨骼，包括 `head`、手掌、双脚和指骨。指骨名由 `left` 或 `right`、`thumb/index/middle/ring/little` 和 `1/2/3` 用下划线连接。手指应是相应手掌的子孙骨骼。请包含食指至小指的四根第一指骨，供掌面定向。

`--face-map face.json` 可为一个通道指定一个或多个形态键。只列出模型确实有的通道。目标网格需绑定同一骨架。

```json
{
  "blink": ["Blink_L", "Blink_R"],
  "open": "JawOpen",
  "smile": "Smile",
  "round": "Pucker",
  "brow_up": "BrowUp",
  "brow_down": "BrowDown"
}
```

通用导出以足骨及其后代权重合计至少 0.5 的顶点计算当前网格最低点，按支撑和腾空估计写入骨架 Z 位移。缺测时沿同一人物连续段保留前值。使用顶层骨架，先应用改变顶点数量的修改器。若希望自己控制地面或骨架带父级，加 `--no-ground`。此路径不锁定水平移动。用示例人形检查导出时运行以下命令。

```bash
blender --background --factory-startup --disable-autoexec --python-exit-code 1 animated.blend --python tests/verify_detail.py -- take/motion.json
```

## 原生舞台与出片

[tools/native](../tools/native) 保留了工作室流程中依赖具体绑定的 Blender 脚本。它们需要自备合法授权且对象名、骨骼、布料、网格拓扑与脚本匹配的本地工程。普通 FBX 或示例人形请走通用导出。角色作者为**很ying的哈呵**，既有素材要求非商业使用、作品署名和禁止二次配布。仓库不提供这些工程、贴图、模型或使用许可。

1. `render_local_dance_avatar.py` 中的 `PARTS` 列出三种绑定。用 Blender 后台载入可信工程并传 `--python tools/native/render_local_dance_avatar.py -- PROFILE NEW_DIR take/motion.json`，用实际预设名替换 PROFILE。保持 `--disable-autoexec --python-exit-code 1`。脚本重烘焙布料，写出 `editable.blend` 与原生帧。强化的发束让位、手指与衣袖接触、前后掌和双脚水平锚定只接在 `anon` 分支。足部复核不通过时查看 `foot-contact-review.json`。
2. 正交舞台可用 `render_stable_solo_dance.py -- --bounds bounds.npy --output portrait`。需提供每帧一行的全身像素包围框，顺序为左、上、右、下。生成的 `camera.npz` 交给 `render_dance_subframes.py -- --camera-path portrait/camera.npz --output half`。两个脚本都通过 Blender 的 `--python` 在同一个原生工程上分次调用。用 `--sole ROOT SHOE` 指定舞台根对象和鞋网格可复核中间帧贴地。
3. 局部复核时，普通 Python 运行 `tools/native/measure_dance_wrist_tracks.py clip.mp4 take/review.json wrist.npz`，在 Blender 用 `render_reviewed_dance_motion.py` 按秒段复查腕部与支撑。若第二次同片提取找回同一人的连续开头，`restore_solo_dance_opening.py` 接收两次的 `review.json` 作为 `--request` 与 `--recovery`，重烘焙开头。不要跨人或跨镜头补动作。
4. 以下示例用普通 Python 将 30 FPS 原帧与中间帧交错，最后一帧保持两次曝光。自备黑底亮字的授权署名图，画面右下角需留出位置。音频工具要求原片与渲染覆盖相同时段，直接复制首条音轨，输出 MKV。缺少中间帧时两条命令均省略 `--half half`，并将核验帧率改回 30。

```bash
python tools/native/assemble_solo_dance.py --native portrait/render --half half --source-fps 30 --credit credit.png --output silent.mkv
python tools/native/mux_audio.py silent.mkv clip.mp4 final.mkv
python tools/native/check_dance_frame_clock.py final.mkv --native portrait/render --half half --fps 60 --output timing.json
```

请检查帧数、时间戳偏差、错位与重复帧。导出目录均使用新路径。各流程验证程度见[实测记录](validation.md)。
