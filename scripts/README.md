# 正式入口

`run_capture.py` 监督真实仿真采集，`export_dataset.py` 校验并冻结正式与独立重复记录，`render_rollout.py` 生成同步四画面视频。核心逻辑位于 `src/snake_vio/`；一次性脚本不进入本目录。

以下命令在 `workspace/code/` 执行。选择可用 GPU，再激活保留的正式环境；激活过程不安装依赖。

```bash
export SNAKE_NEWTON_GPU=0
export SNAKE_NEWTON_TASK_ROOT="$(cd .. && pwd)/scratch/capture_$(date -u +%Y%m%dT%H%M%SZ)_$$"
source environments/isaac_sim/activate_newton.sh
"$SNAKE_NEWTON_PYTHON" -B scripts/run_capture.py --mode environment \
  --last-output-file "$SNAKE_NEWTON_TASK_ROOT/environment.txt"
IFS= read -r ENVIRONMENT_ROLLOUT < "$SNAKE_NEWTON_TASK_ROOT/environment.txt"
```

## 俯仰推进和转向

```bash
"$SNAKE_NEWTON_PYTHON" -B scripts/run_capture.py --mode gait-check \
  --sequence configs/sequences/pitch_advance.yaml \
  --previous-environment "$ENVIRONMENT_ROLLOUT" \
  --last-output-file "$SNAKE_NEWTON_TASK_ROOT/advance.txt"
```

将配方改为 `pitch_turn_left.yaml` 或 `pitch_turn_right.yaml` 即分别使用统一几何 Yaw −0.05 或 +0.05 rad。角度是关节的相对角，不是整机航向。新 USD 的6个Yaw关节按实际轴向转换符号。Pitch 为 0.25 rad、0.5 Hz 的空间行波；完整适配结果保存于 rollout 的 `capture_config.yaml` 和 `model_adaptation.json`。

同一配方附加 `--physics-hz 2400` 进行时间步对照；默认 1200 Hz。附加 `--gait-control hold` 检查零位静止漂移；`--duration-s` 修改记录时长。每次调用创建新记录，不覆盖前一次结果。该模式是接触运动验证，不产生已验收的双目/IMU 数据集。

`--override-config` 接受当前 scratch 任务或 `configs/` 内的 YAML，只覆盖 `motion`、`simulation`、`record_sensors`；原文、SHA-256 和展开配置随记录保存，不能覆盖模型或验收阈值。长时运行显式设置 `--timeout-s`，它同时约束外层监督和内部记录阶段；相同正式契约各阶段保持同一值。完整时长以仿真时间为准。

## 新 USD 自由地面正式采集

`USDV2_ground_formal.yaml` 的显式契约为 `usd_v2_free_ground_capture_v1`：14 个刚体、13 个转动关节、`base_link` 传感器安装体、自由根和内部关节推进。其映射仍由 `usd_gait_adapter` 读取源 USD 并核验；原 URDF 仅作来源参照。

使用同一配方执行 `--capture-stage smoke`（14 秒）、`formal`（60 秒）、`repeat`（独立进程 60 秒）。正式阶段要求同代码、模型、运动和传感器契约的已通过冒烟；重复阶段还要求已通过正式记录。命令形式与下方 S03 示例一致，将配方替换为 `configs/sequences/USDV2_ground_formal.yaml`，所有阶段均显式传入足够的相同 `--timeout-s`。源码在采集期间变化会使门禁失败；诊断记录不能通过修改阶段标签取得正式资格。

该正式配方显式复用 `motion/pitch_heading.yaml`：Pitch仍为0.25 rad、0.5 Hz，Yaw由固定世界+X参考下的仿真头部姿态真值反馈修正。PI增益为0.4/0.02，滤波时间常数0.5秒，修正限幅±0.04 rad、限速0.02 rad/s，100 Hz观察、每物理步限速推进；不是IMU或VIO闭环。`motion.heading_feedback.enabled: false` 可关闭反馈。日志与离线校验覆盖完整观测、全部控制步重放和100 Hz实际命令缓冲区读回，实际运动仍由编码器和GT验收。

`pitch_commands.yaml` 提供60秒连续命令。首段直行参考在运行前固定为世界+X，转向段按方向及机体前进验收；转向后的直行参考在阶段开始因果锁定，停止段按已声明的末段速度/姿态门限验收。反馈按100 Hz采样保持，在转向和停止阶段禁用并限速回零，不改变转向段的原验收门限。精确阶段和分析窗口保存在展开配置中。

原生 SensorIMU 需要 Newton `body_qdd`，因此该契约使用 `deterministic_mode: not_guaranteed` 和启用 sensor stage 的 MJWarp。纯运动 `run_to_run` 结果与原生采集分别验收；独立重复按事先声明的容差检查完整 60 秒，不能称为位级确定性。

预热不计入正式记录。60 秒应包含每眼 1800 张原生 RGB、12000 条原生 IMU、6000 组实际关节状态、各 12000 条相机/IMU GT，以及 14×12000 条刚体 GT。时间戳由实际求解器 dt 与整数步生成，保存原生累计时钟、render 调用、IMU 刷新、加速度兼容层和每个物理步状态证据。640×480、50 mm 基线和安装参数仍为 synthetic；没有真实硬件标定。

导出入口对原始记录重新验证，再比较独立重复、暂存导出并由新进程读取归档源码和数据；全部通过才创建新冻结版本。旧四套数据集保持只读。WP4 的官方 S-VIO、轨迹输出和 ATE/RPE 验收单独跟踪。

## S04 / S05 / S06 的显式场景契约

以下配方使用 `usd_v2_free_ground_capture_v2`，共同继承原生采样和自由地面模型配置。配置存在不表示场景已通过；以对应实际 rollout 的完整验收、重复比较及冻结记录为准。

| 配方 | 预声明目标 |
| --- | --- |
| `S04_newton_formal.yaml` | 固定世界 +X、共同 5–57 秒窗口实际 COM 速度至少为当前稳定原生基线的 1.5 倍；周期推进、波形形变和原运动门限分别检查 |
| `S05_left_newton_formal.yaml` | 5–57 秒实际左转至少 +60°，持续机体前进；关闭直行 GT 稳向反馈 |
| `S05_right_newton_formal.yaml` | 5–57 秒实际右转至少 −60°，持续机体前进；关闭直行 GT 稳向反馈 |
| `S06_newton_formal.yaml` | 保持稳定运动、几何、标定、光照和曝光，仅降低原生墙面颜色对比；全帧纹理及曝光指标对照 |

速度 1.5 倍、转角 60°及低纹理数值规则是本轮新增目标，不是原任务书已有门限。S04 使用 0.30 rad、0.75 Hz Pitch；S05 通过同一已核验 Yaw 映射执行 −0.10/+0.10 rad 公共关节角。S04/S06 稳向控制仍显式使用仿真头部姿态真值，不是 IMU/VIO 闭环。

四条配方均从同一配方选择 `--capture-stage smoke/formal/repeat`，分别完整记录 14/60/60 秒。与上节正式采集命令相同，替换 `--sequence`；两次 repeat 分别启动独立进程，各使用原 formal 作为 `--previous-formal`。从 smoke 到全部 repeat 不修改运行源码、模型、展开配置或验收门限。v2 导出必须同时提供两个重复来源：

```bash
"$SNAKE_NEWTON_PYTHON" -B scripts/export_dataset.py "$FORMAL_OUT" \
  --repeat-rollout "$REPEAT_ONE_OUT" --repeat-rollout "$REPEAT_TWO_OUT" \
  --dataset-id "$NEW_DATASET_ID" --task-root "$SNAKE_NEWTON_TASK_ROOT/export"
```

v2 检查实际全身运动学与左右相机 GT，并将所需正常速度/纹理对照保存到归档。S06 对自然重复的像素内容仅作描述，仍严格要求完整且独立的原生采样/render 身份和源图文件；不能补帧。低纹理通过不表示 VIO 鲁棒性通过。

同一 v2 配方可显式降为带完整原生证据的诊断，用于短筛或耐久：

```bash
"$SNAKE_NEWTON_PYTHON" -B scripts/run_capture.py --mode gait-check \
  --sequence configs/sequences/S04_newton_formal.yaml --duration-s 120 \
  --previous-environment "$ENVIRONMENT_ROLLOUT" --timeout-s 14400 \
  --last-output-file "$SNAKE_NEWTON_TASK_ROOT/fast_endurance120.txt"

"$SNAKE_NEWTON_PYTHON" -B scripts/run_capture.py --mode gait-check \
  --sequence configs/sequences/S05_large_commands.yaml \
  --previous-environment "$ENVIRONMENT_ROLLOUT" --timeout-s 14400 \
  --last-output-file "$SNAKE_NEWTON_TASK_ROOT/large_commands170.txt"
```

诊断保留来源、时钟、原生流及全物理步加速度，但明确禁止冻结或通过改阶段标签升级为正式来源。170 秒连续配方提前声明直行、左转、恢复直行、右转、停止阶段及参考；两个转向分析窗口各 60 秒、各要求至少 60°。完整时长不能因墙钟成本缩短。

原生 IMU 带宽可用 `python -B -m snake_vio.evaluation.imu_bandwidth ROLLOUT --start-s 5 --end-s 57 --report NEW_REPORT.json` 做只读诊断。它比较全物理步加速度和实际 200 Hz 采样，保留原始数据，不生成滤波、移时或替换后的 IMU。

## 四画面回放

使用同一保留环境中的 MuJoCo/EGL、USD 读取库与系统 ffmpeg/ffprobe：

```bash
"$SNAKE_NEWTON_PYTHON" -B scripts/render_rollout.py \
  --rollout ../outputs/delivery_20261201T105653Z/rollouts/20261201T101744Z_pitch_advance_newton_868f28 \
  --stereo-source offline-gt \
  --egl-device 0
```

必须显式指定 rollout；默认 `--stereo-source native`，按同次采集图像的实际源时戳回放完整记录。可通过 `--start-s` / `--end-s` 裁剪，或 `--composite-only` 只保留四宫格。原生模式禁止改变帧率、重复引用源图像或补帧；缺少原生图像的历史记录必须显式选 `offline-gt`，仅此模式可以改变 `--fps`。`--output` 仅接受 `outputs/reports/` 下的新目录，`--task-root` 指定 `scratch/` 下的缓存目录；两者均默认生成独立 ID。

上排为斜上方与侧方第三人称视角，根据同次实际刚体 GT 插值渲染；默认下排逐帧使用同次原生左右 RGB。四路共用源仿真时戳，不重新推进物理。输出含四宫格与4路独立 MP4、帧来源时间表、相机位姿、输入哈希和 ffprobe 帧数/时长/PTS 检查。显式 `offline-gt` 版本在画面及清单中标明离线来源。视频验证和源运动/数据验收分开记录，源运动失败时仍可回放检查问题。

## S01 / S02 / S03 数据采集

每个任务只保留一个正式配方。下例展示 S03 的必要阶段；S01/S02 将配方改为 `S01_newton_formal.yaml` / `S02_newton_formal.yaml`。

```bash
"$SNAKE_NEWTON_PYTHON" -B scripts/run_capture.py \
  --sequence configs/sequences/S03_newton_formal.yaml --capture-stage smoke \
  --previous-environment "$ENVIRONMENT_ROLLOUT" \
  --last-output-file "$SNAKE_NEWTON_TASK_ROOT/smoke.txt"
IFS= read -r SMOKE_ROLLOUT < "$SNAKE_NEWTON_TASK_ROOT/smoke.txt"

"$SNAKE_NEWTON_PYTHON" -B scripts/run_capture.py \
  --sequence configs/sequences/S03_newton_formal.yaml --capture-stage formal \
  --previous-environment "$ENVIRONMENT_ROLLOUT" --previous-smoke "$SMOKE_ROLLOUT" \
  --last-output-file "$SNAKE_NEWTON_TASK_ROOT/formal.txt"
IFS= read -r FORMAL_ROLLOUT < "$SNAKE_NEWTON_TASK_ROOT/formal.txt"

"$SNAKE_NEWTON_PYTHON" -B scripts/run_capture.py \
  --sequence configs/sequences/S03_newton_formal.yaml --capture-stage repeat \
  --previous-environment "$ENVIRONMENT_ROLLOUT" --previous-smoke "$SMOKE_ROLLOUT" \
  --previous-formal "$FORMAL_ROLLOUT" \
  --last-output-file "$SNAKE_NEWTON_TASK_ROOT/repeat.txt"
IFS= read -r REPEAT_ROLLOUT < "$SNAKE_NEWTON_TASK_ROOT/repeat.txt"

"$SNAKE_NEWTON_PYTHON" -B scripts/export_dataset.py "$FORMAL_ROLLOUT" \
  --repeat-rollout "$REPEAT_ROLLOUT" --dataset-id 新的唯一数据集ID \
  --task-root "$SNAKE_NEWTON_TASK_ROOT"
```

三个阶段默认分别为 10 / 60 / 10 秒；`--duration-s` 仍受阶段限制。S03 前置环境、同合同冒烟和正式采集门禁不变。历史冻结包保持原标定；当前配方是50 mm双目版本，不代表已重新冻结。

Isaac Sim 4.5 仅保留 `S01_formal.yaml`；先设置 `SNAKE_TASK_ROOT` 并按工作区 `docs/setup/isaac_sim_s01.md` 启动。使用 `--backend isaacsim45 --mode render-smoke --sequence configs/sequences/S01_formal.yaml --accept-eula` 检查渲染，随后采集仍须 `--previous-render`、阶段和正式所需的 `--previous-smoke`。只有已接受 NVIDIA EULA 时才传入该标志。

## 离线校验

```bash
"$SNAKE_NEWTON_PYTHON" -B -m snake_vio.datasets.validation dataset 数据集路径
"$SNAKE_NEWTON_PYTHON" -B -m snake_vio.datasets.validation archive 数据集路径 \
  --report "$SNAKE_NEWTON_TASK_ROOT/independent_read.json"
"$SNAKE_NEWTON_PYTHON" -B -m snake_vio.datasets.validation repeat 冒烟路径 重复路径 \
  --report "$SNAKE_NEWTON_TASK_ROOT/repeat_check.json"
```

读取与导出支持 `outputs/rollouts/` 及 `outputs/delivery_*/rollouts/` 下的实际记录路径。归档内 `path_mappings.json` 记录历史位置变更和明确删除的中间记录；历史元数据不会被静默重写。

新USD的repeat比较使用正式60秒与独立repeat60秒路径，并拒绝 `--require-identical`；旧数据按其原契约可额外要求完整字节一致。
