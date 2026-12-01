# 正式入口

`run_capture.py` 监督真实仿真采集，`export_dataset.py` 校验并冻结正式与独立重复记录，`render_rollout.py` 从归档实际位姿生成同步四画面视频。核心逻辑位于 `src/snake_vio/`；一次性脚本不进入本目录。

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

## 四画面回放

使用同一保留环境中的 MuJoCo/EGL、USD 读取库与系统 ffmpeg/ffprobe：

```bash
"$SNAKE_NEWTON_PYTHON" -B scripts/render_rollout.py \
  --rollout ../outputs/delivery_20261201T105653Z/rollouts/20261201T101744Z_pitch_advance_newton_868f28 \
  --egl-device 0
```

必须显式指定 rollout；默认按源相机帧率回放完整记录。可通过 `--start-s` / `--end-s` 裁剪、`--fps` 改变帧率，或 `--composite-only` 只保留四宫格。`--output` 仅接受 `outputs/reports/` 下的新目录，`--task-root` 指定 `scratch/` 下的缓存目录；两者均默认生成独立 ID。

上排为斜上方与侧方第三人称视角，下排为左右双目。所有画面共用时间戳，位置线性插值、姿态SLERP，不重新推进物理。输出含四宫格与4路独立 MP4、帧时间表、相机位姿、输入哈希和视频验证。双目为实际GT的离线渲染；原生采集RGB仍留在原 rollout。视频验证和源运动验收分开记录，源运动失败时仍可回放以检查问题。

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
  --require-identical --report "$SNAKE_NEWTON_TASK_ROOT/repeat_check.json"
```

读取与导出支持 `outputs/rollouts/` 及 `outputs/delivery_*/rollouts/` 下的实际记录路径。归档内 `path_mappings.json` 记录历史位置变更和明确删除的中间记录；历史元数据不会被静默重写。
