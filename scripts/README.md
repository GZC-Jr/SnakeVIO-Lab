# 数据产出入口

本目录只保留两个 Python 入口，默认双目间距 50 mm：

| 入口 | 直接产出 |
|---|---|
| `run_capture.py` | 真实双目、IMU、encoder、载体、GT 和来源记录；监督器创建独立 rollout ID |
| `export_dataset.py` | 从通过验收的正式/重复采集生成独立冻结数据集 |

Newton 是默认后端；`--sequence` 也可自动识别旧 Isaac Sim 4.5 配置。后者要求明确 `--accept-eula`。内部子进程由 `recording.newton_capture`、`recording.capture`、`simulation.newton_environment` 模块启动，不再另放 scripts 包装文件。

```bash
# 先按 docs/setup/isaaclab3_newton_s03.md 设置新 scratch、GPU 和正式 venv。
"$SNAKE_NEWTON_PYTHON" -B scripts/run_capture.py --mode environment \
  --last-output-file "$SNAKE_NEWTON_TASK_ROOT/environment.txt"
"$SNAKE_NEWTON_PYTHON" -B scripts/run_capture.py \
  --sequence configs/sequences/S03_newton_probe_combined.yaml \
  --previous-environment "$(cat "$SNAKE_NEWTON_TASK_ROOT/environment.txt")" \
  --last-output-file "$SNAKE_NEWTON_TASK_ROOT/combined.txt"

# 导出仍要求 >=60s 正式和 >=10s 独立重复均通过，不能用上面的短诊断导出。
"$SNAKE_NEWTON_PYTHON" -B scripts/export_dataset.py \
  "$(cat "$SNAKE_NEWTON_TASK_ROOT/formal.txt")" \
  --repeat-rollout "$(cat "$SNAKE_NEWTON_TASK_ROOT/repeat.txt")" \
  --dataset-id 新的唯一数据集ID --task-root "$SNAKE_NEWTON_TASK_ROOT"
```

校验和分析位于所属模块，不占数据产出入口：

```bash
"$SNAKE_NEWTON_PYTHON" -B -m snake_vio.datasets.validation rollout \
  "$(cat "$SNAKE_NEWTON_TASK_ROOT/combined.txt")" \
  --report "$(cat "$SNAKE_NEWTON_TASK_ROOT/combined.txt")/validation.json"
"$SNAKE_NEWTON_PYTHON" -B -m snake_vio.datasets.validation dataset 数据集路径
"$SNAKE_NEWTON_PYTHON" -B -m snake_vio.datasets.validation archive 数据集路径 \
  --report "$SNAKE_NEWTON_TASK_ROOT/independent_read.json"
"$SNAKE_NEWTON_PYTHON" -B -m snake_vio.datasets.validation repeat 冒烟路径 重复路径 \
  --require-identical --report "$SNAKE_NEWTON_WORKSPACE/outputs/reports/报告ID/repeat.json"
"$SNAKE_NEWTON_PYTHON" -B -m snake_vio.simulation.newton_diagnostics plot 采集路径 \
  --output "$SNAKE_NEWTON_WORKSPACE/outputs/reports/图表ID"
"$SNAKE_NEWTON_PYTHON" -B -m snake_vio.simulation.newton_diagnostics counterfactual \
  --graph 图模式采集 --eager 普通模式采集 --native 原生加速度采集 \
  --report "$SNAKE_NEWTON_WORKSPACE/outputs/reports/报告ID/counterfactual.json"
```

模块命令使用正式环境激活后的 PYTHONPATH（code/src）。`archive` 自动启动一个清空调用方 PYTHONPATH 的独立读取进程，项目校验代码只从冻结包加载。

旧的 14 个脚本已合并、迁移或归档移除，映射和原文件保存在工作区 `outputs/reports/scripts_consolidation_20261130T115611Z/`。无重复包装器、一次性检查脚本或缓存文件留在此目录。
