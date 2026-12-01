# SnakeVIO-Lab

蛇形机器人仿真、同步双目/IMU 数据采集与验收工具。本目录是唯一 Git 仓库；安装环境、数据集和实验记录位于完整工作区的同级目录。

## 正式能力

- 自由根部运动：Pitch 正弦行波推进，7 个 Yaw 关节采用统一相对角控制左右转向，支持平滑启停和命令插值。
- S01 静止、S02 synthetic 滑台、S03 synthetic 受控行波的双目/IMU/encoder/GT 采集、验收与数据集冻结。
- Newton 默认后端；保留 Isaac Sim 4.5 的 S01 采集与相应环境定义。

正式入口只有 [run_capture.py](scripts/run_capture.py) 和 [export_dataset.py](scripts/export_dataset.py)。完整操作见 [入口说明](scripts/README.md)，配方见 [配置目录说明](configs/README.md)。冒烟、正式和重复采集共享同一正式配方，以 `--capture-stage` 选择阶段，原验收门禁保留。

俯仰推进已完成 Newton GPU 直行、左右转向、时间步对照和独立重复验证；较长运动与连续命令切换另有 CPU 记录。当前属于仿真参数和开环角度控制，未经过实物标定，也未完成该步态的双目/IMU 验收或 VIO 基线评价。

## 配置与历史数据

当前双目配置使用 **50 mm** 基线。既有四个冻结数据集保留采集时的 **100 mm** 标定；精确历史配置和源码在各数据包及对应 rollout 的来源快照内，不能将现用配方视为历史数据的相同参数。

当前交付归档位于完整工作区 `outputs/delivery_20261201T071916Z_30223/`。该目录保存最终运动证据、正式数据集来源、报告和旧新路径映射。历史元数据保留采集时内容，按归档中的 `path_mappings.json` 查阅。未来新运行仍写 `outputs/rollouts/<独立ID>/`，不改写交付归档。

## 目录

| 路径 | 内容 |
| --- | --- |
| `src/snake_vio/` | 仿真、运动、传感器、采集、数据集和评价实现 |
| `configs/` | 正式配方及其依赖配置 |
| `scripts/` | 两个数据产出入口 |
| `tests/` | 回归测试源码；生成物写独立 scratch |
| `assets/` | 原机器人及场景资源 |
| `environments/` | 启动脚本、依赖锁和环境定义 |
| `third_party/` | 基线代码预留目录 |

完整工作区还包含 `data/`、`docs/`、`outputs/`、`scratch/`，均不属于本仓库。已安装环境位于 `data/environments/`，不重装或升级；正式数据集位于 `data/datasets/`。单独克隆本仓库不会获得这些外部内容。目录边界见 [AGENTS.md](AGENTS.md)。
