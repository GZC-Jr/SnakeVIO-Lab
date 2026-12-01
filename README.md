# SnakeVIO-Lab

蛇形机器人仿真、同步双目/IMU 数据采集与验收工具。本目录是唯一 Git 仓库；安装环境、数据集和实验记录位于完整工作区的同级目录。

## 正式能力

- 自由根部运动：新 USD v2 的 7 个 Pitch 关节行波推进、6 个 Yaw 关节统一几何角转向，支持平滑启停和命令插值。
- S01 静止、S02 synthetic 滑台、S03 synthetic 受控行波的双目/IMU/encoder/GT 采集、验收与数据集冻结。
- Newton 默认后端；保留 Isaac Sim 4.5 的 S01 采集与相应环境定义。
- 四画面回放：上排两个第三人称视角，下排同步左右双目；从归档实际 GT 和模型离线渲染。

正式入口为 [run_capture.py](scripts/run_capture.py)、[export_dataset.py](scripts/export_dataset.py)、[render_rollout.py](scripts/render_rollout.py)。完整操作见 [入口说明](scripts/README.md)，配方见 [配置目录说明](configs/README.md)。冒烟、正式和重复采集共享同一正式配方，以 `--capture-stage` 选择阶段，原验收门禁保留。

当前 v2 已完成 14 秒直行、左右转向和 2 秒原生双目/IMU 静止验证。60 秒直行数据和四画面视频完整，但稳态航向漂移 −18.88° 超过原有 15° 门限，运动验收未通过。旧模型另有时间步对照、独立重复及 CPU 连续命令记录；这些历史结果不等同于新模型验收。参数未经过实物标定，未完成该步态长时双目/IMU 验收或 VIO 基线评价。

## 配置与历史数据

当前双目配置使用 **50 mm** 基线。既有四个冻结数据集保留采集时的 **100 mm** 标定；精确历史配置和源码在各数据包及对应 rollout 的来源快照内，不能将现用配方视为历史数据的相同参数。

当前交付归档位于完整工作区 `outputs/delivery_20261201T105653Z/`。该目录保存最终运动证据、正式数据集来源、报告和旧新路径映射。历史元数据保留采集时内容，按归档中的 `path_mappings.json` 查阅。未来新运行仍写 `outputs/rollouts/<独立ID>/`，不改写交付归档。

Pitch 配方使用新 USD，并在 `simulation.usd_gait_adapter` 中依据实际 USD 拓扑转换原配方；原 URDF 保留为来源参照。S01–S03 使用逐字节保留的 `snake_robot_legacy.usd`，避免将旧关节接口误用于 v2。配置支持相对路径 `extends`，运行时归档完整展开配置，不依赖临时文件。

## 目录

| 路径 | 内容 |
| --- | --- |
| `src/snake_vio/` | 仿真、运动、传感器、采集、数据集和评价实现 |
| `configs/` | 正式配方及其依赖配置 |
| `scripts/` | 采集、数据集导出、四画面回放三个入口 |
| `tests/` | 回归测试源码；生成物写独立 scratch |
| `assets/` | 原机器人及场景资源 |
| `environments/` | 启动脚本、依赖锁和环境定义 |
| `third_party/` | 基线代码预留目录 |

完整工作区还包含 `data/`、`docs/`、`outputs/`、`scratch/`，均不属于本仓库。已安装环境位于 `data/environments/`，不重装或升级；正式数据集位于 `data/datasets/`。单独克隆本仓库不会获得这些外部内容。目录边界见 [AGENTS.md](AGENTS.md)。
