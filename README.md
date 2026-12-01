# SnakeVIO-Lab

蛇形机器人仿真、同步双目/IMU 数据采集与验收工具。本目录是唯一 Git 仓库；安装环境、数据集和实验记录位于完整工作区的同级目录。

## 正式能力

- 自由根部运动：新 USD v2 的 7 个 Pitch 关节行波推进、6 个 Yaw 关节统一几何角转向，支持平滑启停、连续命令及可关闭的有限幅/限速航向反馈。
- 新 USD 自由地面原生双目/IMU/关节/相机及全刚体 GT 的正式采集、独立重复、完整校验和数据集冻结；与旧模型契约分别分派。
- S01 静止、S02 synthetic 滑台、S03 synthetic 受控行波的双目/IMU/encoder/GT 采集、验收与数据集冻结。
- Newton 默认后端；保留 Isaac Sim 4.5 的 S01 采集与相应环境定义。
- 四画面回放：上排两个第三人称视角根据同次实际 GT 离线渲染，下排默认使用同次原生左右 RGB；逐帧保留源时间戳、输入哈希及同步检查。

正式入口为 [run_capture.py](scripts/run_capture.py)、[export_dataset.py](scripts/export_dataset.py)、[render_rollout.py](scripts/render_rollout.py)。完整操作见 [入口说明](scripts/README.md)，配方见 [配置目录说明](configs/README.md)。冒烟、正式和重复采集共享同一正式配方，以 `--capture-stage` 选择阶段，原验收门禁保留。

当前 v2 原生传感器开启后的60秒正式记录与两个独立60秒重复均通过，稳态航向漂移为+0.736°；120秒耐久为+0.641°。左右转向和60秒直行—左转—直行—右转—停止也通过。正式数据每眼1800帧、12000条IMU、6000组关节状态和完整200 Hz GT，经独立读取后冻结；对应四画面为完整60秒、30 fps。原−18.88°开环失败基线和+18.80°固定Yaw补偿失败仍保留。

最终直行使用**仿真头部姿态真值**航向反馈，不是IMU或VIO闭环；Pitch仍为0.25 rad、0.5 Hz。120秒后段推进/周期比前段低12.5%，详见交付报告。原生模式按容差内独立重复验收，不保证位级确定性。当前参数仍为synthetic，真实硬件标定、WP3完整场景矩阵及WP4官方S-VIO与ATE/RPE评价未完成；本轮交付不等于整份任务书完成。

## 配置与历史数据

当前双目配置使用 **50 mm** 基线。既有四个冻结数据集保留采集时的 **100 mm** 标定；精确历史配置和源码在各数据包及对应 rollout 的来源快照内，不能将现用配方视为历史数据的相同参数。

本轮交付归档位于完整工作区 `outputs/delivery_20261201T113926Z/`，含最终报告、实际记录、完整视频、复现命令、路径映射与SHA-256清单。新冻结数据为 `data/datasets/usd_v2_ground_native_gt_heading_20261201T113926Z_v1/`。上一交付 `outputs/delivery_20261201T105653Z/` 保持只读，包含原失败基线及旧模型成果。历史元数据保留采集时内容，按各归档的 `path_mappings.json` 查询。未来新运行仍写 `outputs/rollouts/<独立ID>/`，不向封存交付追加。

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
