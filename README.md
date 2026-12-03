# SnakeVIO-Lab

蛇形机器人仿真、同步双目/IMU 数据采集与验收工具。本目录是唯一 Git 仓库；安装环境、数据集和实验记录位于完整工作区的同级目录。

## 正式能力

- 自由根部运动：新 USD v2 的 7 个 Pitch 关节行波推进、6 个 Yaw 关节统一几何角转向，支持平滑启停、连续命令及可关闭的有限幅/限速航向反馈。
- 新 USD 自由地面原生双目/IMU/关节/相机及全刚体 GT 的正式采集、独立重复、完整校验和数据集冻结；与旧模型契约分别分派。
- S01 静止、S02 synthetic 滑台、S03 synthetic 受控行波的双目/IMU/encoder/GT 采集、验收与数据集冻结。
- Newton 默认后端；保留 Isaac Sim 4.5 的 S01 采集与相应环境定义。
- 四画面回放：上排两个第三人称视角根据同次实际 GT 离线渲染，下排默认使用同次原生左右 RGB；逐帧保留源时间戳、输入哈希及同步检查。

正式入口为 [run_capture.py](scripts/run_capture.py)、[export_dataset.py](scripts/export_dataset.py)、[render_rollout.py](scripts/render_rollout.py)。完整操作见 [入口说明](scripts/README.md)，配方见 [配置目录说明](configs/README.md)。冒烟、正式和重复采集共享同一正式配方，以 `--capture-stage` 选择阶段，原验收门禁保留。

本轮新 USD 的 S04 快速、S05 大幅左右转向、S06 原生低纹理均已实际通过：四个正式来源各 60 秒及两次独立 60 秒重复，另有快速 120 秒耐久和 170 秒连续命令回归。新 v2 场景契约保留旧门禁，按模型/运动/场景分派；四个新数据包均经统一导出和归档源码新进程独立读取，配套完整 60 秒、30 fps 四画面。

共同 5–57 秒固定世界 +X 窗口，S04 速度 0.0244084 m/s，为稳定基线 1.6954 倍；Pitch 0.30 rad、0.75 Hz，每周期推进 0.0325445 m、航向变化 +0.6583°。120 秒后段速度下降 2.05%、每米正向机械功代理增加 2.94%；相对基线的滑移和单位距离功代理也增加，完整代价见报告。左右转向预声明窗口实际 +77.2448°/−88.0716°，各持续推进；低纹理只改变原生墙面色彩，全部帧梯度/固定角点与曝光判据通过。

直行仍使用**仿真头部姿态真值**的有限幅/限速反馈，不是 IMU 或 VIO 闭环；转向关闭直行反馈。低纹理稳定运动仍为 0.25 rad、0.5 Hz。200 Hz IMU 保留原始高频冲击和带宽局限，原生模式按容差内独立重复验收，不保证位级确定性。参数仍为 synthetic；真实硬件标定、WP3 完整场景矩阵及 WP4 官方 S-VIO 与 ATE/RPE 未完成，不能宣称整份任务书完成。

## 配置与历史数据

当前双目配置使用 **50 mm** 基线。既有四个冻结数据集保留采集时的 **100 mm** 标定；精确历史配置和源码在各数据包及对应 rollout 的来源快照内，不能将现用配方视为历史数据的相同参数。

本轮交付归档位于完整工作区 `outputs/delivery_20261202T013751Z/`，含报告、20 条完整来源、精简诊断、四个完整视频、复现命令、路径映射、SHA-256 和仓库外文档快照。新冻结包为 `data/datasets/usd_v2_s04_fast_native_20261202T013751Z_v1/`、`usd_v2_s05_left_native_20261202T013751Z_v1/`、`usd_v2_s05_right_native_20261202T013751Z_v1/`、`usd_v2_s06_low_texture_native_20261202T013751Z_v1/`，完整路径和读取证据见交付 `dataset_index.json`。

前两次交付 `outputs/delivery_20261201T113926Z/`、`outputs/delivery_20261201T105653Z/` 和此前五套冻结数据保持只读；稳定基线 60 秒漂移 +0.736°、120 秒 +0.641°及原开环失败证据仍保留。历史元数据不改写，按各归档的 `path_mappings.json` 查询；未来新运行仍写 `outputs/rollouts/<独立ID>/`，不向封存交付追加。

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

## MarsLab 三路线演示

| 配方 | 内容 | 时长 |
| --- | --- | ---: |
| `MARSLAB_SUMMIT.yaml` | Jezero 局部峰顶直行 | 60 s |
| `MARSLAB_CRATER.yaml` | Main Crater 内坡入口 | 60 s |
| `MARSLAB_ROCK_BYPASS.yaml` | 原始 rock_1130 左侧绕行 | 120 s |

[重新生成三个 demo](scripts/README.md#marslab-三路线原生演示)。正式源码、配方和裁剪后的场景资源已保留，无需一次性脚本。采集使用30 Hz原生双目、200 Hz IMU和仿真GT航向控制；上排按同次GT回放，下排为原生双目。

交付位于完整工作区 `outputs/delivery_20261203T023724Z/`，保留三个视频及最终采集。峰顶、入坑数据已冻结；绕石7200帧中85帧低于原对比度门限8，原始数据保留、未冻结。回放核验与数据验收分别记录。
