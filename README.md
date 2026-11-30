# SnakeVIO-Lab

Snake robot simulation, synchronized stereo–IMU datasets, and Stereo VIO tooling for Isaac Sim 4.5 and Kitless Isaac Lab 3.0 + Newton.

本目录是项目的 Git 仓库根目录，管理蛇形机器人仿真、数据集工具、Stereo VIO 适配与评价的代码、正式配置和环境定义。

当前默认双目间距为 **50 mm**（头部 Y=±25 mm），Newton 和 Isaac Sim 4.5 的现用传感器配置已同步。历史冻结数据保留原 100 mm 标定；下文历史验收结论不等于新 50 mm 配方已完成正式冻结。常用入口见 [scripts/README.md](scripts/README.md)。

## 仓库内容

| 目录 | 职责 |
| --- | --- |
| `src/snake_vio/` | 自研模块：公共约定、仿真、传感器、运动、记录、数据集、适配与评价 |
| `configs/` | 机器人、传感器、仿真、运动、场景、序列、基线和评价配置 |
| `assets/` | 机器人与场景资源；大型资源按明确的版本管理方案引入 |
| `third_party/` | 固定版本的官方 S-VIO 基线源码 |
| `environments/` | 环境定义与依赖清单，不保存已安装环境 |
| `scripts/` | 正式命令入口 |
| `tests/` | 关键约定与数据链路的测试源码 |

## 与完整工作区的关系

完整项目的父级 `workspace/` 还包含 `data/`、`docs/`、`outputs/`、`scratch/`。工作区总览、目录职责及完整操作规则分别位于父目录的 `README.md`、`docs/architecture.md`、`AGENTS.md`，不属于本 Git 仓库。

仿真 rollout、算法日志和指标写入工作区 `outputs/`，正式数据集写入 `data/`，所有临时文件写入 `scratch/`。工作区外部文档和数据在交付时单独归档，不通过软链接伪装为仓库内容。

单独克隆本仓库只获得代码与仓库内规则，不会获得父级工作区。不得据此自动在仓库父目录创建同级文件夹；需要完整工作区时先依据用户已授权的位置与布局配置。

## 当前状态

第一阶段已经实现并实际通过：Isaac Sim 独立环境、headless 相机渲染、已有蛇形 USD 加载、双目/IMU/编码器/原生状态 GT、10 秒冒烟、60 秒正式序列、独立重复采集及数据集归档校验。

固定 Isaac Sim `4.5.0.0`、Kit `106.5.0.162521`、Python `3.10`；本次验证使用 Python `3.10.12`、NVIDIA 驱动 `570.172.08`。精确依赖锁文件位于 `environments/isaac_sim/requirements.lock.txt`，版本和来源记录于 `environments/isaac_sim/version_manifest.json`。本机为 NVIDIA H20，官方仍不支持该硬件配置，但本次第 7 卡实际渲染和采集已通过；不据此宣称官方兼容。图像、标定和动力学保持配置为明确的 synthetic 验证设置，未确认真实独立硬件驱动数量。

已有 USD 的 15 个旋转 DOF 与 URDF 的 13 个不同；实际 36 个 articulation Links 由 PhysX 元数据核对。原始模型保持不变，必要的数值修补只写入派生场景层。

```bash
cd /media/data1/users/svio_user/workspace/code
source environments/isaac_sim/runtime.sh
python3 -B scripts/run_capture.py --backend isaacsim45 --mode render-smoke --accept-eula --gpu 7
bash environments/isaac_sim/run.sh -m snake_vio.datasets.validation dataset \
  /media/data1/users/svio_user/workspace/data/datasets/s01_static_20261129_v1
```

`--accept-eula` 只用于本人已接受 NVIDIA 软件许可的调用。环境安装、单步采集、坐标、时间、数据格式和真实结果见完整工作区的 `docs/setup/isaac_sim_s01.md`、`docs/conventions.md`、`docs/dataset_format.md`、`docs/reports/isaac_s01_phase1_20261129.md`。小幅关节验证入口为 `configs/sequences/S01_joint_check.yaml`；不是正常蛇形行进。

VIO 基线、网络训练和高精度动力学辨识尚未开展。提交和推送按用户明确授权执行；开始修改前阅读 `AGENTS.md`。

小幅运动已验证关节跟踪与传感器刚性连接，但 TGS/PGS 两条诊断序列均发现原生陀螺仪与实际姿态差分不一致，未验收为动态 VIO 数据集。`S01_joint_check` 的校验会显式报告该问题；PGS 参数对照已移出当前配置目录并保留归档；已验收的静止数据不受影响。

## Kitless Isaac Lab 3.0 / Newton 后端

独立入口 `scripts/run_capture.py` 已实际通过 InteractiveScene + Newton MJWarp GPU 物理 + NewtonWarpRenderer，无 GUI。发布版本固定 v3.0.0，使用 Python 3.12.12 / PyTorch 2.11.0+cu128，配置为 physics=newton_mjwarp、renderer=newton_renderer、visualizer=none。环境定义与精确锁文件为 `environments/isaac_sim/*newton*`，与既有 4.5 入口分别启动。

正式运行环境为既有 Python venv，安装根目录是完整工作区的 `data/environments/snakevio-isaaclab3-newton-v1/`；由原 scratch 安装连同基础 Python 和 IsaacLab 源码迁移，不重装或升级依赖。设置本次 `SNAKE_NEWTON_TASK_ROOT` 与 GPU 后，使用 `source environments/isaac_sim/activate_newton.sh` 激活，缓存仍写入独立 scratch。

已完成 2 秒集成、10 秒 S01、60 秒正式、独立 10 秒重复及冻结数据集验收。640×480、0.10 m、30 Hz 双目，200 Hz 原生 IMU 和实际状态 GT，100 Hz 关节状态及目标。新数据为完整工作区的 `data/datasets/s01_static_newton_20261129_v1`；系统 Python 可仅使用数据集内的归档校验源码，独立核验全部文件且不导入仿真 SDK。v2 保留原始 IMU 与状态步关联，v1 数据继续可读。

已修复 implicitfast 连续加速度与离散积分加速度的导出错配：原生 SensorIMU 配合版本锁定的积分加速度导出层，两条独立 5 秒小幅运动的加速度/位置差分 RMS 为 0.000199 和 0.001198 m/s²，均通过原 0.01 门限；gyro 通过原 0.002 rad/s 门限，10 秒静止回归及 14 项测试通过。旧失败数据完整保留，详见 [根因、真实采集与验收报告](../docs/reports/newton_dynamic_imu_acceleration_20261129.md)。当前证据限于固定基座、头部小幅单轴运动；真实独立硬件驱动数、高精度动力学和 VIO 算法仍未验证。

安装/环境复用、10/60 秒采集、校验、导出和独立读取命令见完整工作区 `docs/setup/isaaclab3_newton_s01.md`，准确路径、计数、误差与失败证据见 `docs/reports/isaaclab3_newton_phase1_20261129.md`。采集数据、运行环境和完整报告保留在仓库外的工作区目录。

## S03 原躯干 Pitch/Yaw 空间行波

已实际完成同合同 10 秒冒烟、60 秒正式和独立重启 10 秒，严格验收、数据冻结、无 SDK 独立读取及 S01/S02 回归均通过；38 项测试通过，无跳过。真实原关节行波为 7 Pitch / 6 Yaw，0.04 / 0.08 rad、0.25 Hz，逐有效组内位置 pi/3 rad/segment；由实际拓扑和轴方向核验，并以实际 encoder / body GT 验收。载体提供明确 synthetic 的平均平移和头部 Pitch，原 joint_1_2 提供头部 Yaw；未验证地面自主行进、硬件步态或 VIO/ATE/RPE。

入口仍为 scripts/run_capture.py，主配置为 configs/sequences/S03_newton_{smoke,formal,repeat}.yaml；独立短诊断明确为 integration。完整命令和结果见工作区 docs/setup/isaaclab3_newton_s03.md、docs/reports/isaaclab3_newton_s03_20261130.md。新冻结包 s03_articulated_synthetic_newton_20261130T094748Z_v1 含真实 sequences/S03、完整重复证据和 4759 个 payload 校验和。正式 venv、SDK 和全部旧数据保持；代码变更未自动提交或推送。

## 入口精简

scripts 仅保留 run_capture.py（真实采集）和 export_dataset.py（冻结数据集）。Newton/Isaac Sim 采集合并为一个监督入口，内部 worker 回到所属模块；校验、独立读取、重复比较和诊断通过 python -m 调用。用法见 scripts/README.md。旧数据和既有环境保持，不保留旧文件名包装脚本。
