# SnakeVIO-Lab

Isaac Sim-based platform for snake robot simulation, synchronized stereo–IMU dataset generation, and reproducible Stereo VIO evaluation.

本目录是项目的 Git 仓库根目录，管理蛇形机器人仿真、数据集工具、Stereo VIO 适配与评价的代码、正式配置和环境定义。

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
python3 -B scripts/run_first_batch.py --accept-eula --gpu 7 --dataset-id s01_new_run
bash environments/isaac_sim/run.sh scripts/validate_dataset.py \
  /media/data1/users/svio_user/workspace/data/datasets/s01_static_20261129_v1
```

`--accept-eula` 只用于本人已接受 NVIDIA 软件许可的调用。环境安装、单步采集、坐标、时间、数据格式和真实结果见完整工作区的 `docs/setup/isaac_sim_s01.md`、`docs/conventions.md`、`docs/dataset_format.md`、`docs/reports/isaac_s01_phase1_20261129.md`。小幅关节验证入口为 `configs/sequences/S01_joint_check.yaml`；不是正常蛇形行进。

VIO 基线、网络训练和高精度动力学辨识尚未开展。提交和推送按用户明确授权执行；开始修改前阅读 `AGENTS.md`。

小幅运动已验证关节跟踪与传感器刚性连接，但 TGS/PGS 两条诊断序列均发现原生陀螺仪与实际姿态差分不一致，未验收为动态 VIO 数据集。`S01_joint_check` 与 `S01_joint_check_pgs` 的校验会显式报告该问题；已验收的静止数据不受影响。
