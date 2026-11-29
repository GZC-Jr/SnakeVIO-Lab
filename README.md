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

当前为项目脚手架，自研包只有模块边界，未实现采集、仿真或基线算法。`pyproject.toml` 仅描述包构建方式；Isaac Sim、传感器、基线版本与完整运行依赖尚待核验，不应将其视为已部署环境。

Git 分支为 `main`，当前未配置远程仓库。开始本目录的修改前阅读 `AGENTS.md`。
