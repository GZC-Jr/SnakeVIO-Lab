# 正式配置

本目录保留九份序列配方及21份依赖，共30份 YAML；共享参数通过 `extends` 展开。

| 配方 | 用途 |
| --- | --- |
| `sequences/pitch_advance.yaml` | 自由根部俯仰行波直行 |
| `sequences/pitch_turn_left.yaml` | 同一Pitch波形，统一几何Yaw偏置−0.05 rad |
| `sequences/pitch_turn_right.yaml` | 同一Pitch波形，统一几何Yaw偏置+0.05 rad |
| `sequences/pitch_commands.yaml` | 60秒直行—左转—直行—右转—停止，预声明分段参考和门限 |
| `sequences/USDV2_ground_formal.yaml` | 新USD自由地面原生双目/IMU正式契约；显式启用有界仿真真值航向反馈 |
| `sequences/S01_newton_formal.yaml` | Newton静止双目/IMU基准 |
| `sequences/S02_newton_formal.yaml` | Newton synthetic滑台基准 |
| `sequences/S03_newton_formal.yaml` | Newton synthetic受控关节行波基准 |
| `sequences/S01_formal.yaml` | Isaac Sim 4.5静止基准 |

阶段使用统一入口的 `--capture-stage smoke|formal|repeat`；旧S01–S03为10/60/10秒，新USD正式契约为14/60/60秒。时间步对照在 `--mode gait-check` 下使用 `--physics-hz 2400`。操作见 [scripts/README.md](../scripts/README.md)。

`motion/pitch_heading.yaml` 仅在原Pitch配方上增加可关闭的航向反馈，参数集中于该文件；正式新USD与连续命令复用它。观测源为 `simulation_ground_truth_head_pose`，不是IMU或VIO估计。连续命令只在直行阶段使用反馈；后续直行参考在阶段开始按实际头部X方向因果锁定。原 `pitch_advance` 诊断及左右转配方保持开环，不能用它们的短时通过结果替代带反馈的长时或原生采集验收。

`extends` 指向相对于当前 YAML 的一份基础配置，字典递归合并，列表/标量整体替换；拒绝循环继承和仓库外引用。左右转向与机器人共用参数只维护一份。`load_sequence()` 展开全部依赖；归档的 `capture_config.yaml` 仍是独立完整配置，普通 `load_yaml()` 不处理继承。

Pitch 配方保留原关节语义，由 `simulation.usd_gait_adapter` 按新 USD 的实际拓扑和轴向转换为7个Pitch、6个Yaw，并记录适配来源。S01–S03 显式使用原版 `snake_robot_legacy.usd`，新 USD 和原 URDF 内容保持原样。质量、惯量、摩擦、驱动和传感器参数均未经过实物标定。现用传感器基线为50 mm；既有冻结包内100 mm标定及来源配置保留，历史精确参数以包内快照为准。

过时探针、失败平面候选、旧侧绕候选和独立阶段配置已从本目录移除。最终运动的实际参数、CPU/GPU原始证据和历史来源快照在完整工作区交付归档内。
