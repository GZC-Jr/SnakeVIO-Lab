# 正式配置

本目录只保留七份序列配方及其依赖，共25份 YAML。

| 配方 | 用途 |
| --- | --- |
| `sequences/pitch_advance.yaml` | 自由根部俯仰行波直行 |
| `sequences/pitch_turn_left.yaml` | 同一Pitch波形，7个Yaw统一−0.05 rad |
| `sequences/pitch_turn_right.yaml` | 同一Pitch波形，7个Yaw统一+0.05 rad |
| `sequences/S01_newton_formal.yaml` | Newton静止双目/IMU基准 |
| `sequences/S02_newton_formal.yaml` | Newton synthetic滑台基准 |
| `sequences/S03_newton_formal.yaml` | Newton synthetic受控关节行波基准 |
| `sequences/S01_formal.yaml` | Isaac Sim 4.5静止基准 |

阶段使用统一入口的 `--capture-stage smoke|formal|repeat`，默认10/60/10秒。时间步对照在 `--mode gait-check` 下使用 `--physics-hz 2400`。不再复制一份几乎相同的配置文件。操作见 [scripts/README.md](../scripts/README.md)。

原USD/URDF资源保持不变。质量、惯量、摩擦、驱动和传感器参数均未经过实物标定。现用传感器基线为50 mm；既有冻结包内100 mm标定及来源配置保留，历史精确参数以包内快照为准。

过时探针、失败平面候选、旧侧绕候选和独立阶段配置已从本目录移除。最终运动的实际参数、CPU/GPU原始证据和历史来源快照在完整工作区交付归档内。
