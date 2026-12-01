# Snake Robot 模型资源

原始资源来自用户提供的 `snake_robot_handover.zip`，原包保留在工作区 `data/external/snake_robot_handover_20261129/`。之后用户提供新 USD v2；其原始副本保留在 `data/external/snake_robot_v2_20261201/`。

- 原压缩包 SHA-256：`7f5865a4c6204561dac9202ca1b95b06ea43d6444678660604a29273236ca2c4`
- 原包文件数：43；USD 入口已更新为新版本，旧 USD 逐字节保留在独立文件中。
- 包名：`snake_robot`；`package.xml` 声明版本为 `1.0.0`。
- URDF 入口：[snake_robot.urdf](urdf/snake_robot.urdf)。
- 当前 USD v2：[snake_robot.usd](urdf/snake_robot/snake_robot.usd)，SHA-256 `6b80e8349add8e6624b5f5cfe773757df8d095cfdf8b4a553dd0836f52a6e76d`；14个刚体、13个旋转关节，头部为 `base_link`。
- 原版 USD：[snake_robot_legacy.usd](urdf/snake_robot/snake_robot_legacy.usd)，SHA-256 `27854537c4f72c44169a38d67e7fb1fc3c434e96183d52e9fa78f49db8763f33`；S01–S03 使用此模型。
- 原 URDF SHA-256：`7101acd0d17d40f5f832f6772f62b0b72fd5f8d2c733056ad3d501f5aa122aff`。
- 网格目录：`meshes/`；配套配置与启动文件保留在原有 `config/`、`launch/`。

已检查 URDF XML 可解析，72 处网格引用对应的 36 个 STL 文件均存在。URDF 使用 `package://snake_robot/` URI，导入器需将该包名解析到本目录。

新 USD 与原 URDF 的关节拓扑不同。运动适配读取并核验 USD 的实际链、锚点和轴向，原 URDF 用于来源差异审计；不能将两者声明为相同模型。原始资源不在运行时修改，接触与驱动属性只写入每次 rollout 的模型派生副本。运行验证结果与适用范围见仓库 README 和交付归档。
