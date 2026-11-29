# Snake Robot 模型资源

来源为用户提供的 `snake_robot_handover.zip`。原压缩包保留在工作区 `scratch/`，本目录已完整解压，可独立保留模型文件。

- 原压缩包 SHA-256：`7f5865a4c6204561dac9202ca1b95b06ea43d6444678660604a29273236ca2c4`
- 原始文件数：43；全部保持原字节内容和相对路径。
- 包名：`snake_robot`；`package.xml` 声明版本为 `1.0.0`。
- URDF 入口：[snake_robot.urdf](urdf/snake_robot.urdf)。
- 交接包已有 USD：[snake_robot.usd](urdf/snake_robot/snake_robot.usd)。
- 网格目录：`meshes/`；配套配置与启动文件保留在原有 `config/`、`launch/`。

已检查 URDF XML 可解析，72 处网格引用对应的 36 个 STL 文件均存在。URDF 使用 `package://snake_robot/` URI，导入器需将该包名解析到本目录。

此次仅归档与检查文件完整性，未修改模型、执行随附脚本，也未验证 Isaac Sim 导入、USD 依赖解析或动力学参数。
