# Codex 代码仓库规则

本文件适用于当前 Git 仓库及其后代路径。仓库根目录为本文件所在的 `code/`，当前绝对路径为 `/media/data1/users/svio_user/workspace/code`。

## 工作区与仓库边界

- 在当前完整工作区中，本文件补充并继承上级 `workspace/AGENTS.md`；开始任务时阅读上级规则和 `workspace/docs/architecture.md`。
- 完整工作区的读写边界仍为 `workspace/`，Git 边界为 `workspace/code/`。已授权的采集、导出或实验任务可以向工作区对应的 `data/`、`outputs/`、`scratch/` 写入，不因这些路径在 Git 外重复请求授权。
- 单独克隆时，如果没有已确认的完整工作区和上级规则，默认仅当前仓库是写入范围；不能把任意父目录视为工作区或自行建立同级目录。需要仓库外写入时先使用已有授权，未授权则说明具体路径与原因。
- 不自动初始化父目录仓库、第二个代码仓库或文档仓库，不自动建立远程、提交或推送。

## 目录选择

自研实现放在 `src/snake_vio/` 的 `common`、`simulation`、`sensors`、`motion`、`recording`、`datasets`、`adapters`、`evaluation` 模块。正式入口放 `scripts/`，测试源码放 `tests/`。

正式配置只放 `configs/` 的 `robot`、`sensors`、`simulation`、`motion`、`scenes`、`sequences`、`baselines`、`evaluation` 分类。模型资源放 `assets/robots/` 或 `assets/scenes/`，官方基线放 `third_party/<baseline_id>/`，环境定义放 `environments/isaac_sim/` 或 `environments/baselines/`。

现有目录内可以增加职责一致的文件。已授权的模型资源依赖树、官方基线源码树及基线环境定义子目录可直接建立。其他新固定目录或模块层级必须已有用户授权，并同步更新完整工作区的架构登记表和相应规则。

不要在仓库内新建 `data/`、`outputs/`、`scratch/`、`logs/`、`results/` 等平行存储目录。完整工作区下的临时脚本、测试临时文件、缓存和构建产物均定向到已登记的 `workspace/scratch/<task_id>/`。

已安装环境在完整工作区 data/environments/ 下保留：Newton 使用 snakevio-isaaclab3-newton-v1，既有 Isaac Sim 4.5 使用 snakevio-isaacsim45-v1。代码仓库只保存定义和入口；不把缓存、venv 或输出移入 Git。

## 数据与版本

- 保留官方基线核心，通过适配层解决格式与启动差异；核心修改在用户授权范围内单独记录。
- 不猜测软件版本、相机标定、安装外参或关节映射，不将脚手架描述为已运行的算法。
- Git 操作在本仓库执行，不为纳入版本管理而移动或复制同级文档、数据、工作区规则，不通过软链接越过目录边界。
- 写入前解析路径与符号链接，保护既有文件。代码版本、未提交差异和实际配置应随实验记录保存。

## 前次正式交付与持续约定

新模型稳定运动与同步采集交付为 `workspace/outputs/delivery_20261201T113926Z/`，上一交付 `delivery_20261201T105653Z/` 保持只读；旧新路径和明确精简的失败记录见各自 `path_mappings.json`。允许读取 `outputs/rollouts/` 和 `outputs/delivery_*/rollouts/` 下的实际来源；新采集仍写新的 `outputs/rollouts/<ID>/`，不改写封存交付。代码只保留正式配方及其依赖，采集阶段使用同一配方的 `--capture-stage` 参数，步长对照使用 `gait-check --physics-hz`。回归测试源码保留，测试生成物和缓存写独立 scratch 后清理。

scripts 只保留采集、数据集导出、四画面回放三个入口。配置共用参数使用相对路径 extends，归档保存完整展开内容。Pitch 配方由 usd_gait_adapter 核验并适配新 USD；S01–S03 明确绑定原版 snake_robot_legacy.usd，不能混用模型拓扑。原始模型不在运行时修改；四画面回放不推进物理，视频验证不能替代源运动验收。

新正式契约 `usd_v2_free_ground_capture_v1` 按14秒smoke/60秒formal/60秒repeat分阶段验收，使用原生传感器所需的非位级确定性模式。其有限幅航向反馈明确使用仿真头部姿态真值，不能称为IMU或VIO闭环。诊断记录不能靠修改阶段标签取得冻结资格；原旧格式门禁保留。新冻结版本位于 `data/datasets/usd_v2_ground_native_gt_heading_20261201T113926Z_v1/`，旧四套冻结数据仍只读。前次交付为9个sequence、21个依赖共30份YAML；本轮扩展后14个sequence、27个依赖共41份YAML；不添加阶段入口或独立关节映射。WP4官方S-VIO与ATE/RPE评价单独跟踪，不由运动验收推断完成。

## S04–S06 扩展

本轮用户授权新交付 `workspace/outputs/delivery_20261202T013751Z/`，旧交付及冻结数据保持只读。S04/S05_LEFT/S05_RIGHT/S06使用显式v2模型/运动/场景契约，继承旧门禁并要求正式60秒和两次独立60秒重复；新进程读取归档源码和完整数据通过后才冻结。配置通过extends共享原生、运动和场景参数，阶段仍由同一入口参数选择。完整原生诊断保留来源与不可冻结标记；不能通过改capture_stage、sequence_id或freeze_eligible升级。

本任务缓存只放 `workspace/scratch/usdv2_s04_s06_20261202T013751Z/`；采集用新的rollout ID，报告用对应reports实例，最后集中归档。子代理对共享文件有唯一修改职责，正式采集期间锁定运行源码；必要修复后重新取得相同源码冒烟门禁。保持原生IMU、实际GT和所有适用运动门限；低纹理只改声明的视觉因素，不用重复文件、模糊或曝光退化伪造。GT控制、synthetic标定及200Hz带宽限制继续如实报告。

速度1.5倍与左右60°是本轮新增目标，配置或视频存在不能代替验收。WP4官方S-VIO、估计轨迹及ATE/RPE继续独立未完成；用户授权本轮完成后提交相关代码，不推送。

## MarsLab demo 精简

用户现要求只保留三个demo复现所需的核心内容，并删除一次性检查、专项测试和中间产物。本轮新增的四个测试文件及三个共享测试中的demo扩展已移除；正式入口的运行依赖保留。新采集源码快照不再复制tests，历史原始记录和冻结包保留采集时快照。复现以scripts/README.md的三路线命令为准，不依赖scratch脚本；相关清理更改提交但不推送。
