# ROS2 Viser

在浏览器里查看 ROS 2 机器人，并切换状态、拖位姿、调关节和夹爪。

## 启动

先让机器人控制栈运行，再在本目录执行：

```bash
python launch.py
```

终端会打印本机地址，用浏览器打开。页面先是空场景：

- 图里只有一台机器人时自动加载。
- 有多台时，在「选择命名空间」里选一台。「空工作空间」不加载模型。
- 机器人后上线时，点「刷新命名空间列表」。

**HUD（误差 / 遥操）**：升级 viser ≥ 1.1 后，HUD 使用官方 **Standalone panel**：每个浏览器有一个
独立、可拖动/停靠/浮动的 HUD 窗口（默认**悬浮在左上角**，可用 `hud_panel_dock` /
`hud_panel_float_x/y` 调整），与主功能面板完全分离。viser 1.0.x 没有
独立面板 API，会退化为侧边栏内的独立折叠块。
`enable_error_hud` / `enable_teleop_hud` 打开后，面板顶部会出现与 RViz 相同数据源、阈值和颜色的
卡片：MPC 耗时、双臂/身体/头部位置误差（mm）与姿态误差（deg）、最近 5 秒趋势；
遥操事件总线（TELEOP/MIRROR/RUN/STICK/GRIP）和 control_input（TARGET/MIRROR/SPD）卡片；
遥操卡按左右两列对称排布（`L`/`R`、`WAIST L`/`WAIST R`、`GRIP L`/`GRIP R`）。
`BODY_TRACKING` 时小摇杆控制腰部：左摇杆显示 `WAIST L`（`XY` 或 `ROLL`，由 `body_stick_plane` 决定），
右摇杆显示 `WAIST R`（`ZYAW` 或 `PYAW`，由 `body_right_stick_plane` 决定）；底盘模式显示
`CHASSIS`（`XY`/`YAW`），普通模式显示 `STICK L`/`STICK R`。WBC state 晚于 `teleop_mode` 到达时也会
自动补上腰部语义。

遥操 HUD 只在 **TELEOP ON**（`teleop/mode_state.enabled=true` 且 `update_mode=true`）时显示；
TELEOP OFF 时整块隐藏（不再显示灰色 `TELEOP OFF` 卡片），事件总线/control_input 两张卡同步隐藏。

误差 HUD 只在 `fsm_state=OCS2(3)` 时显示；遥操卡按 `teleop/mode_state`、`teleop_mode` 的
enabled/active 显示，颜色与 RViz 一致。数据 10 Hz 刷新，命名空间机器人自动跟随其 namespace。
注意：独立面板仍是浏览器窗口（不是直接画在 3D 视口上的 overlay）；RViz HUD 的点击事件暂未迁移。

**WBC 模式迟到**：如果机器人连接得比控制器栈早（`/robot_description` 先出现），会话会以
非 WBC 模式加载；viser 在加载后 30 秒内继续观察图，发现 `/ocs2_wbc_controller/...`
话题出现后会自动重载该会话，补上 WBC 面板/全身控制。

**没有机器人时自动发现**：启用（默认）后，viser 在「当前没有任何机器人会话」时每 1.5 秒扫描一次
`*/robot_description`；发现默认工作空间（根命名空间）的机器人、或唯一一个命名空间机器人时自动
连接并把面板绑定到新浏览器。手动选择「空工作空间」会暂停自动加载（下一次点「刷新」或手动
选择机器人恢复）。

**旧连接清理 / 新连接速度**：仿真停止后（`robot_description` publisher 消失）约 **1–2 秒**释放旧会话；
释放旧会话时 picker 会显示“空工作空间”作为占位，但这是**程序化重置**，不会被当成用户手动选择空工作空间，
自动发现会继续；
之后新仿真启动时，约 **1.5–2.5 秒**自动发现并连接新机器人（无需手动刷新）。

机器人/仿真重启或浏览器刷新时：旧会话在无数据宽限后自动释放；新会话创建前会重新检查
ROS 图并校验接口连接；已加载的机器人重新出现在新浏览器里会直接绑定面板，不再重复触发切换。

`launch.py` 先启动 Viser 服务器（浏览器可立即打开），再加载可视化依赖；它把可视化坐标系设为
`world`、画面按 60 Hz 刷新，并默认一直等待机器人描述。固定基座可以把坐标系留空，模型会固定
在场景原点。

命令行参数：

```bash
python launch.py                       # 默认：碰撞网格按需加载
python launch.py --collision-meshes    # 启动时加载碰撞网格（更慢）
python launch.py --robot-timeout 10    # 等机器人描述的秒数（0 = 一直等）
```

## 界面

### 显示

- **选择命名空间**：当前要看、要操作的那一台。控制器列表也只显示这一台。
- **可视化坐标系**：固定基座用「URDF 根（固定）」，模型放在场景原点。移动底盘（例如 G1D）选 `world`、`map` 或 `odom`，模型和拖拽手柄落在同一地面。留在固定根时，世界系里的手柄会和机器人高低错开。点「刷新坐标系列表」更新可选项。
- **显示 Visual / Collision**：开关外观网格和碰撞网格。
- **显示双臂当前目标**：画出控制器上一次的双臂目标，用来对照手是否跟上。HOLD 里也能看。
- **语言**：中文或 English。

### 状态

| 按钮 | 作用 |
| --- | --- |
| HOME | 回零，点击后需要确认 |
| HOLD | 保持当前位置 |
| OCS2 | 笛卡尔和全身控制。拖拽手柄、全身开关在这个状态下使用 |
| MOVEJ | 关节空间。关节滑条在这个状态下发送 |
| 切换姿态 | 仅在 HOME 下可用 |

全身控制只在 OCS2、并且当前是全身控制器时出现，开关与 RViz 一致：

- 底盘解锁、左臂启用、右臂启用、双臂耦合、参考关节
- 身体模式：自由、竖直、跟随、锁定、自定义
- 头部模式：禁用、追踪、注视、朝前

能力信息尚未到达时，面板显示「等待 WBC 能力信息」。

### 拖拽位姿

OCS2 下可以拖左右臂手柄。

- 身体手柄在身体模式为「跟随」、且头部模式不是「朝前」时出现。
- 头部手柄在头部模式为「追踪」时出现。

**末端指令模式**

- 连续发布：拖动过程中持续发给机器人。
- 单次发布：拖到目标位置后，点「发送末端位置」才发。

切入 OCS2 时，手柄会移到当前手臂位置。这次对齐不会作为指令发出；紧接着的很短时间里，拖动也不会发出，避免把跳到当前位置当成新目标。页面打开时如果机器人已经在 OCS2，手柄保持当前显示，不会因为刚打开就自己跳一次。

身体、头部手柄第一次出现时会先对准当前目标，这次对准同样不会发出。

### 关节、腰、夹爪和控制器

- **关节控制**：按身体、头、左右臂、左右手分类。类别和滑条顺序以控制器上的 `body_joints` / `head_joints` / `left_joints` / `right_joints` 名单为准，与控制器 `joints` 的相对顺序一致。OCS2 里调末端位姿，MOVEJ 里拖关节滑条后点「发送目标位置」。
- **腰部控制**：调用接口的 `get_waist_lifting_enabled()`，只有控制器参数 `waist_lifting_enabled` 为真时出现。可以升降、转向，或发送腰部 x / z / phi。参数为假或未声明时不创建这组控件，也不查询 `body_link3`。
- **末端执行器**：打开或关闭左、右夹爪。
- **控制器配置**：只列出当前这台机器人上的控制器，可改持续时间和插值等参数。
- **驱动层配置**：检测到 M6 CCS 时可以改控制模式和阻抗参数。

## 配置

常用项在 `ROS2ViserConfig` 里。不改则使用下表的默认值。`launch.py` 静态覆盖
`visualization_frame` 与 `update_rate` 两项；`robot_description_timeout`、`load_collision_meshes`
由命令行参数控制（见上一节）。

| 项 | 默认 | 什么时候改 |
| --- | --- | --- |
| `visualization_frame` | 空 | 移动底盘设为 `world`、`map` 或 `odom`。空表示模型固定在场景原点 |
| `robot_description_topic` | `/robot_description` | 指定要打开的那一台。保持默认时，只有一台就自动加载，多台则在界面里选 |
| `update_rate` | 30 | 画面刷新频率（Hz） |
| `panel_rate` | 15 | 侧边栏面板刷新频率（Hz），与 3D 渲染解耦 |
| `render_delay_sec` | 0.03 秒 | 动态底盘时同步 TF 与关节插值的播放缓冲时长（`0` 关闭缓冲） |
| `language` | `zh` | `zh` 或 `en` |
| `marker_continuous_publish` | 关 | 打开后拖拽时持续发位姿；关掉则要点发送按钮 |
| `show_current_target_axes` | 开 | 是否显示双臂当前目标坐标轴 |
| `enable_fsm_panel` | 开 | 关掉则不显示状态面板 |
| `enable_joint_panel` | 开 | 关掉则不显示关节面板 |
| `enable_gripper_panel` | 开 | 关掉则不显示夹爪面板 |
| `enable_end_effector_marker` | 开 | 关掉则不显示拖拽手柄 |
| `robot_description_timeout` | 30 秒 | 等待机器人描述的时间。`0` 表示一直等；launch 默认传 `0` |
| `load_collision_meshes` | 关 | 启动时是否加载碰撞网格；关掉时首次勾选「显示 Collision」再懒加载 |
| `auto_discover_interval` | 1.5 秒 | 没有加载机器人时定时扫描 ROS 图的间隔；`0` 关闭 |
| `auto_load_discovered_robot` | 开 | 扫描到机器人后自动连接（默认工作空间优先；多个命名空间时等用户选择）|
| `auto_load_settle` | 0.5 秒 | 发现机器人后先观察图多久再连接，等控制器（WBC/action）话题出现 |
| `wbc_mode_reload_timeout` | 30 秒 | 加载后多久内检测到迟到的 WBC 模式会自动重载会话；`0` 关闭 |
| `wbc_mode_watch_interval` | 1 秒 | WBC 模式检查间隔 |
| `enable_error_hud` | 开 | 每个浏览器显示跟踪误差 / MPC HUD（与 RViz TargetErrorDisplay 同步）|
| `enable_teleop_hud` | 开 | 每个浏览器显示遥操 HUD（与 RViz TeleopModeDisplay 同步）|
| `hud_rate` | 10 | HUD 刷新频率（Hz）|
| `hud_panel_dock` | float | 独立 HUD 面板位置：`float`（默认左上角）/ `right` / `left` / 空 |
| `hud_panel_float_x` | 16 | 悬浮 HUD 距视口左侧的像素 |
| `hud_panel_float_y` | 16 | 悬浮 HUD 距视口顶部的像素 |
| `hud_transparent` | 开 | 半透明玻璃 HUD 面板/卡片，3D 画面可见；关掉为纯白卡片 |
| `hud_panel_width` | 340 | 独立 HUD 面板初始宽度（卡片 min-width 300，防止内容挤压）|
| `prune_remove_missing_after` | 1.5 秒 | `robot_description` publisher 消失后多久释放旧会话（仿真停了快速清理）|
| `prune_stale_robots_after` | 5 秒 | publisher 还在但没有数据时，多久隐藏机器人 |
| `prune_check_interval` | 0.5 秒 | 旧会话清理检查间隔 |

```python
from ros2_viser import ROS2ViserVisualizer, ROS2ViserConfig

config = ROS2ViserConfig(visualization_frame="world")
visualizer = ROS2ViserVisualizer(config)
visualizer.start()
```

用完调用 `visualizer.stop()`。也可以写成 `with ROS2ViserVisualizer(config) as visualizer:`，退出时自动停。

## 安装

```bash
cd ros2-viser
pip install -e .
```

需要已有 ROS 2 环境，以及 `ros2-robot-interface` 和 `viser`。

## 许可证

Apache-2.0
