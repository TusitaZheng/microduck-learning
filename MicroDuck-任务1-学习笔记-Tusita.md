# MicroDuck 任务 1「两种身体，一个闭环」学习笔记 — Tusita

基础实践路线：已有策略回放 + 参数实验（Mac，无显卡）

## 环境记录

| 项 | 记录 |
|---|---|
| 机器 / 系统 | Mac（macOS），无显卡 |
| 仓库获取 | every-embodied 稀疏克隆（gh-proxy）：`examples/` + 专题 05 / 07 / 08，约 182 MiB；直连 GitHub、PyPI、清华镜像均超时 |
| Python | uv 虚拟环境 Python 3.11.16（`~/every-embodied/.venv`） |
| 已装 | mujoco 3.7.0、ruckig 0.19.4（阿里云镜像，`UV_HTTP_TIMEOUT=600`） |
| 任务 1 补装 | onnxruntime、matplotlib、imageio、imageio-ffmpeg、jupyterlab（requirements.txt，阿里云镜像）；`import mujoco, onnxruntime, matplotlib, imageio` 输出 `ok` |
| 策略模型 | `BEST_alpha_walking.onnx`（775K），预先放入 `~/.cache/microduck-learning/` 并校验 SHA-256，未走 Hugging Face 在线下载 |
| GUI 注意 | MuJoCo 图形界面用 `.venv/bin/mjpython`，普通脚本用 `python`；Jupyter 服务器终端不能关，关了浏览器端会断连 |

## 小鸭子回放（notebook 00_MuJoCo策略控制_HelloWorld）

站稳 → 前进 0.30 m/s → 左转 0.50 rad/s → 停止，累计闭环 550 步，闭环检查通过。

| 阶段 | 命令 | 实际记录 |
|---|---|---|
| settle 站稳 | [0, 0, 0] | 位移 dx_m = 0.0023 m，站得住 |
| forward 前进 | [0.30, 0, 0] | 前进位移 dx_m = 0.475 m |
| turn_left 左转 | [0, 0, 0.5] | 转向 yaw_change = 0.782 rad（约 45°） |
| stop 停止 | [0, 0, 0] | 最后 1 秒平均速度 0.00053 m/s，几乎完全停住 |

回放视频：`microduck_forward_turn_stop.mp4`（本地 outputs/control_helloworld/）。

## 改命令实验：速度死区

把前进速度从 0.30 改成 0.15 m/s，整本重跑（Kernel → Restart & Run All；
注意 notebook 末尾会关闭视频 writer 和 sim，不能只重跑前进一格，
重跑前先备份默认输出）。

| 前进命令 | 前进位移 dx_m | 左转 yaw_change |
|---|---|---|
| 0.30 m/s | 0.475 m | 0.782 rad |
| 0.15 m/s | 0.0056 m | 0.118 rad |

现象：命令减半，位移不是减半，而是几乎归零。说明该策略存在速度死区：
命令低于阈值时，策略选择站稳而不是慢走。notebook 中 `assert dx_m > 0.3`
因此触发 AssertionError，属预期现象，数据本身即结论。

## 控制流程图

```mermaid
flowchart LR
    A[Python 速度命令<br/>vx, vy, yaw_rate] --> B[构造观测 obs 1×61<br/>命令占 48:51 三维]
    B --> C[ONNX 策略推理<br/>50 Hz]
    C --> D[动作 action 1×14<br/>14 个关节目标偏移]
    D --> E[默认关节角 + action_scale × action<br/>写入 data.ctrl]
    E --> F[MuJoCo 物理更新<br/>200 Hz, mj_step]
    F --> G[新状态：关节角/速度/传感器]
    G --> B
```

一句话：速度命令是「想怎么走」，策略输出是「关节怎么动」，两者不能互换；
停止 = 命令归零让策略继续站稳，不是关电机。

## 两种机器人关节与动作接口对照

| 对照项 | 小鸭子 MicroDuck | 小螃蟹 Jumper |
|---|---|---|
| 身体形态 | 双足（两条腿） | 六足（六条腿） |
| 关节 / 自由度 | 14 个关节目标（action 维度 14） | 整机 22 自由度（不等于腿数，也不要假设全部参与行走） |
| 观测 | obs[1,61]，其中 [48:51] 是速度命令 [vx, vy, yaw_rate] | 待查上游 tasks/jumper 任务配置 |
| 动作接口 | 策略输出 14 维偏移 → 默认关节角 + action_scale × action → data.ctrl 位置执行器 | 待查上游配置 |
| 控制频率 | 策略 50 Hz，物理仿真 200 Hz | 待查 |
| 步态要点 | 策略实时平衡：站稳也要持续推理，关节目标不能清零 | 三足步态：六条腿分两组交替支撑，支撑组切换会影响稳定性 |
| 本任务做什么 | 回放已有行走策略：站稳→前进→左转→停止，再改一次命令对照 | 阅读模型与步态 notebook，定位关节/观测/动作定义（纯阅读，不训练） |
| 共同闭环 | 状态 → 观测 → 策略 → 关节目标 → 物理仿真 → 状态 | 同左 |

## 踩过的坑

1. 大仓库直连克隆失败 → 稀疏克隆只取需要的目录；PyPI/清华镜像超时 → 阿里云镜像 + `UV_HTTP_TIMEOUT=600`。
2. uv 虚拟环境没有 pip，notebook 的自动安装会失败 → 提前用 `uv pip install -r requirements.txt` 补装。
3. 策略文件在线下载不可靠 → 预先放入本地缓存并校验 SHA-256。
4. 改命令重跑会覆盖默认视频/报告，且末尾关闭 writer/sim → 先备份输出，再 Restart & Run All 整本重跑。
5. Jupyter 服务器终端关闭后浏览器端断连（Server Connection Error）→ 服务器终端保持开启。
