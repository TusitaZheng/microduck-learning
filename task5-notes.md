# MicroDuck Task05：球平衡与 FastSAC——训练流程、模型导出与评测

> Datawhale 第 87 期《MicroDuck》组队学习 · Task05 学习笔记（normal 模式）
>
> **实际执行范围（如实说明）：** 我的电脑没有 NVIDIA GPU，本节没有实际完成 FastSAC 训练，也没有生成自己的 checkpoint / ONNX / 回放视频。本文是基于课程教程的**代码与训练链路导读 + 可复现实验方案**：把环境、观察、动作、奖励、训练、保存、回放、导出和评测串成一条完整链路，并标出将来在 CUDA 机器上应记录的证据。文中出现的训练数字均来自教程的本地复现记录，不是我的实验结果。

## 资料来源与署名

- Datawhale Every Embodied《MicroDuck 与 Jumper 联合组队学习指南》：<https://github.com/datawhalechina/every-embodied/blob/main/16-专题组队学习/08-MicroDuck与Jumper联合组队学习/学习指南.md>
- Datawhale Every Embodied《MotrixLab：MicroDuck 球平衡与 FastSAC 训练》：<https://github.com/datawhalechina/every-embodied/blob/main/16-专题组队学习/05-MicroDuck运动策略与任务开发专题/01-任务资料/05-MotrixLab-MicroDuck球平衡与FastSAC/README.md>
- MotrixLab 上游项目（Motphys）：<https://github.com/Motphys/MotrixLab>
- MicroDuck 机器人模型来源见教程所引 Pollen Robotics MicroDuck 项目。

本文只做学习整理与引用，模型、代码、视频和任务配置的来源与许可沿用上述课程与上游项目说明。

---

## 1. 这一节到底在学什么

前面几节主要是在**运行别人训好的策略**：给观测（observation），模型输出动作（action），仿真向前走一步。Task05 要往前走一层：**看懂一次训练是怎样发生的**。

球平衡任务的画面很直观：MicroDuck 站在一个可以自由滚动的球上。球不是固定平衡台——脚底投影一旦偏离球心，球就会滚走，机器人必须靠全身 14 个关节不断调整，把球重新拉回双脚下方，同时保持身体直立。

这一节真正要掌握的不是“把命令跑起来”，而是这条链：

```text
环境重置 → 构造观测 → 策略输出动作 → 物理步进
    ↑                                      ↓
参数更新 ← 损失 ← 轨迹/经验采样 ← 奖励与终止判断
    ↓
保存 checkpoint → 回放评测 → 导出 ONNX → 核对输入输出
```

只要能沿着代码把这条链讲清楚，即使这次没有 GPU 真训练，也完成了本节最重要的认知目标：知道每个环节的输入、输出和失败时会留下什么证据。

## 2. 先分清两条路线：PPO 篮球 vs MotrixLab FastSAC

课程里其实有两条“站球平衡”路线，**不是同一个模型换个名字**，checkpoint 和 ONNX 不能互换：

| 项目 | microduck-playground 篮球任务 | MotrixLab 球平衡 |
| --- | --- | --- |
| 训练算法 | PPO | Motrix FastSAC |
| Actor 结构 | 带记忆的 LSTM blind actor | manager-based MLP actor |
| Actor 是否读球状态 | 主要依赖本体感觉 | 读取球相对位置与相对速度 |
| 观察契约 | 61 维 recurrent 接口 | Actor 54 维、Value 63 维 |
| 更适合学习 | 本体感觉 + 时序记忆 | 任务工程链路 + 异步采样 + FastSAC |

这是我这节最大的收获之一：**环境、观察、奖励、训练器任何一个变了，策略学到的控制方式就会变。** 以后看到一个 `.onnx` 文件，不能只问“能不能跑”，要先问它的 observation contract（观察契约）是什么：多少维、每一维是什么、归一化怎么做、动作怎么缩放。

还有一个细节很有意思：任务名叫 `microduck-ball-balance`，源码里还有 `basketball.xml`，但官方画面里的球是绿色条纹的西瓜样式。物理上它仍是半径 0.14 m、质量 0.45 kg 的自由球体，条纹只是视觉材质。**不能只看文件名判断任务内容，也不能把换贴图说成研究了真实西瓜的物理。**

## 3. 任务结构：54 维观察 → 14 维动作

### 3.1 场景

- 机器人：MicroDuck，14 DoF（自由度）。
- 球：自由刚体，半径 0.14 m，质量 0.45 kg。
- 基座初始高度：`0.12 + 2 × 0.14 = 0.40 m`，让双脚从球顶附近开始。
- 默认回合长度：20 秒。
- 控制步长 0.02 s，仿真步长 0.005 s（即一个控制步里跑 4 个物理步）。

### 3.2 Actor 与 Value 的观察为什么不一样

这是理解 SAC 类算法的一个好入口。Actor 是真正部署时用的策略，Value/Q 网络只在训练时帮忙判断“这个状态好不好”，所以 Value 可以看特权信息（privileged information），Actor 不能偷看部署时拿不到的东西。

| 观察项 | Actor | Value | 作用 |
| --- | ---: | ---: | --- |
| 投影重力 | 3 | 3 | 判断身体是否直立 |
| 基座角速度 | 3 | 3 | 判断倾倒趋势 |
| 球相对位置 | 3 | 3 | 球在身体坐标系中的位置 |
| 球相对速度 | 3 | 3 | 球相对机器人如何滚动 |
| 关节位置 | 14 | 14 | 相对默认姿态的偏移 |
| 关节速度 | 14 | 14 | 脚和身体的运动速度 |
| 上一动作 | 14 | 14 | 约束动作连续性 |
| 基座线速度 / 球世界状态 | — | 9 | Value 的特权状态 |
| **合计** | **54** | **63** |  |

我自己的理解：球平衡是强耦合问题——机器人动，球也动；球动，又反过来改变支撑点。Actor 能直接读球的相对位置和速度，相当于把最关键的外部状态显式告诉它，学习难度比“只靠本体感觉猜球在哪”的 blind actor 低。代价是部署时必须有办法估计球状态，这正是两条路线取舍不同的地方。

### 3.3 动作

动作是 14 维关节位置目标，经 `action_scale=0.5` 缩放后加到默认站立姿态上，再由位置执行器、PD 增益和力矩限制完成底层控制。

注意：策略输出的是**控制目标**，不是直接改球的位置，也不是给球施加脚本速度。球的运动完全来自接触物理——这一点决定了它学到的是真平衡，而不是动画。

## 4. 奖励与终止：把“站稳”翻译成数字

奖励设计是把人类目标翻译成可优化信号。这一节的主要奖励项：

- `upright`：身体保持直立；
- `base_height`：基座高度维持在站球高度附近；
- `ball_under_feet`：球心保持在双脚中点下方——这是任务核心；
- `dof_default`：避免关节无意义地大幅偏离默认姿态；
- `action_rate_l2`、`limits_dof_pos`：抑制抖动和撞关节限位；
- `undesired_contacts`：惩罚躯干等非足端部位的不期望接触。

终止条件包括：基座过低、姿态严重倾斜、球滚出脚底范围、关节角/速度异常。

我的体会：奖励不是越多越好，而是要能回答三个问题——**什么算成功（ball_under_feet + upright）、什么算作弊或难看（抖动、撞限位、躯干触地）、什么时候该停（终止条件）**。另外教程明确说物理域没有做质量、摩擦、执行器增益随机化，随机性主要来自初始状态和观察噪声，所以**不能把仿真训练结果直接当成 sim-to-real 保证**。这个边界意识比跑通命令更重要。

## 5. FastSAC 训练流程：采样和更新怎样配合

SAC（Soft Actor-Critic）是 off-policy 算法：经验可以存进 replay buffer 反复用，不像 PPO 那样用完就扔。FastSAC 在此基础上做并行化和异步化，目标是把采样吞吐拉高。

结合教程配置，我把一次训练理解为四个角色：

1. **Collector（采样器）**：在大量并行环境里用当前策略跑，产生 `(obs, action, reward, next_obs, done)` 经验。默认配置 2048 个并行环境，异步 collector 请求 CUDA 推理。
2. **Replay buffer（经验池）**：存经验，训练时随机抽 batch（默认 replay batch 2048），打破时间相关性。
3. **Learner（学习器）**：抽 batch 计算损失——Q 网络学“这个动作值多少”，Actor 学“往价值高的方向出动作，同时保持足够探索（熵）”——然后更新参数。
4. **Checkpoint / 评测**：周期性保存模型；训练后用 `play` 闭环推理、录视频、导出 ONNX。

默认配置（教程所引公开配置）：并行环境 2048、FastSAC 学习迭代 20000、控制步长 0.02 s、仿真步长 0.005 s、replay batch 2048。

教程里的一次本地复现记录（**不是我的结果**，仅用于理解量级）：训练到 5,202 / 20,000 iterations 时，最近回合 return 约 +68.71、回合长度约 570.6 steps、采样吞吐约 14,334 env-steps/s，并从 `model_0005002.pt` 录了 10 秒回放。教程特意强调：这只是验证“环境—训练—保存—回放—导出”链路的短训练，**不能包装成已收敛的最佳策略，也不是官方基准**。我觉得这个诚实标注值得学：报数字必须同时报口径。

## 6. 可复现实验方案（有 CUDA 时照此执行并记录）

以下命令按教程整理的 MotrixLab 0.4.0 新版 `mxlab` 入口。**我本次未实际执行**，列在这里作为下一步实操清单；真正执行时应把每一步的实际输出补进本节。

### 6.1 固定版本安装

```bash
git clone https://github.com/Motphys/MotrixLab.git
cd MotrixLab
git checkout --detach 24796cff1c00591bd327378df93461e1c4a9f89c
git lfs pull
uv sync --frozen --all-packages --extra cuda
source .venv/bin/activate   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
```

检查入口与 CUDA（报错求助时附上这些版本信息）：

```bash
git rev-parse HEAD
python --version
mxlab --version
python -c "import sys, torch; print(sys.executable); print(torch.__version__); print(torch.cuda.is_available())"
mxlab --help
```

要点：`cuda` extra 不能省，默认异步 collector 会请求 CUDA；新版没有 `scripts/train.py`，入口统一为 `mxlab train / play / export-onnx`；不要混用新旧两版的依赖与命令。

### 6.2 先做 smoke test，再谈完整训练

完整训练前先用 64 个环境、10 轮更新验证链路（采样→更新→保存）：

```bash
mxlab train \
  task=microduck-ball-balance/motrix.fastsac \
  num_envs=64 \
  play_num_envs=4 \
  algo.asynchronous=false \
  algo.agent.learning_starts=0 \
  algo.agent.buffer_size=8 \
  algo.agent.batch_size=64 \
  algo.agent.num_updates=1 \
  algo.trainer.num_learning_iterations=10 \
  algo.agent.compile=false \
  algo.trainer.async_options.collector_compile=false \
  play=false
```

这组小参数的逻辑：缩小经验池、取消预热等待，让短程运行就能进入参数更新；同步模式便于看日志。**先证明链路通，再放大规模**——这是避免“跑了几小时才发现没保存”的基本纪律。

### 6.3 完整训练

```bash
mxlab train \
  task=microduck-ball-balance/motrix.fastsac \
  play=true \
  algo.agent.compile=false \
  algo.trainer.async_options.collector_compile=false
```

注意 `play=true` 是**训练结束后**载入策略打开仿真窗口，不是跳过训练直接推理；无图形界面的服务器用 `play=false` 再录视频。训练产物写入：

```text
runs/microduck-ball-balance/motrix/torch/fastsac/<timestamp>/
```

### 6.4 回放、录制与导出 ONNX

```bash
# 闭环推理
mxlab play env=microduck-ball-balance num_envs=16

# 无桌面录制 10 秒视频
mxlab play env=microduck-ball-balance num_envs=1 record_video=true record_seconds=10 record_width=640 record_height=480

# 导出 ONNX（指定训练目录，不是 checkpoint 文件）
mxlab export-onnx run_dir=runs/microduck-ball-balance/motrix/torch/fastsac/<本次训练目录> output=outputs/motrix_ball_balance_latest.onnx opset=11
```

导出后必须核对报告打印的**输入输出形状**（应与 54 维观察 → 14 维动作契约一致）和 PyTorch/ONNX 数值误差。单独复制一个 `.pt` 可能缺 `metadata.json` 里的环境与归一化配置，checkpoint 要和训练目录一起保留。

## 7. 评测应该看什么（而不是只看一条 return 曲线）

如果将来真跑，我会按下面这张表记录，避免只挑最好看的数字：

| 维度 | 记录什么 | 为什么 |
| --- | --- | --- |
| 训练配置 | Git 提交、Python/PyTorch 版本、并行环境数、迭代数、随机种子、设备 | 没有口径的数字不可复现 |
| 过程指标 | 回合 return、回合长度、采样吞吐、是否出现 NaN/崩溃 | 判断是在学习还是在发散 |
| 策略表现 | 固定种子多回合存活时间、球心偏移、终止原因分布 | 单回合视频会挑樱桃 |
| 导出核对 | ONNX 输入输出形状、与 PyTorch 的数值误差 | 防止“导出了但契约错了” |
| 边界声明 | 是否做域随机化、是否跨 seed、是否真机 | 仿真结果 ≠ sim-to-real 保证 |

对照实验的纪律也来自课程指南：同模型、同场景、同命令、同种子，每次只改一个条件；已有模型回放要标注为回放，自己训练的结果才叫训练结果。

## 8. 常见坑（教程整理 + 我的理解）

1. **找不到 `scripts/train.py`**：新版已迁移到 `mxlab` 入口，更新命令而不是补建文件。
2. **`collector_inference_device='cuda' requested CUDA, but CUDA is unavailable`**：安装时漏了 `--extra cuda`，或机器确实没有可用 CUDA——像我这次的情况，那就老实做导读，不假装训过。
3. **`collector booting...` / `learner ready` 后长时间没动静**：异步训练启动中，首次运行要编译内核，先看 collector 日志和训练计数，不要把等待当文件缺失。
4. **画面变成弹球示例**：启动了别的 demo 任务；球平衡的 task 名是 `microduck-ball-balance/motrix.fastsac`。
5. **拿旧教程的 61 维 ONNX 往这条链路上套**：观察契约不同（61 vs 54），必然对不上——先查契约再查代码。
6. **只复制 `.pt` 文件**：可能丢 `metadata.json`，回放/导出要指向完整训练目录。

## 9. 本节小结与下一步

这一节我没有真训练，但把训练这件事拆清楚了：

- **任务**：自由滚动球上的全身平衡，核心奖励是球心回到双脚下方；
- **接口**：Actor 54 维（含球相对状态）→ 14 维关节位置目标，Value 63 维可看特权信息；
- **算法**：FastSAC 用 replay buffer + 异步 collector 把 off-policy 采样吞吐拉高；
- **工程链**：固定版本 → smoke test → 训练 → checkpoint → 回放录制 → ONNX 导出核对；
- **诚实边界**：短训练数字只证明链路通；无域随机化、无跨 seed 统计时，不谈收敛与 sim-to-real。

下一步（有 CUDA 环境时）：先跑 64 环境 smoke test 并保存日志，再决定是否放大到默认配置；把实际配置、return/长度曲线、多回合评测和回放视频补进本文第 6、7 节，替换掉现在的“方案”状态。

---

*引用说明：本文结构与关键参数整理自 Datawhale Every Embodied 课程教程（见文首来源），命令与配置以教程所引 MotrixLab 0.4.0 固定提交为准；未实际执行的步骤已在文中明确标注。*
