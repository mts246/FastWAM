# WAM 单任务 Sim-Real Post-Training 实验计划

## 目标

在只有几十条目标任务真机数据的条件下，验证：

1. SimFoundry 仿真数据与真机数据混合 SFT，能否提高真机成功率和泛化性。
2. 在复刻仿真环境中进行 RL，能否进一步提高真机成功率、速度和恢复能力。
3. SimFoundry 仿真评测能否可靠预测真机策略排名，从而减少真机评测次数。

整体路线：

```text
Real-only SFT baseline
    ↓
Sim + Real mixed SFT
    ↓
Digital cousins / augmentation
    ↓
Simulation RL + Real SFT anchor
    ↓
少量严格配对的真机评测
    ↓
建立 sim-real 相关性，用仿真筛选后续 checkpoint
```

---

# P0：统一实验协议和修复数据采样

这是所有实验的前置条件，优先级最高。

## P0.1 显式控制 Sim/Real Mixing Ratio

当前配置直接拼接 sim 和 real dataset，实际采样比例容易由总 frame 数和 episode 长度隐式决定。

需要改成：

```text
Real DataLoader
Sim DataLoader
    ↓
每个 batch 显式采样固定数量的 real/sim 样本
```

建议首轮测试：

```text
alpha_sim = {0, 0.50, 0.75, 0.90, 1.0}
```

若 effective batch size 为 128：

```text
alpha=0.50：64 sim + 64 real
alpha=0.75：96 sim + 32 real
alpha=0.90：约 115 sim + 13 real
```

## P0.2 固定训练计算量

不能继续使用固定 `num_epochs` 比较不同数据量，因为加入 sim data 后每个 epoch 的更新次数会增加。

所有对照实验统一：

```text
max_steps
effective batch size
learning-rate schedule
初始化 checkpoint
checkpoint selection rule
```

建议先保持当前 effective batch size 128，将训练改为固定 `max_steps`。

## P0.3 分离验证集

不要只报告混合 val loss。至少建立：

```text
Real-Val-Offline
Sim-Val-ID
Sim-Val-OOD
Real-Eval-ID rollout
Real-Eval-OOD rollout
```

Real 和 Sim 的 validation metric 必须分别记录。

## P0.4 检查 Action/State/Normalization 一致性

必须验证：

- sim/real action 维度和语义一致；
- delta action 坐标系一致；
- 控制频率一致；
- gripper action 一致；
- state normalization 使用相同物理语义；
- sim action 分布没有明显超出 real 范围；
- camera 顺序、拼接方式、分辨率一致。

输出以下分布对比：

```text
每个 action dimension 的 mean/std/min/max
每个 state dimension 的 mean/std/min/max
轨迹长度分布
action velocity/acceleration/jerk
padding 和 static-head 比例
```

## P0 完成标准

```text
Mixing ratio 可精确控制
不同实验 gradient step 完全一致
Sim/Real 验证指标分离
Action/state interface 检查通过
```

---

# P1：验证 Digital Twin 基础可信度

在生成大量数据或训练 RL 之前，先确认 canonical twin 没有明显接口和动力学错误。

## P1.1 重建场景数量

第一阶段只需要：

```text
1 个高质量 canonical digital twin
```

该 twin 对应真实部署工位，重点保证：

- 相机内外参；
- 机器人基座和桌面位置；
- 目标物体尺度；
- 碰撞几何；
- 关节和夹爪控制；
- 任务成功判定；
- 初始状态分布。

## P1.2 构造配对初始状态

建议建立：

```text
5 × 5 object-pose grid = 25 个初始位置
每个位置固定 rotation seed
```

Sim 与 Real 使用同一组位置和旋转。

真机可使用：

- 桌面标记；
- AprilTag；
- 定位夹具；
- 外部位姿估计；

控制 reset 误差。

## P1.3 开环轨迹对比

将同一条真机 demonstration action 在 sim 中回放，比较：

```text
末端轨迹误差
物体轨迹误差
接触发生时刻
最终物体位姿
任务阶段完成情况
```

至少选择：

```text
5 条正常成功轨迹
5 条接近失败边界的轨迹
```

## P1.4 初始策略 Sim/Real 对比

选择已有的 3～5 个 checkpoint：

```text
预训练 zero-shot
Real-only early checkpoint
Real-only middle checkpoint
Real-only final checkpoint
当前 mixed checkpoint
```

在 25 个配对初始状态上分别执行。

## P1 完成标准

```text
相同动作在 sim/real 中产生方向一致的状态变化
主要失败阶段一致
不同 checkpoint 的粗略性能排序基本一致
```

若排序完全相反，先修 twin，不进入大规模 mixed SFT 或 RL。

---

# P2：建立 Real-only / Sim-only / Mixed SFT 基线

这是最重要、最应该优先获得真机结论的实验。

## P2.1 核心实验组

```text
S0：预训练 WAM，zero-shot
S1：Real-only SFT
S2：Sim-only SFT
S3：Mix，alpha_sim=0.50
S4：Mix，alpha_sim=0.75
S5：Mix，alpha_sim=0.90
```

所有实验：

```text
3 个随机种子
固定 max_steps
固定 batch size
固定初始化 checkpoint
固定评测初始状态
```

## P2.2 数据量

第一轮使用：

```text
Real：全部几十条 trajectories
Sim：1000 条 trajectories
```

先确定 mixing ratio，不要同时改变 sim data 量。

## P2.3 真机评测候选

完成 sim validation 后，只选择以下策略进入第一轮真机：

```text
Real-only
最佳 Mixed
Sim-only
```

开发阶段每个策略先评测：

```text
25 次 ID rollout
25 次 Near-OOD rollout
```

使用相同初始状态并随机打乱策略执行顺序。

## P2.4 主要指标

```text
End-to-end success
各阶段 success
完成时间
Timeout
碰撞/安全事件
最终位置和角度误差
Action jerk
```

## P2 完成标准

建议继续投入 mixed training 的条件：

```text
相对 Real-only：
ID 成功率不下降超过 5 个百分点
Near-OOD 成功率提升至少 10 个百分点
至少 2 个训练 seed 趋势一致
```

---

# P3：Sim Data Scaling 和 Real Data Efficiency

只有 P2 证明 mixed SFT 有价值后再做。

## P3.1 Sim Data Scaling

固定 P2 的最佳 mixing ratio，比较：

```text
N_sim = {0, 100, 500, 1000}
```

目的：

- 判断 100 条 sim 是否已经足够；
- 判断收益是否随 sim data 增长；
- 判断 1000 条是否开始饱和或负迁移。

## P3.2 Real Data Efficiency

固定最佳 sim 配置，使用固定 real subsets：

```text
N_real = {5, 10, 20, all}
```

每个数量比较：

```text
Real-only
vs
Sim + Real
```

同一个 subset 必须被两种方法共享。

这组实验回答：

> 仿真数据是否真正减少了达到目标成功率所需的真机示范数量？

## P3 完成标准

输出：

```text
真机成功率 vs Sim trajectory 数
真机成功率 vs Real trajectory 数
```

如果加入更多 sim 只提高 sim success、不提高 real success，应停止盲目扩充同分布 sim 数据，转向场景多样性。

---

# P4：增加 Digital Cousins 和视觉增强

## P4.1 推荐场景数量

在 1 个 canonical twin 基础上增加：

```text
3 个 object cousins
3 个 scene/layout cousins
2 个 visual/lighting cousins
2 个 physics/control cousins
```

第一版共：

```text
1 canonical twin + 8～12 cousins
```

不需要手工重建十几个完整场景，优先程序化生成。

## P4.2 数据分配

建议 1000 条 sim trajectories 分布到多个环境：

```text
Canonical twin：约 30%
Cousins：       约 70%
```

保留至少 4 个从未参与训练的 cousins：

```text
1 个 object holdout
1 个 layout holdout
1 个 visual holdout
1 个 physics holdout
```

用于 Sim-Val-OOD 和 RL checkpoint selection。

## P4.3 Cousin 消融

```text
C0：Canonical twin only
C1：Twin + object cousins
C2：Twin + scene cousins
C3：Twin + object + scene cousins
C4：Twin + 全部 cousins
```

保持 sim trajectory 总数固定，避免“更多 cousin”同时意味着“更多数据”。

## P4.4 图像增强消融

当前 augmentation 总开关关闭，单独做：

```text
A0：Real-only
A1：Real-only + augmentation
A2：Best Mixed
A3：Best Mixed + augmentation
```

优先启用轻度：

- random crop；
- brightness/contrast；
- exposure/white balance；
- Gaussian noise；
- JPEG；
- defocus blur。

Motion blur 仅在真实图像确实存在明显方向性模糊时启用。

## P4 完成标准

```text
Held-out sim cousins 提升
Real Near-OOD 提升
Real ID 不明显退化
```

---

# P5：WAM Video/Action Loss 消融

WAM 同时训练 video 和 action，仿真视频可能使 representation 偏向 sim 外观。

需要比较：

```text
W0：Real-only，joint video + action

W1：Mixed，sim/real 都使用 video + action loss

W2：Mixed，sim 只使用 action loss，
    real 使用 video + action loss

W3：Mixed，降低 sim video loss，
    lambda_sim_video=0.1

W4：Mixed，冻结主要 video representation，
    只训练 action head / action LoRA
```

重点观察：

```text
Real success
Real video prediction quality
Sim/Real feature separation
Action distribution drift
```

若 W2/W3/W4 优于 W1，说明大量 sim video objective 正在损害真实视觉表示。

---

# P6：建立初步 Sim-Real 评测相关性

在开始 RL 前完成一次初步相关性验证。

## P6.1 Policy Zoo

构造至少 8 个、最好 12 个性能不同的策略：

```text
Zero-shot
Real-only early/middle/final checkpoints
Sim-only
不同 mixing ratios
Mixed + cousins
Mixed + augmentation
不同训练 seed
```

策略性能需要覆盖：

```text
低
中
高
```

如果所有策略都接近 0% 或 100%，无法可靠计算相关性。

## P6.2 评测协议

```text
每个 policy：
25 个固定 Sim 初始状态
25 个对应 Real 初始状态
```

随机策略可对每个位置重复 2 次，得到 50 次。

所有策略必须使用同一组位置、旋转和任务成功判定。

## P6.3 指标

```text
Pearson r：线性相关性
Spearman rho：排名相关性
Kendall tau：成对排名一致性
MMRV：最大排名违反
MAE：Sim/Real 成功率绝对误差
```

还要比较：

```text
Delta_sim  = 新策略 sim - baseline sim
Delta_real = 新策略 real - baseline real
```

## P6.4 防止循环验证

将 policy zoo 划分为：

```text
Calibration policies：
用于调 simulator 和评测协议

Holdout policies：
不参与 simulator tuning，
用于最终相关性验证
```

## P6 完成标准

可将仿真用于 checkpoint screening 的参考阈值：

```text
Holdout Spearman rho > 0.8
Holdout Pearson r > 0.8
MMRV 足够低
Top policies 没有严重 rank reversal
```

如果 rank correlation 高但 MAE 很大：

```text
仿真可以用于排序
不能用于预测绝对真机成功率
```

---

# P7：Simulation RL

仅在以下条件满足后启动：

```text
Mixed SFT 真机有效
基础策略在 sim 中已有非零成功率
Sim/Real 策略排序初步相关
Held-out sim cousins 已建立
```

## P7.1 RL 初始化

使用：

```text
最佳 Mixed SFT checkpoint
```

不要优先从原始预训练 WAM 或 Real-only policy 直接做 sparse-reward sim RL。

## P7.2 RL Objective

推荐：

```text
L_total =
    L_RL_sim
    + beta_real * L_SFT_real
    + beta_KL * KL(policy || SFT_reference)
```

Real SFT anchor 用于：

- 防止遗忘真实图像和动作；
- 限制策略利用 sim-specific dynamics；
- 降低训练初期策略崩溃。

## P7.3 RL 核心实验组

```text
R0：Best Mixed SFT，不做 RL

R1：Real-only SFT
    → Sim RL + Real anchor

R2：Mixed SFT
    → Sim RL，无 Real anchor

R3：Mixed SFT
    → Sim RL + Real anchor

R4：Mixed SFT
    → Sim RL + Real anchor + dynamics randomization
```

## P7.4 RL 算法优先级

### 优先方案

```text
冻结大部分 WAM
WAM 输出 reference action
小型 residual actor 输出动作修正
使用 SAC / TD3 / RLPD
```

优点：

- 实现简单；
- replay 可复用；
- 不容易破坏 WAM；
- 后续可接少量真机 RL。

### 全模型/LoRA RL

如果 action head 是 Gaussian/autoregressive，可以尝试 action-chunk PPO。

如果 action 通过 diffusion/flow/DiT 生成，应采用能正确处理生成过程 likelihood 的 ReinFlow、Diffusion PPO 或 Flow-GRPO/GSPO，不能直接套普通 PPO/GRPO。

## P7.5 Reward

主要 reward：

```text
成功：1
失败/超时：0
```

可增加：

- task stage progress；
- completion time penalty；
- collision penalty；
- excessive force penalty；
- workspace violation；
- action jerk。

最终 checkpoint 选择以 binary success、完成时间和安全指标为准，而不是只看 shaped return。

## P7.6 Checkpoint Selection

不能使用 RL training twin 选择最终 checkpoint。

使用：

```text
Held-out sim cousins 上
连续 3 次评测平均表现最好的 checkpoint
```

## P7 完成标准

进入真机前至少满足：

```text
Held-out sim success 提升 ≥10 个百分点
或完成时间下降 ≥20%
无碰撞、jerk、动作幅度明显恶化
多个训练 seed 趋势一致
```

---

# P8：最终真机评测

## P8.1 最终比较策略

至少比较：

```text
F0：Real-only SFT
F1：Best Mixed SFT
F2：Best Mixed + Cousins/Augmentation
F3：Best Mixed + Sim RL + Real anchor
```

Sim-only 可作为分析项，但不是主要部署候选。

## P8.2 真实评测条件

### ID

- 原物体；
- 原背景；
- 原相机；
- demonstration 支持范围内的位置。

### Near-OOD

- 位置范围扩大 20%～30%；
- rotation 范围扩大；
- 光照变化；
- 轻度背景 clutter；
- 相近的新物体实例。

### Far-OOD

- 新物体实例；
- 新场景布局；
- 遮挡；
- 相机视角变化；
- 不同接触/摩擦条件。

## P8.3 Trial 数量

开发评测：

```text
每个 policy × 每个 condition：20～25 次
```

正式评测：

```text
每个 policy × 每个 condition：50 次
```

如果要可靠区分约 20 个百分点的成功率差异，建议增加到约 80 次/策略。

## P8.4 统计方式

报告：

```text
成功率及 Wilson 置信区间
相同初始状态下的 paired comparison
McNemar test 或 paired bootstrap
完成时间分布
各阶段失败率
安全事件
```

不要只报告 best-of-N 或挑选成功视频。

---

# P9：仿真评测的最终使用方式

即使相关性很好，也不建议完全取消真机评测。

推荐后续流程：

```text
所有 checkpoint：
在 Sim-ID + Sim-OOD 上大规模评测

Sim 筛选出的 Top 2～3：
进入少量真机 audit

重要 release：
执行完整真机评测
```

仿真适合：

- checkpoint 筛选；
- regression test；
- OOD stress test；
- failure-stage 分析；
- 寻找困难初始状态；
- 指导真机 DAgger/HiL 数据采集。

仿真不应未经校准地用于：

- 预测绝对真机成功率；
- 取代安全认证；
- 取代最终部署验收。

---

# 最小执行版本

如果资源有限，先只做以下步骤：

```text
1. 显式实现 sim/real ratio sampler
2. 固定 max_steps
3. 建立 1 个 canonical twin
4. 建立 25 个 Sim/Real 配对初始状态
5. 训练 Real-only、Sim-only、Mix-50、Mix-75、Mix-90
6. 每组 3 个 seeds
7. 真机比较 Real-only、Best Mix、Sim-only
8. 构造 8 个 checkpoint 验证初步 rank correlation
9. 生成 8～12 个 cousins，验证 OOD
10. 最后再启动 Sim RL + Real SFT anchor
```

最优先回答的问题是：

> 在固定训练计算量、显式 mixing ratio 和严格真机评测下，Sim + Real SFT 是否真的优于 Real-only SFT？

只有这个结论成立后，继续投入 digital cousins、simulation RL 和 sim-based evaluation 才最有价值。
