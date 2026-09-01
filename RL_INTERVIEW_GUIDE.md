# 强化学习面试考察指南

本文档用于考察强化学习算法、机器人强化学习及 VLA 后训练岗位。重点不是背诵公式，而是判断候选人是否理解数据分布、价值估计、策略更新、代码实现和训练调试。

# 第一部分：RL 基础知识考察

## 3. MDP 与 POMDP

### 问题 3.1

什么是 MDP？包含哪些要素？

### 详细参考答案

```text
MDP = (S, A, P, R, gamma)

S：状态空间
A：动作空间
P(s'|s,a)：在状态 s 执行动作 a 后转移到 s' 的概率
R(s,a,s')：该转移产生的即时奖励
gamma：折扣因子
```

策略写作 `pi(a|s)`，表示在状态 `s` 下选择动作 `a` 的概率。策略与环境动力学共同决定轨迹分布：

```text
s_0, a_0, r_0, s_1, a_1, r_1, ...
```

MDP 的关键是假设状态满足 Markov 性：

```text
P(s_t+1 | s_0,a_0,...,s_t,a_t)
=
P(s_t+1 | s_t,a_t)
```

也就是说，当前状态已经包含预测未来所需的全部信息，不必再访问更早的历史。

POMDP 在 MDP 之外增加隐藏状态和观测过程。智能体看不到真实状态 `s_t`，只能看到：

```text
o_t ~ O(o_t | s_t)
```

理论上策略应基于 belief state 或历史：

```text
pi(a_t | o_0,a_0,...,o_t)
```

而不只是当前单帧观测。

### 追问与参考答案

#### 1. 为什么视觉机器人任务通常更接近 POMDP？

相机只能观测真实物理状态的投影。摩擦、接触力、物体背面、遮挡区域、速度、材料属性和执行器内部状态可能不可见。同一张图像可能对应不同的真实状态，而不同真实状态要求不同动作，因此视觉机器人通常是部分可观测问题。

#### 2. 单张图像为什么可能不是 Markov state？

单帧通常无法可靠确定速度和运动方向。例如两张完全相同的位置图像，物体可能正在向左移动，也可能正在向右移动。单帧也无法判断此前是否发生接触、夹爪是否正在施力或策略刚刚执行了什么动作。

#### 3. Observation history、RNN 和 Transformer history 分别能解决什么？

Observation history 直接堆叠最近若干帧和动作，使模型能推断速度、接触变化和动作结果。RNN 将历史压缩到递归隐状态，计算量较低，但长时依赖和并行训练较弱。Transformer 可以显式关注较长历史中的关键时刻，但计算和显存通常随上下文长度增加。三者都只能从已有观测推断隐藏状态，无法恢复传感器从未提供且历史中也没有留下痕迹的信息。

#### 4. 如果关键状态不可观测，增加训练数据是否一定有用？

不一定。如果相同 observation 对应两个不同隐藏状态，并要求互相冲突的动作，那么这是信息不足而不是数据不足。继续增加相同模态的数据只能让模型学习动作平均或多模态分布。真正的解决方式可能是增加力觉/触觉、相机视角、状态历史，或设计主动探测动作。

---

## 4. Return、Value 与 Advantage

### 问题 4.1

解释 return、V(s)、Q(s,a) 和 advantage。

### 详细参考答案

```text
Return:
G_t = r_t + gamma*r_t+1 + gamma^2*r_t+2 + ...

State value:
V_pi(s) = E[G_t | s_t=s]

Action value:
Q_pi(s,a) = E[G_t | s_t=s, a_t=a]

Advantage:
A_pi(s,a) = Q_pi(s,a) - V_pi(s)
```

`G_t` 是某条实际轨迹从时刻 `t` 开始获得的折扣奖励和，因此是随机变量。`V_pi(s)` 和 `Q_pi(s,a)` 是在环境随机性和策略随机性下对 return 的条件期望。

二者关系为：

```text
V_pi(s) = E_a~pi[Q_pi(s,a)]
```

因此：

```text
A_pi(s,a) > 0：
动作 a 比策略在状态 s 下的平均动作更好。

A_pi(s,a) < 0：
动作 a 比平均行为更差。
```

Policy gradient 使用 advantage 后，不再仅仅问“这个动作最终有没有获得正回报”，而是问“它是否比该状态下的策略平均水平更好”。这能去掉状态难度造成的公共部分并降低梯度方差。

### 追问与参考答案

#### 1. Gamma 越小或越大分别意味着什么？

`gamma` 较小会更关注近期奖励，降低长期估计的方差和有效 horizon，但可能学不到需要长期规划的行为。`gamma` 接近 1 会重视长期结果，适合延迟奖励任务，但 return 和 value 的尺度更大、方差更高，credit assignment 更难。

有效 horizon 常粗略理解为：

```text
effective horizon ≈ 1 / (1 - gamma)
```

这只是直观近似，不是严格 episode 长度。

#### 2. Episodic task 是否必须使用 gamma 小于 1？

不必须。有限长度且最终必然终止的 episodic task 可以使用 `gamma=1`，此时 return 是未折扣奖励和。实践中仍常使用略小于 1 的 gamma，以降低方差、强调较快完成并改善数值稳定性。如果 episode 可能无限持续，则通常需要 `gamma<1` 或平均奖励形式来保证目标有限。

#### 3. Reward scale 改变会影响哪些训练量？

将 reward 乘常数会近似同比放大 return、value target、advantage、TD error 和 policy gradient。对 PPO，这等价于改变有效学习步长；对 Q-learning，会改变 Q 的尺度和 critic loss；对 SAC，还会改变 reward 与 entropy 项的相对权重。策略的理论最优解在纯正比例缩放下可能不变，但优化动态通常显著变化。

#### 4. Advantage 为什么通常需要 normalize？

Batch 内标准化 advantage 可以减少不同 batch reward scale 的变化，让 actor learning rate 更容易调节，并避免少量大 advantage 主导更新。但它会使更新依赖 batch 组成；batch 太小或混合不同任务时，可能扭曲任务间权重。标准化是工程稳定技巧，不是 policy gradient 正确性的必要条件。

---

## 5. Bellman Equation 与 Bootstrapping

### 问题 5.1

写出 V 和 Q 的 Bellman expectation equation，并解释其意义。

### 详细参考答案

```text
V_pi(s) =
    E_a~pi, s'~P [
        r(s,a) + gamma * V_pi(s')
    ]

Q_pi(s,a) =
    E_s' [
        r(s,a) + gamma * E_a'~pi[Q_pi(s',a')]
    ]
```

Bellman equation 将长期回报递归地分解为“当前一步奖励”和“下一状态的剩余价值”。它成立的关键是 Markov 性和期望的线性性。

对于最优价值函数，Bellman optimality equation 为：

```text
Q*(s,a) =
    E_s' [
        r(s,a,s') + gamma * max_a' Q*(s',a')
    ]
```

Policy evaluation 使用当前策略对下一动作求期望；Q-learning 使用 `max` 逼近最优策略。

### 追问与参考答案

#### 1. 什么是 bootstrapping？

Bootstrapping 是用当前学习到的价值估计构造训练目标：

```text
target = r_t + gamma * V_hat(s_t+1)
```

目标的一部分来自模型自身预测，而不是完全等待真实未来奖励。

#### 2. Bootstrapping 为什么降低方差但引入偏差？

它不需要累积很长的随机未来奖励，所以目标方差较低；但 `V_hat(s_t+1)` 尚不准确，误差会进入 target 并向前传播，因此产生估计偏差。如果函数逼近、off-policy 数据和 bootstrapping 同时存在，还可能形成 deadly triad 并导致发散。

#### 3. Target network 为什么能稳定 Q-learning？

如果同一个网络同时产生当前 Q prediction 和 TD target，每次更新都会移动预测值和目标值，形成“追逐移动目标”。Target network 以较慢频率同步或 Polyak 平滑更新，使一段时间内 TD target 相对稳定，降低正反馈振荡。

#### 4. Terminal state 是否应该 bootstrap？

如果 `terminated=True` 表示任务在 MDP 意义上真正结束，则未来价值为 0：

```text
target = r_t
```

不应再加入下一状态价值。否则会把不存在的 episode 之后回报错误地传播回来。

#### 5. Time-limit truncation 是否应该 bootstrap？

通常应该。Time limit 是数据采集过程人为截断，而不代表环境真实终止。如果拿得到截断时 final observation，应使用它的价值：

```text
target = r_t + gamma * V(final_observation)
```

但 GAE 递推不能跨过 reset 接到下一 episode 的初始状态。工程中要分别维护 `terminated` 和 `truncated`，并确保保存的是 final observation，而不是环境自动 reset 后的新 observation。

关键区分：

```text
terminated：
真正到达 MDP 终止状态，通常不 bootstrap。

truncated：
因为时间上限或采样边界结束，如果 final observation 有效，通常仍应 bootstrap。
```

---

## 6. Monte Carlo、TD 与 GAE

### 问题 6.1

比较 Monte Carlo 与 TD learning。

### 详细参考答案

```text
Monte Carlo：
使用完整实际 return；
偏差低、方差高；
通常需要等待 episode 结束。

TD：
使用 r + gamma*V(s')；
方差低、存在 bootstrap bias；
可以在线更新。
```

Monte Carlo 的 target 是完整采样回报：

```text
G_t = r_t + gamma*r_t+1 + ... + gamma^(T-t)*r_T
```

只要轨迹来自目标策略且采样充分，它不依赖当前 value 预测，因此没有 bootstrap bias；但后续每一步环境随机性都会进入 target，长 horizon 时方差很高。

TD(0) 的 target 是：

```text
y_t = r_t + gamma*V(s_t+1)
```

它只使用一步真实奖励，方差较低并可在线更新，但会继承下一状态 value 的误差。N-step return 和 TD(lambda) 位于两者之间。

### 问题 6.2

GAE 中 gamma 和 lambda 分别控制什么？

### 详细参考答案

```text
TD error:
delta_t = r_t + gamma*V(s_t+1) - V(s_t)

GAE:
A_t = delta_t
    + gamma*lambda*delta_t+1
    + (gamma*lambda)^2*delta_t+2
    + ...
```

```text
lambda 接近 0：
更接近单步 TD，方差较低、偏差较高。

lambda 接近 1：
更接近 Monte Carlo，偏差较低、方差较高。
```

`gamma` 同时存在于任务目标和 credit horizon 中，决定未来奖励的折扣。`lambda` 主要是 advantage estimator 的 bias-variance 参数，决定多长的 TD error 被组合进当前 advantage。

有限 episode 中还必须使用 mask：

```text
delta_t =
    r_t
    + gamma * bootstrap_mask * V(s_t+1)
    - V(s_t)

GAE_t =
    delta_t
    + gamma * lambda * continuation_mask * GAE_t+1
```

`bootstrap_mask` 与 `continuation_mask` 在 time-limit truncation 时可能不同：允许从 final observation bootstrap，但不允许递推穿过 reset 边界。

### 追问与参考答案

#### 1. Lambda 是否越接近 1 越好？

不是。Value function 较准确、数据噪声较大时，较小 lambda 可以显著降低方差；critic 很不准确或 reward 极度延迟时，较大 lambda 可以减少对单步 bootstrap 的依赖。常见的 `0.95` 只是经验起点，不是普适最优值。

#### 2. Sparse reward 下 GAE 为什么仍可能没有信号？

如果 rollout 没有到达任何非零 reward，所有 TD target 可能只来自不准确的 value bootstrap，无法凭空知道哪个动作更好。需要更长 rollout、更多成功数据、demonstration、curriculum、reward shaping 或更好的探索。

#### 3. Advantage 和 return 如何用于 actor/critic？

Actor 使用 detach 后的 advantage 加权 log-probability；critic 使用：

```text
return_target = advantage + old_value
```

拟合 value。不能让 actor loss 通过 advantage 反向传播进 critic，否则会改变 policy gradient 的含义并造成耦合。

---

## 7. On-policy 与 Off-policy

### 问题 7.1

PPO、SAC、TD3、DQN 分别属于哪一类？有什么实际影响？

### 详细参考答案

```text
PPO：on-policy
SAC：off-policy
TD3：off-policy
DQN：off-policy
```

```text
On-policy：
数据与当前策略接近，更新相对稳定；
历史数据复用有限，环境交互成本高。

Off-policy：
可以使用 replay buffer 反复复用旧数据；
数据效率高，但需要处理分布偏移和估计误差。
```

更严格地说，on-policy 要求用于估计策略梯度的数据来自当前策略或与当前策略足够接近。Off-policy 则允许行为策略 `mu` 与目标策略 `pi` 不同。

Off-policy 的价值在于可以混合：

```text
历史策略数据
专家 demonstration
人工 intervention
不同探索策略数据
```

但 critic 必须对目标策略将访问的状态动作有可靠估计。如果 actor 输出 replay buffer 中很少出现的动作，Q 值容易出现外推误差。

### 追问与参考答案

#### 1. PPO 为什么一批 rollout 可以训练多个 epoch？

Rollout 时缓存 `old_log_prob`，训练时通过：

```text
ratio = exp(new_log_prob - old_log_prob)
```

修正新旧策略的概率差异，并用 clipping 限制过大的相对变化。因此同一批数据在策略尚未偏离太远时可以训练若干 epoch。

#### 2. PPO 为什么不能无限重复使用旧数据？

随着更新次数增加，当前策略与采集策略的差距越来越大。大量 ratio 超出 clipping 区间后，有效梯度减少；importance sampling 方差也会变大，而旧 advantage 还是基于旧策略和旧 value 计算的。最终这些数据不再能可靠代表当前策略的访问分布。

#### 3. Importance sampling ratio 的作用是什么？

它将行为策略下采样得到的动作重新加权到目标策略：

```text
E_a~pi[f(a)]
=
E_a~mu[(pi(a)/mu(a))*f(a)]
```

前提是行为策略对目标策略可能选择的动作具有非零概率。高维长轨迹中 ratio 连乘会产生极大方差，PPO 因而只做局部、截断式修正。

#### 4. 真机交互昂贵时为什么通常更倾向 off-policy？

Replay buffer 能让每条真机 transition 被重复训练多次，并复用 demonstration、失败和 intervention 数据。PPO 每批数据只在短时间内使用几轮，GRPO 还需要同条件的多次 rollout。真机 reset、磨损和人工成本通常比多训练一个 critic 更昂贵，所以 off-policy 往往更划算。

---

## 8. Policy Gradient

### 问题 8.1

解释 policy gradient 的基本形式。

### 详细参考答案

```text
grad J(theta) =
    E [
        grad log pi_theta(a|s) * Q_pi(s,a)
    ]
```

实际中通常使用 advantage：

```text
grad J(theta) =
    E [
        grad log pi_theta(a|s) * A_pi(s,a)
    ]
```

Log-derivative trick 为：

```text
grad pi_theta(a|s)
=
pi_theta(a|s) * grad log pi_theta(a|s)
```

因此可以用策略采样出的动作构造无偏的 Monte Carlo 梯度估计。直观上：

```text
advantage > 0：
提高该动作在该状态下的概率。

advantage < 0：
降低该动作的概率。
```

Policy gradient 的期望还包含策略诱导出的状态访问分布。策略变化后状态分布也会变化，这正是 on-policy 方法需要持续采集新数据的原因。

### 问题 8.2

为什么减去只依赖 state 的 baseline 不会引入梯度偏差？

### 详细参考答案

```text
E_a~pi [
    grad log pi(a|s) * b(s)
] = 0
```

因为 baseline 不依赖 action，其期望项为策略概率和的梯度。

更完整地：

```text
sum_a pi(a|s) * grad log pi(a|s) * b(s)
=
b(s) * sum_a grad pi(a|s)
=
b(s) * grad 1
=
0
```

连续动作时将求和替换为积分，结论相同。

### 追问与参考答案

#### 1. Baseline 为什么能降低方差？

同一个困难状态下，所有动作的 return 可能都偏低；同一个简单状态下都可能偏高。减去状态基线后，只保留动作相对平均水平的部分，去除了与动作选择无关的公共波动。最优方差基线与 value function 密切相关，因此 actor-critic 通常训练 `V(s)` 作为 baseline。

#### 2. Baseline 如果依赖 action 会怎样？

任意 action-dependent baseline 的期望梯度通常不为 0，会改变目标并引入偏差。`Q(s,a)-V(s)` 中的 `V(s)` 只依赖状态，所以安全；如果要使用 action-dependent control variate，必须增加严格的校正项。

#### 3. Advantage 估计错误会对 actor 产生什么影响？

符号错误最危险：本应提高概率的动作会被压低，反之亦然。尺度过大导致更新过猛，尺度过小导致学习停滞；系统性偏差会让 actor 利用 critic 错误。实践中需要监控 explained variance、return 与 value 的一致性、KL、entropy 和真实 rollout performance。

---

## 9. PPO

### 问题 9.1

解释 PPO clipped objective。

### 详细参考答案

```text
ratio =
    pi_new(a|s) / pi_old(a|s)

objective =
    min(
        ratio * advantage,
        clip(ratio, 1-eps, 1+eps) * advantage
    )
```

PPO 从旧策略收集 rollout 并缓存 `old_log_prob`，然后在同一批数据上训练当前策略。若某个动作 advantage 为正，目标希望提高其概率；若 advantage 为负，则希望降低其概率。Clipped objective 限制“朝着提高 surrogate objective 的方向”发生过大的概率变化，降低策略突然崩溃的风险。

完整训练通常还包括：

```text
total loss =
    policy loss
    + value_coef * value loss
    - entropy_coef * entropy
```

工程上还会监控 approximate KL，并在 KL 过大时提前停止当前 batch 的更新。

### 数值题

```text
pi_old(a|s) = 0.2
pi_new(a|s) = 0.3
advantage > 0
epsilon = 0.2
```

候选人应得到：

```text
ratio = 1.5
clipped ratio = 1.2
```

对于正 advantage：

```text
unclipped objective = 1.5*A
clipped objective   = 1.2*A
取较小者，所以不再奖励超过上界的概率增加。
```

### 追问与参考答案

#### 1. 第一次 optimizer step 之前 ratio 是多少？

如果训练策略参数与 rollout 策略完全相同，则 `new_log_prob=old_log_prob`，ratio 等于 1。第一个 optimizer step 后参数变化，后续 mini-batch 或 epoch 的 ratio 才会偏离 1。

#### 2. Ratio 等于 1 时为什么仍然有梯度？

Ratio 当前数值为 1，但它是参数的函数：

```text
ratio(theta) =
    exp(log pi_theta(a|s) - old_log_prob)
```

`old_log_prob` 是常数，`log pi_theta` 对参数有非零梯度，因此第一次更新仍等价于普通 policy-gradient 更新。

#### 3. Old log-probability 为什么必须固定和 detach？

它代表生成该批数据的行为策略概率，是 importance ratio 的固定分母。如果随着当前模型一起更新，ratio 会持续接近 1，失去衡量新旧策略偏离的意义；计算图还可能跨多个 optimizer step 被错误保留。

#### 4. Positive advantage 与 negative advantage 的 clipping 有什么区别？

正 advantage 时，PPO 阻止 ratio 高于 `1+epsilon` 后继续获得额外收益，即限制过度提高好动作概率。负 advantage 时，阻止 ratio 低于 `1-epsilon` 后继续获得额外收益，即限制过度降低坏动作概率。Clipping 不是简单将 ratio 永远截到区间内，而是通过两个 surrogate 的 minimum 只截断改善目标过快的方向。

#### 5. Clip fraction 过高说明什么？

说明大量样本的新旧概率比已超出 clip 区间，策略更新可能过大。常见原因是 learning rate 高、PPO epoch 多、mini-batch 小、advantage 尺度大或 action log-prob 聚合错误。过高不一定立即失败，但通常意味着数据很快失效。

#### 6. Approximate KL 持续增大说明什么？

当前策略在持续远离 rollout 策略。若 KL 超过预期，importance correction 变得不可靠，可能出现性能崩溃。可以降低 learning rate、减少 epoch、使用 target-KL early stopping 或增强 KL penalty。

#### 7. PPO clipping 是否严格保证 KL trust region？

不保证。它逐样本限制概率比的 surrogate 收益，但不能严格约束整个状态动作分布的 KL。某些样本未被采到、动作维度很高或大量概率同时变化时，全局 KL 仍可能很大。因此实践中仍需监控 KL。

#### 8. PPO 同一批数据通常如何通过 mini-batch 和 epoch 复用？

先用 `pi_old` 收集一批 rollout并一次性计算 old log-prob、return 和 advantage，再将数据打乱成 mini-batch，遍历 `K` 个 epoch。第一个 mini-batch 更新后策略已经改变，所以同一 epoch 的后续 mini-batch 也可能 ratio 不等于 1。完成 K 个 epoch 后通常丢弃该批数据并重新 rollout。

---

## 10. DQN、Double Q 与 Target Network

### 问题 10.1

为什么 DQN 需要 replay buffer 和 target network？

### 详细参考答案

```text
Replay buffer：
复用历史数据；
降低连续 transition 的相关性；
支持 off-policy 更新。

Target network：
降低 prediction 和 bootstrap target 同时快速变化造成的不稳定。
```

DQN 的基本 TD target：

```text
y =
    r
    + gamma * (1-terminated)
      * max_a' Q_target(s',a')
```

Online Q network 拟合这个 target；target network 每隔若干步硬同步，或通过 Polyak averaging 缓慢更新。

### 问题 10.2

为什么 max Q 容易产生 overestimation？

### 详细参考答案

带噪声的多个 Q 估计取最大值，会偏向高估误差。Double Q 将动作选择和动作评价分离，以减轻过估计。

Double DQN target：

```text
a* = argmax_a' Q_online(s',a')
y  = r + gamma * Q_target(s',a*)
```

Online network 负责选动作，target network 负责评价，降低同一组噪声同时参与选择和估值造成的正偏差。

### 追问与参考答案

#### 1. Target network hard update 和 soft update 有什么区别？

Hard update 每隔 `N` 步直接复制 online 参数，目标在同步时发生跳变。Soft update 每步执行：

```text
theta_target =
    tau*theta_online
    + (1-tau)*theta_target
```

变化更平滑。Hard update 简单且常用于 DQN；soft update 常用于连续控制 actor-critic。

#### 2. Replay buffer 太小或太旧分别有什么问题？

太小会保留强时序相关性、覆盖状态有限，并很快遗忘稀有成功数据。太旧则可能与当前策略和当前任务分布差距很大，critic 把容量浪费在不再相关的数据上。需要根据环境非平稳性、探索速度和稀有事件频率选择容量，并可使用 recent-data mixture。

#### 3. Prioritized replay 会引入什么采样偏差？

按 TD error 提高样本概率后，训练 batch 不再服从 replay 原始分布，会改变期望更新。通常使用 importance-sampling weight 进行校正。它还可能过度采样噪声大、不可预测或标签错误的 transition，因此需要优先级截断和小常数。

---

## 11. SAC 与 TD3

### 问题 11.1

SAC 的核心设计是什么？

### 详细参考答案

- Off-policy stochastic actor-critic。
- Twin Q 降低过估计。
- Entropy regularization 保持探索。
- Target Q network。
- Temperature alpha 可自动调节。

目标可概括为：

```text
maximize:
    expected return
    + alpha * policy entropy
```

Critic target 的典型形式：

```text
y =
    r
    + gamma*(1-terminated)
      * [
          min(Q1_target(s',a'), Q2_target(s',a'))
          - alpha*log pi(a'|s')
        ]
```

Actor 最小化：

```text
L_actor =
    E [
        alpha*log pi(a|s)
        - min(Q1(s,a), Q2(s,a))
    ]
```

策略通常通过 reparameterization：

```text
u = mu(s) + sigma(s)*epsilon
a = tanh(u)
```

获得低方差梯度，并需要包含 tanh change-of-variables 的 log-probability 修正。

### 追问与参考答案

#### 1. Entropy 太大或太小分别会怎样？

Entropy 太大表示策略长期保持高随机性，探索充分但执行不精确，接触任务可能不安全；太小则策略过早确定化，容易陷入局部最优并失去恢复探索。`alpha` 控制 reward 与 entropy 的权衡。

#### 2. Target entropy 如何设置？

连续动作中常以动作维度的负值作为起点，例如 `-action_dim`，但这只是经验值。动作归一化、任务精度和安全要求都会影响合理 entropy。高维 action chunk 不能机械照搬单步动作维度，否则可能鼓励过强随机性。

#### 3. SAC 为什么适合连续控制？

它直接学习连续随机策略，不需要离散动作枚举；off-policy replay 提高真实数据利用率；entropy 提供持续探索；twin Q 和 target network 提高稳定性。但高维 action chunk 会增加 Q 函数拟合难度，可能更适合 residual actor 或短 chunk。

#### 4. Demonstration 如何加入 replay buffer？

可以直接将 demonstration transition 与 online transition 混合采样，并确保正确保存 reward、next state 和 terminal。常见做法是固定一定比例的 demo batch、对 demo 使用额外 BC loss，或对稀有成功 demo 提高采样权重。仅加入动作而没有可靠 reward/transition 时，不能直接用于 TD critic。

#### 5. 大量离线数据直接加入 SAC 有什么风险？

标准 SAC 的 actor 会寻找 Q 最大的动作，包括数据集中没有的 OOD action；critic 对这些动作缺乏监督，容易高估，actor 再利用高估产生正反馈。需要 conservative Q、behavior regularization、offline pretraining 后谨慎 online fine-tuning，或保证数据覆盖足够广。

### 问题 11.2

TD3 主要解决 DDPG 的哪些问题？

### 详细参考答案

- **Twin critics**：target 使用两个 Q 的较小值，降低过估计。
- **Delayed policy update**：critic 更新多次后再更新 actor，避免 actor 追逐尚未稳定的 Q。
- **Target policy smoothing**：对 target action 加截断噪声，学习邻域平滑的 Q，防止 actor 利用尖锐的函数逼近误差。

TD3 使用确定性 actor，通常依靠 rollout action noise 探索；SAC 使用随机策略并显式优化 entropy。TD3 结构较直接，SAC 探索机制更原则化，但温度和随机性也增加实现复杂度。

---

## 12. GRPO

### 问题 12.1

GRPO 没有 value critic，advantage 从哪里来？

### 详细参考答案

对同一个任务或初始条件采样 K 条轨迹，根据组内 reward 计算相对 advantage：

```text
A_i =
    (R_i - group_mean)
    / (group_std + epsilon)
```

随后用与 PPO 类似的概率比 clipping 和 reference-policy KL 约束更新策略。它不学习 `V(s)`，组均值充当同一任务条件下的 baseline。

组内比较有效的前提是各 rollout 难度可比。如果初始状态不同，reward 差异可能来自任务难度而非策略动作质量。

### 追问与参考答案

#### 1. 一组 rollout 全部成功会怎样？

若 reward 都相同，组标准差为 0，标准化 advantage 为 0 或该组被跳过，成功轨迹不能继续区分速度和质量。可以加入完成时间、精度、碰撞和动作平滑等连续质量信号。

#### 2. 一组 rollout 全部失败会怎样？

同样没有组内差异，无法知道哪条轨迹更接近成功。可使用 stage progress、距离、部分完成度、value model 或 curriculum 提供更细信号。

#### 3. Binary reward 为什么容易产生零方差组？

训练早期一组通常全失败，训练后期一组通常全成功，只有中间阶段容易同时出现 0 和 1。Group size 越小，零方差概率越高，因此 binary reward 下 GRPO 的有效数据利用率可能很低。

#### 4. 为什么真实机器人很难精确构造相同初始状态？

物体位姿、抓取误差、摩擦、柔性形变、相机噪声和接触历史无法精确重置。若一条轨迹起点更容易，它可能仅因环境差异获得更高 reward，污染 relative advantage。仿真 snapshot 能显著缓解这一问题。

#### 5. Trajectory-level advantage 对长时序任务有什么问题？

整条失败轨迹共享一个负 advantage，会同时惩罚前面正确的抓取和后面错误的插入，形成 credit aliasing。长任务应考虑阶段 reward、step-level critic、Temporal/TGRPO 或分层任务。

#### 6. GRPO 省掉 critic 是否意味着总体成本更低？

不一定。它减少了 value model 的显存和训练计算，但每个条件需要 K 条 rollout。LLM rollout 主要消耗 GPU，而真机 rollout 涉及真实时间、reset、磨损和人工成本，环境交互通常比 critic 更贵。

#### 7. PPO 与 GRPO 在机器人任务中如何选择？

长时序、POMDP、dense/stage reward、初始状态变化大时优先 PPO；短任务、自动终局验证、大量并行仿真、能够复制初始状态且 critic 显存昂贵时可考虑 GRPO。真实单机数据昂贵时，两者通常都不如 SAC、TD3、RLPD 等 off-policy 方法高效。

---

## 13. Offline RL

### 问题 13.1

Offline RL 的核心难点是什么？

### 详细参考答案

核心问题是 distribution shift：

```text
训练数据动作来自 behavior policy
目标策略可能输出数据集中没有的动作
critic 对 OOD action 的估计可能严重错误
actor 会利用 critic 的错误高估
```

Offline RL 不能通过环境交互纠正错误价值估计。若 actor 选择数据集支持之外的动作，critic 的 extrapolation error 会被 Bellman backup 和 policy improvement 反复放大。

数据质量和覆盖范围也是关键：

```text
只有成功专家数据：
安全但动作覆盖窄，难学失败价值。

大量随机失败数据：
覆盖广但有效行为少。

混合不同质量策略：
适合学习相对价值，但需要处理行为分布复杂性。
```

### 追问与参考答案

#### 1. 为什么简单地在固定数据集上运行 SAC 可能失败？

SAC actor 最大化 Q 并保持 entropy，会主动提出数据外动作。Critic 对这些动作没有真实 target，只能外推；只要某些 OOD action 被偶然高估，actor 就会集中到这些动作，target 又使用 actor 的 OOD next action，造成误差自举。

#### 2. Conservative Q-Learning 的基本思想是什么？

CQL 在标准 Bellman loss 外加入保守正则，降低广泛动作、特别是数据外动作的 Q，同时相对提高数据动作的 Q，使学到的价值成为偏保守估计。代价是过强保守会压低真正优于数据集的动作，限制策略改进。

#### 3. Behavior regularization 有什么作用？

通过 KL、BC loss 或 action distance 约束策略接近 behavior policy，使 actor 留在数据支持区域，减少 critic 外推。但约束太强会退化成行为克隆，无法超过数据策略；约束强度应与数据覆盖和 critic 可信度平衡。

#### 4. Offline-to-online 时为什么可能出现初始性能下降？

Online 阶段的新状态动作分布与离线数据不同；critic 可能尚未校准新分布，探索动作也可能破坏原策略。高 update-to-data ratio 会快速放大少量新数据的估计误差。常用方法包括 warmup rollout、低学习率、保留 offline replay、BC/KL constraint 和逐步提高 online 数据比例。

---

## 14. SFT、DAgger 与 RL

### 问题 14.1

三者分别解决什么问题？

### 详细参考答案

```text
SFT：
通过专家示范让策略学会基本任务。

DAgger：
收集学习策略访问状态上的专家标签，
解决 covariate shift 和恢复行为不足。

RL：
通过 reward 优化成功率、速度和长期回报，
有机会超过专家示范。
```

三者的监督信号不同：

```text
SFT：
给定专家状态与专家动作，最小化动作预测误差。

DAgger：
让学习策略 rollout，在它访问的状态上查询专家动作，
聚合数据后仍使用 SFT loss。

RL：
不要求每个状态都有专家动作，通过 reward 和长期回报更新策略。
```

SFT 稳定且能充分复用数据，但受 demonstration 覆盖和质量上限限制。DAgger 针对当前策略的 covariate shift，但需要在线专家。RL 能发现专家未演示的高速或恢复策略，但奖励、探索、安全和价值估计更困难。

### 场景题

```text
场景 A：
SFT 成功率 60%，主要问题是抓偏后不会恢复。
```

建议优先 DAgger/intervention。

原因：策略已有基本任务能力，主要缺少自己犯错后的状态标签；专家可以直接给出恢复动作。直接 RL 会把一个容易监督的问题转化为高方差 credit assignment 问题。

```text
场景 B：
SFT 成功率 95%，但动作缓慢、反复试探。
```

建议考虑 RL 优化 throughput。

原因：模型已经会完成任务，瓶颈是 demonstration 中的保守、停顿或次优行为。Reward 可以直接编码成功、完成时间、碰撞和接触力，使策略有机会超过人类演示速度。实践中仍应保留 BC/KL 约束。

```text
场景 C：
策略无法识别目标，成功率接近 0。
```

应优先补充数据、表示或 SFT，而不是直接做 sparse-reward RL。

原因：基础策略不能进入成功区域，稀疏 reward 几乎恒为 0。应先解决目标识别、动作空间对齐、相机/坐标系或 task demonstration 问题，获得可探索的初始化。

### 补充追问与参考答案

#### 1. DAgger 最终是否仍是 SFT？

是。它改变的是数据采集分布，而不是监督损失。训练样本来自学习策略访问的状态，target 仍是专家动作。它不穷举全部失败，只迭代覆盖当前策略高概率访问的偏差状态。

#### 2. 什么情况下 SFT 已经足够？

当任务行为容易由专家演示、部署分布与训练分布接近、成功率和速度已满足要求、失败代价高且 reward 难定义时，没有必要为了使用 RL 而使用 RL。

#### 3. SFT 与 RL 如何联合？

常见联合目标：

```text
L_total =
    L_RL
    + lambda_BC * L_BC
    + beta_KL * KL(pi || pi_reference)
```

训练初期 BC/KL 较强以避免策略崩溃，critic 可靠后逐渐增加 RL 权重。还应混合通用 replay 数据以防止 VLA 灾难性遗忘。

---

## 15. 机器人与 VLA 专项

### 问题 15.1：Action Chunk

为什么使用 action chunk？chunk 越长越好吗？

### 详细参考答案

```text
优点：
降低有效决策 horizon；
提高动作时间一致性；
降低推理频率；
缓解 sparse reward credit assignment。

缺点：
open-loop 时间更长；
闭环反应性下降；
动作维度增大；
接触阶段可能来不及纠正。
```

Chunk 长度决定时间抽象和闭环频率。假设控制频率 50 Hz，`C=10` 表示每 0.2 秒重新观察。较长 chunk 缩短 RL 决策 horizon，并生成连贯动作；但相机变化、接触和扰动发生后，策略要等更久才能重规划。

合理选择取决于：

```text
环境变化速度
接触阶段持续时间
推理延迟
动作维度
reward horizon
低层控制器稳定性
```

可采用动态 chunk、只执行预测 chunk 前缀，或在接触阶段缩短 chunk。

### 问题 15.2：Sim-to-real

仿真成功率 95%，真机只有 20%，如何排查？

### 详细参考答案

```text
视觉：
光照、纹理、相机内外参、遮挡。

状态：
坐标系、proprioception、normalization。

动作：
delta action 定义、控制频率、延迟、action scaling。

动力学：
摩擦、接触、柔性、执行器误差。

训练：
过拟合仿真特征、数据 mixing ratio、表示不对齐。
```

合理排查顺序是先检查接口一致性，再检查统计分布，最后才调整算法：

1. 用同一条 observation 离线对比 sim/real preprocessing、归一化和模型输出。
2. 验证坐标系、action scaling、控制频率和 gripper 定义。
3. 在真机回放固定安全动作，测量期望动作与实际执行差异。
4. 比较 sim/real 图像 embedding 和 proprioception 分布。
5. 将真实初始状态复现在仿真，区分视觉 gap 与动力学 gap。
6. 增加 domain randomization、真实数据 SFT 或 residual adaptation。

不能一看到 sim-real gap 就只增加图像增强；动作定义或控制延迟错误时，视觉增强不会解决问题。

### 问题 15.3：真机算法选择

只有一台机器人，每个 episode 需要人工 reset，选择 PPO、GRPO 还是 SAC/RLPD？

### 详细参考答案

```text
优先 off-policy 方法，因为真实交互昂贵，
需要 replay buffer 反复复用 demonstration、失败和 intervention 数据。
```

并进一步讨论：

- 冻结 VLA backbone。
- 小型 residual/RL head。
- BC/KL regularization。
- 自动 reward。
- 安全约束。
- Human intervention。

GRPO 需要同一条件下多条 rollout，人工 reset 成本尤其高；PPO 虽可在一批数据上训练数个 epoch，但旧数据很快失效。SAC/TD3/RLPD 可以长期复用 replay，并混合专家和干预数据。

如果 VLA 很大，优先冻结 backbone，训练小型 actor/critic、LoRA 或 residual head；使用 VLA action 作为 reference，并加入 BC/KL regularization。只有在拥有大量并行机器人、自动 reset 和可靠 reward 时，全模型 on-policy 真机 RL 才更现实。

---

# 第二部分：RL 代码考察

## 16. 代码题一：实现 GAE

### 候选人题目

使用 PyTorch 实现：

```python
def compute_gae(
    rewards,
    values,
    terminated,
    truncated,
    gamma,
    gae_lambda,
):
    """
    rewards:    Tensor[T, B]
    values:     Tensor[T + 1, B]
    terminated: BoolTensor[T, B]
    truncated:  BoolTensor[T, B]

    Returns:
        advantages: Tensor[T, B]
        returns:    Tensor[T, B]
    """
```

约定：

- `terminated=True` 表示真正 MDP 终止，不 bootstrap。
- `truncated=True` 表示 time limit，允许使用 final observation 的 value bootstrap。
- 轨迹发生 terminated 或 truncated 后，GAE 都不能递推到 reset 后的新 episode。

### 面试官参考实现

```python
import torch


def compute_gae(
    rewards,
    values,
    terminated,
    truncated,
    gamma,
    gae_lambda,
):
    if rewards.ndim != 2:
        raise ValueError("rewards must have shape [T, B]")
    if values.shape != (rewards.shape[0] + 1, rewards.shape[1]):
        raise ValueError("values must have shape [T + 1, B]")

    advantages = torch.zeros_like(rewards)
    gae = torch.zeros_like(rewards[0])

    for t in reversed(range(rewards.shape[0])):
        # 真正 terminated 时不 bootstrap；truncated 可以 bootstrap。
        bootstrap_mask = (~terminated[t]).to(rewards.dtype)

        # terminated/truncated 后都不能跨 episode 继续递推 GAE。
        episode_continues = (~(terminated[t] | truncated[t])).to(
            rewards.dtype
        )

        delta = (
            rewards[t]
            + gamma * bootstrap_mask * values[t + 1]
            - values[t]
        )

        gae = (
            delta
            + gamma * gae_lambda * episode_continues * gae
        )
        advantages[t] = gae

    returns = advantages + values[:-1]
    return advantages, returns
```

### 重点考察

- 是否反向遍历。
- `terminated` 和 `truncated` 是否区分。
- 是否跨 episode 错误递推。
- tensor shape、dtype 和 device 是否保持。
- advantage 与 return 是否区分。
- 是否知道训练时 value/advantage 通常需要 detach。

### 建议单元测试

1. 单步 terminal episode。
2. reward 全为 0。
3. `gamma=0`。
4. `gae_lambda=0`。
5. 没有 terminal 的固定奖励。
6. time-limit truncation。
7. batch 中不同 episode 在不同时间结束。

---

## 17. 代码题二：实现 PPO Policy Loss

### 候选人题目

实现 PPO clipped policy loss，并返回：

- policy loss；
- approximate KL；
- clip fraction。

```python
def ppo_policy_loss(
    new_log_prob,
    old_log_prob,
    advantages,
    clip_epsilon,
):
    ...
```

### 面试官参考实现

```python
import torch


def ppo_policy_loss(
    new_log_prob,
    old_log_prob,
    advantages,
    clip_epsilon,
):
    old_log_prob = old_log_prob.detach()
    advantages = advantages.detach()

    log_ratio = new_log_prob - old_log_prob
    ratio = torch.exp(log_ratio)

    unclipped_objective = ratio * advantages
    clipped_objective = torch.clamp(
        ratio,
        1.0 - clip_epsilon,
        1.0 + clip_epsilon,
    ) * advantages

    policy_loss = -torch.minimum(
        unclipped_objective,
        clipped_objective,
    ).mean()

    with torch.no_grad():
        # 常见近似形式之一。
        approximate_kl = (
            (ratio - 1.0) - log_ratio
        ).mean()
        clip_fraction = (
            torch.abs(ratio - 1.0) > clip_epsilon
        ).float().mean()

    return policy_loss, approximate_kl, clip_fraction
```

### 重点考察

1. 是否使用 log-probability 差计算 ratio。
2. `old_log_prob` 是否固定和 detach。
3. advantages 是否 detach。
4. 是否正确使用 `minimum`。
5. 是否错误地 clip `ratio * advantage`。
6. 连续多维 action 的 log-prob 是否先按 action 维求和。
7. 是否考虑数值稳定性和监控指标。

### 追问

对于 shape 为 `[batch, action_dim]` 的 Gaussian log-probability，应先：

```python
log_prob = distribution.log_prob(action).sum(dim=-1)
```

原因是独立 Gaussian 各维联合概率的对数等于各维 log-prob 之和。若不求和，每个动作维会被当成独立 PPO 样本，clip 和 KL 的含义都会改变。

对于 action chunk，需要明确 ratio 是按单步、按 chunk，还是按生成过程定义：

```text
单步 ratio：
每个时间步独立 clip，credit 更细，但不完全对应 chunk 联合策略。

Chunk ratio：
先对时间和动作维的 log-prob 求和，再计算联合 ratio；
理论上更对应执行决策，但 chunk 较长时 ratio 方差很大、容易全部被 clip。

Diffusion/flow 生成过程：
还要决定 log-prob 定义在最终 action，还是整个去噪轨迹；
不能直接把普通 Gaussian PPO 原样套用。
```

---

## 18. 代码题三：Replay Buffer

### 候选人题目

实现一个支持 circular overwrite 的 replay buffer：

```python
class ReplayBuffer:
    def __init__(self, capacity):
        ...

    def add(
        self,
        observation,
        action,
        reward,
        next_observation,
        terminated,
        truncated,
    ):
        ...

    def sample(self, batch_size):
        ...
```

### 面试官参考实现

以下实现用于考察核心逻辑，生产环境还需要处理并发、压缩和异步预取：

```python
import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, capacity, seed=0):
        if capacity <= 0:
            raise ValueError("capacity must be positive")

        self.capacity = capacity
        self.size = 0
        self.position = 0
        self.rng = np.random.default_rng(seed)
        self.storage = None

    def _allocate(
        self,
        observation,
        action,
        reward,
        next_observation,
    ):
        observation = np.asarray(observation)
        action = np.asarray(action)
        reward = np.asarray(reward)
        next_observation = np.asarray(next_observation)

        self.storage = {
            "observation": np.empty(
                (self.capacity, *observation.shape),
                dtype=observation.dtype,
            ),
            "action": np.empty(
                (self.capacity, *action.shape),
                dtype=action.dtype,
            ),
            "reward": np.empty(
                (self.capacity, *reward.shape),
                dtype=reward.dtype,
            ),
            "next_observation": np.empty(
                (self.capacity, *next_observation.shape),
                dtype=next_observation.dtype,
            ),
            "terminated": np.empty(
                (self.capacity,),
                dtype=np.bool_,
            ),
            "truncated": np.empty(
                (self.capacity,),
                dtype=np.bool_,
            ),
        }

    def add(
        self,
        observation,
        action,
        reward,
        next_observation,
        terminated,
        truncated,
    ):
        if self.storage is None:
            self._allocate(
                observation,
                action,
                reward,
                next_observation,
            )

        i = self.position
        self.storage["observation"][i] = observation
        self.storage["action"][i] = action
        self.storage["reward"][i] = reward
        self.storage["next_observation"][i] = next_observation
        self.storage["terminated"][i] = terminated
        self.storage["truncated"][i] = truncated

        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, device="cpu"):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.size == 0:
            raise RuntimeError("cannot sample from an empty buffer")

        indices = self.rng.integers(
            low=0,
            high=self.size,
            size=batch_size,
        )

        return {
            key: torch.as_tensor(
                value[indices],
                device=device,
            )
            for key, value in self.storage.items()
        }
```

### 重点考察

- Circular index。
- 当前有效长度。
- 随机采样。
- observation/action shape。
- terminated/truncated 分离。
- CPU/GPU 数据放置。
- 图像数据的内存开销。
- 并发 writer/reader 安全性。
- demonstration 与 online data 的采样比例。

### 追问

#### 1. 图像是否应该直接保存 GPU tensor？

通常不应该。大 replay buffer 会长期占用昂贵 GPU 显存，还会与模型训练争用资源。一般将 uint8 图像保存在 CPU 内存、本地 NVMe 或分布式存储中，采样后异步解码并传到 GPU。小型低维状态 buffer 才可能常驻 GPU。

#### 2. 应保存 JPEG、原始 uint8 还是 VLA embedding？

原始 uint8 无压缩、读取快但占空间；JPEG 节省空间和带宽，但增加编解码成本并引入有损压缩；embedding 最省空间和视觉计算，但绑定到生成它的 encoder 版本。选择取决于 buffer 大小、I/O 瓶颈和视觉 encoder 是否冻结。

#### 3. 如果 encoder 持续更新，保存旧 embedding 有什么问题？

Replay 中的旧 embedding 由旧 encoder 产生，而新 observation 由新 encoder 产生，critic 看到的 representation 非平稳且无法重新编码旧样本。若 encoder 会更新，最好保存原始 observation；若保存 embedding，则通常冻结 encoder 或记录版本并批量刷新。

#### 4. Action chunk 的 next state 应如何定义？

如果策略在 `t` 生成并执行长度 `C` 的 chunk，transition 通常定义为：

```text
(s_t, a_t:t+C-1, accumulated_reward, s_t+C)
```

Discount 应使用 `gamma^C`，并处理 chunk 中途 termination。若只执行预测 chunk 的前缀，则 next state 和实际执行长度必须按真实边界记录。

#### 5. Overlapping chunks 会带来什么相关性？

例如 `(s_t,a_t:t+C)` 与 `(s_t+1,a_t+1:t+C+1)` 共享大部分动作和观测，样本高度相关。它能提高有限真机数据的利用率，但不能等价视为完全独立样本；需要随机打乱、限制重叠比例，评估时也不能把相邻窗口拆到训练集和验证集造成泄漏。

---

## 19. 代码审查题：找出 PPO Bug

### 候选人题目

审查下面代码：

```python
old_log_prob = actor(obs).log_prob(action)

for epoch in range(num_epochs):
    new_log_prob = actor(obs).log_prob(action)
    ratio = torch.exp(new_log_prob - old_log_prob)
    loss = -(ratio * advantage).mean()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

### 应发现的问题

1. `old_log_prob` 没有 detach。
2. old policy 与 new policy 可能共享计算图。
3. 没有 PPO clipping。
4. 多维 action 的 log-prob 可能没有求和。
5. advantage 没有 detach。
6. advantage 没有 normalize。
7. 没有 mini-batch。
8. 没有 entropy bonus。
9. 没有 approximate KL 和 clip fraction 监控。
10. old log-prob 最好在 rollout 阶段缓存。
11. 多个 epoch 后数据越来越偏离当前策略。

### 进一步追问

如果代码每次都重新用当前 actor 计算 `old_log_prob`，会发生什么？

期望回答：

```text
new_log_prob 与 old_log_prob 总是接近相同，
ratio 长期接近 1，PPO clipping 失去意义。
```

---

## 20. 代码审查题：找出 TD Target Bug

### 候选人题目

```python
next_action = actor(next_obs)
target_q = reward + gamma * target_critic(
    next_obs,
    next_action,
)

q = critic(obs, action)
critic_loss = ((q - target_q) ** 2).mean()
```

### 应发现的问题

1. 没有处理 terminated。
2. target 计算没有 `torch.no_grad()` 或 detach。
3. next action 应根据具体算法来自 target actor 或当前 stochastic actor。
4. TD3/SAC 可能需要 twin Q minimum。
5. truncated 需要单独处理。
6. reward、Q 的 shape 可能发生隐式 broadcast。
7. target network 更新逻辑缺失。

一个基础修正形式：

```python
with torch.no_grad():
    next_action = target_actor(next_obs)
    next_q = target_critic(next_obs, next_action)
    bootstrap_mask = (~terminated).float()
    target_q = reward + gamma * bootstrap_mask * next_q
```

---

## 21. 调试题：PPO 突然崩溃

给候选人以下日志：

```text
episode reward：先上升，随后突然归零
entropy：快速下降到接近 0
clip fraction：0.8
approximate KL：持续增大
value loss：剧烈震荡
```

要求给出排查顺序。

### 期望分析

可能原因：

- Actor learning rate 过高。
- PPO epoch 太多。
- Mini-batch 太小。
- Advantage/reward scale 异常。
- Critic 不稳定。
- Entropy regularization 太弱。
- `old_log_prob` 实现错误。
- 多维 action log-prob 没有正确求和。
- Policy log standard deviation 崩溃。

建议措施：

```text
检查 old_log_prob 是否冻结
检查 ratio、KL 和 action distribution
降低 actor learning rate
减少 PPO epochs
加入 KL early stopping
normalize advantage
检查 reward scale
限制或检查 log_std
增加 entropy regularization
分开 actor/critic learning rate
增加 gradient clipping
```

---

## 22. 调试题：Q 值上涨但回报不涨

现象：

```text
critic loss 较低
平均 Q 值持续上升
真实 episode return 没有提高
actor 输出越来越极端
```

### 期望分析

- Q overestimation。
- OOD action exploitation。
- Bootstrap error。
- Terminal mask 错误。
- Reward scaling 错误。
- Target network 更新过快。
- Replay buffer 数据分布不匹配。
- Actor 正在利用 critic 的误差。

建议候选人提出：

- Twin Q minimum。
- 降低 actor update frequency。
- Behavior/BC regularization。
- 限制动作范围。
- 检查 target 和 terminal。
- 比较 predicted Q 与 Monte Carlo return。
- 查看 replay 中动作与 actor 动作的分布差异。

---

## 23. 可选综合题：设计真机 VLA 后训练系统

### 题目

设计一个单台或多台机器人上的 VLA 在线后训练系统。

### 期望覆盖

```text
Robot actor：
模型推理、动作执行、安全限制、数据记录。

Replay/Data service：
图像、状态、动作、奖励、episode、policy version。

Learner：
SFT/DAgger/RL 更新、checkpoint。

Evaluator：
固定测试任务、成功率、完成时间。

Human interface：
intervention、reward、reset、emergency stop。

Deployment：
版本控制、灰度发布、自动回滚。

Monitoring：
成功率、延迟、动作分布、KL、OOD、安全事件。
```

### 追问与参考答案

#### 1. Learner 更新时 actor 仍在使用旧策略采集，如何处理？

每个 rollout 必须记录 behavior policy version。Off-policy 算法可以将旧数据放入 replay，但要监控策略陈旧程度和数据分布；PPO 必须按同一 policy version 组成 rollout batch，并使用对应的 old log-prob，不能把任意旧轨迹直接混入。部署端应在 episode 或安全 chunk 边界原子切换 checkpoint，避免一条轨迹中模型参数无记录地变化。

#### 2. 如何记录 policy version 和 behavior log-probability？

每条 episode/transition 保存：

```text
checkpoint hash
policy version
model/config version
normalization version
observation/action schema version
behavior log-prob
采集时间与机器人 ID
```

Log-prob 必须由执行动作的同一 policy distribution 计算。若执行经过安全裁剪、人工覆盖或低层控制修改，还要记录 raw action、executed action 和 action source；被覆盖动作不能假装是原策略采样。

#### 3. 如何防止新 checkpoint 性能退化？

采用分级门禁：

```text
离线 loss/数据完整性测试
仿真回归测试
固定真机评估集
安全约束测试
少量 canary rollout
逐步扩大机器人比例
```

同时比较成功率、完成时间、碰撞、力、动作范围和旧任务能力，不能只看训练 reward。保留 reference checkpoint 和通用 replay，必要时加入 BC/KL 防止遗忘。

#### 4. 如何自动回滚？

部署服务保留最近稳定版本；监控滑动窗口成功率、安全事件、动作异常、延迟和 OOD 指标。超过预设阈值后停止新版本分发，并在安全 episode 边界切回稳定 checkpoint。涉及硬件安全时，先进入停止/安全位姿，而不是运行中直接热切模型。

#### 5. 如何保证 observation/action timestamp 对齐？

统一单调时钟，分别记录相机曝光、传感器读取、模型输入完成、动作生成、命令下发和实际执行时间。根据控制延迟将 action 对齐到真正产生它的 observation，并保留原始时间戳而不是只存数组顺序。多相机还需硬件同步或显式容忍时间偏差。

#### 6. 多机器人数据如何合并？

除 transition 外记录 robot ID、硬件标定、相机配置、控制器版本和任务版本。训练时进行 embodiment normalization 或显式机器人条件化，并按机器人/任务分层采样，防止数据量大的机器人支配训练。评估应保留按机器人拆分的指标，避免平均值掩盖个别硬件失败。

#### 7. 哪些数据用于 SFT，哪些用于 RL？

```text
SFT：
有可靠专家 action label 的 demonstration、DAgger intervention、
人工纠正和经过筛选的高质量成功轨迹。

Critic/RL：
具有完整 transition、executed action、reward、next state、
terminated/truncated 的 autonomous、失败、成功和 intervention 数据。
```

只有 action label、没有可靠 reward/next state 的样本不能直接用于 TD target；只有模型失败动作、没有专家标签的样本不能作为 SFT target。若人工接管覆盖了模型动作，critic 应以实际执行的人类动作为 transition action，并记录 action source。

---

# 第三部分：评分标准

## 24. 基础能力评分

### 1 分：仅会背概念

- 能说出算法名字。
- 无法解释数据分布和训练目标。
- 不理解 terminal、bootstrap、detach。

### 2 分：基本理解

- 能解释 Bellman、PPO、Q-learning。
- 能完成简单公式和代码。
- 对边界条件考虑不足。

### 3 分：具备实际经验

- 能正确处理 GAE、mask、log-prob 和 replay。
- 能分析训练曲线。
- 能解释算法选择和数据成本。

### 4 分：高级能力

- 能分析估计偏差、分布偏移和系统瓶颈。
- 能设计有效实验和 ablation。
- 能结合 SFT、DAgger、offline/online RL。

### 5 分：专家能力

- 能从算法、数据、系统和安全整体设计方案。
- 能识别问题是否真的需要 RL。
- 能提出可验证、可落地的训练与部署方案。

---

## 25. 代码评分

### 正确性

- Tensor shape 正确。
- Terminal/truncation 正确。
- Detach 正确。
- Log-probability 正确。
- 无隐式 broadcasting 错误。

### 数值稳定性

- 使用 log probability。
- 检查 NaN/Inf。
- 考虑 gradient clipping。
- 考虑 reward/advantage normalization。

### 可测试性

- 主动构造 deterministic test。
- 测试边界条件。
- 测试 shape 和 dtype。
- 检查梯度是否流向正确模块。

### 工程质量

- 配置与超参数清晰。
- 支持 checkpoint。
- 记录随机种子。
- 监控关键指标。
- 能说明 CPU/GPU 与内存取舍。

---

## 26. 不推荐的考察方式

不建议只考：

- 背诵完整 PPO 公式。
- 默写整套 DQN。
- 与岗位无关的 LeetCode 难题。
- 在短时间内等待 CartPole 随机收敛。
- 只比较最终 benchmark 分数。

更有效的方式：

```text
实现核心模块
+ 编写单元测试
+ 审查带 bug 的训练代码
+ 分析真实训练曲线
+ 讨论算法和数据取舍
```

---

## 27. 最终判断标准

优秀强化学习候选人不应对所有问题都回答“使用 RL”，而应能够判断：

```text
基础能力不足        → SFT
状态分布偏移        → DAgger
策略成功但速度慢    → RL
真实数据昂贵        → Off-policy RL
奖励难定义          → SFT/DAgger
视觉不可观测        → 增加传感器或历史
安全风险            → 控制器与硬约束
仿真与真实不一致    → Sim-real 数据与真机校准
```

面试的最终目标是判断候选人是否能把强化学习正确地用于实际问题，而不只是记住算法名称和论文结果。
