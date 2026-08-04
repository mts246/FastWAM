# FastWAM + RL 技术设计：Chunk-GRPO on 仿真闭环

**版本** v0.1（设计评审稿，未实现）
**范围** LIBERO / RoboTwin 仿真闭环，用环境成功信号做稀疏奖励，Chunk-level GRPO 微调 action expert
**不在本文范围** 真机 reward、video-expert critic、latent imagination（列为后续阶段）

---

## 1. 背景与定位

### 1.1 Fast-WAM 的结构性事实

Fast-WAM 的核心 claim 是「test-time 不需要 future imagination」。这个 claim 在代码里是**数学上严格成立**的，靠三重 mask 保证：

| 约束 | 位置 | 作用 |
|---|---|---|
| `first_frame_causal`：第 1 帧 query 看不到后续帧 | `wan_video_dit.py:501-505` | 第 1 帧每层表示与"是否存在未来帧"无关 |
| `mask[Sv:, :tpf] = True`：action 只能看第 1 帧 video token | `fastwam.py:405-406` | action 分支与未来视频解耦 |
| `mask[:Sv, Sv:] = False`：video 永不看 action | `fastwam.py:392`（初始化后未赋值） | video 分支不污染 action |

代码里甚至留了运行时自证：`infer_joint(test_action_with_infer_action=True)` 会同时跑 `infer_action` 并断言两者动作一致（`fastwam.py:748-767, 896-902`）。

**推论：在 uncond 模式下，`infer_action` 是一个干净、自洽的 flow-matching chunk policy**

$$\pi_\theta(a_{1:32} \mid o_t, \text{text}, \text{proprio})$$

它不依赖任何未来视频，10 步 Euler 去噪，且每个观测只需一次 98-token（LIBERO）/ 120-token（RoboTwin）的 30 层 video prefill（`mot.py:257-341`），之后每步只跑 32-token 的 action 分支。**这是一个对 RL 极其友好的 policy 形态。**

### 1.2 本设计的定位

Fast-WAM 证明了 imagination 在 acting 时可以砍掉。那 imagination 该用在哪？本设计主张：

> **Imagination for Learning, Not for Acting.**

video expert（3072 hidden × 30 层，已训过世界模型 loss）在推理时**完全闲置**。它是后续阶段的 critic / dense-reward / imagined-rollout 载体。本文（P1）先不动它，只把 action expert 做成可 RL 优化的 policy，把 pipeline 打通。

### 1.3 为什么 RL 必须用 uncond 模式

**这是一个硬约束，不是偏好。**

- **joint 模式**（`fastwam_joint.py:48`）下 action 能看到含噪的未来 video latent，policy 变成 $\pi(a \mid o, z_{\sigma_v})$，依赖一个与动作无关的随机变量 $\sigma_v$ 与 $\epsilon_v$。这会污染 log-prob 定义、破坏可复现性、且引入不可控方差。
- **idm 模式**推理需两阶段完整 video 去噪（`fastwam_idm.py:380-445`），rollout 成本高一个数量级。
- **uncond 模式**下 action 分支只挂在 $t=0$ 的干净第 1 帧上，去噪链完全自洽。

结论：RL 阶段固定 `model: fastwam`（`create_fastwam`）。

---

## 2. 问题形式化

### 2.1 Chunk-level semi-MDP

模型一次输出 32 步动作，但闭环只执行前 $H$ 步就重新规划：

| 环境 | action_horizon | 实际执行 $H$ | 位置 |
|---|---|---|---|
| LIBERO | 32 | `replan_steps = 10` | `eval_libero_single.py:516`；`configs/sim_libero.yaml:25` |
| RoboTwin | 32 | `replan_steps = 24` | `deploy_policy.py:261-266`；`configs/sim_robotwin.yaml:27` |

因此这是一个 **option / semi-MDP**，而不是标准 MDP：

- 状态 $s_t = (o_t, \text{proprio}_t, \text{text})$，$o_t$ 是拼接后的多相机图像
- 宏动作（option）$= $ 一个 chunk $a_{1:32}$，但只有前 $H$ 步进入环境
- 转移：执行 $H$ 步后到达 $s_{t+H}$
- 一条 episode 的决策点数 $\approx \lceil T_{\max}/H \rceil$；LIBERO spatial/object/goal 为 $400/10 = 40$，libero_10 为 $700/10 = 70$（`eval_libero_single.py:432-443`）

### 2.2 训练/部署一致性要求

**设计约束**：RL 训练时的 chunk 执行长度必须等于部署的 `replan_steps`。否则优化的目标分布与实际执行分布不一致——这是 chunk-based policy 做 RL 最常见的隐性 bug。

同时，`num_steps_wait = 30` 的 dummy action 前缀（`eval_libero_single.py:472, 481-484`）不应产生任何梯度，需在数据收集时显式标记跳过。

---

## 3. Policy 的 RL 化改造

### 3.1 现状：确定性 Euler，没有 log-prob

`WanContinuousFlowMatchScheduler`（`scheduler_continuous.py`）：

```
shift 变换 (:18-19):     φ(u; s) = s·u / (1 + (s-1)·u),   s = shift = 5.0
推理网格 (:63-88):        u_k = linspace(1, 0, N+1),  σ_k = φ(u_k; 5.0)
                         t_k = σ_k · 1000,  Δ_k = σ_{k+1} - σ_k  < 0
确定性 Euler (:83-88):    x_{k+1} = x_k + v_θ(x_k, σ_k) · Δ_k
```

推理起点 $x_0 \sim \mathcal N(0,I)$（`fastwam.py:953-958`），$N = $ `num_inference_steps` $= 10$（`configs/sim_libero.yaml:31`）。

**问题**：给定 $s$ 与初始噪声 $x_0$，整条链是确定性映射，$\pi_\theta(a\mid s)$ 是一个 Dirac 分布（对 $x_0$ 边缘化后虽有密度但无法解析计算）。policy gradient 无从下手。

### 3.2 SDE 化：把去噪链变成 10 步高斯策略

引入随机项，把 $N$ 步去噪重新解释为一个 $N$ 步的高斯策略序列：

$$
\mu_k = x_k + v_\theta(x_k, \sigma_k)\,\Delta_k, \qquad
x_{k+1} \sim \mathcal N\!\left(\mu_k,\ \eta_k^2 I\right)
$$

其中噪声幅度按步长缩放：

$$\eta_k = \lambda \sqrt{|\Delta_k|}, \qquad |\Delta_k| = \sigma_k - \sigma_{k+1}$$

于是整条链的 log-density 可解析：

$$
\log \pi_\theta(a \mid s) \;=\; \sum_{k=0}^{N-1} \left[
-\frac{\lVert x_{k+1} - \mu_k \rVert^2}{2\eta_k^2}
- \frac{d}{2}\log\!\left(2\pi \eta_k^2\right)
\right]
$$

$d$ 为计入梯度的动作维度（见 §5.4，建议 $d = H \times \text{action\_dim}$）。

**说明**：这是 exploration noise 注入，不是原 ODE 的严格等价 SDE（严格版需要 score 项 $\frac{\eta^2}{2}\nabla\log p$）。因此**必须**配 KL 锚定（§5.3）防止分布漂移。这与 Flow-GRPO / DPPO 的常见实现一致。

### 3.3 $\lambda$ 的选择

$\lambda$ 直接控制 exploration-exploitation：太小则组内 $G$ 条轨迹几乎相同、advantage 全为 0；太大则动作质量崩塌。

- 建议先做一次 sweep：$\lambda \in \{0.05, 0.1, 0.2, 0.4\}$，**在不训练的前提下**测 SFT 模型的成功率退化幅度与 chunk 间多样性（组内动作 std）。
- 选择准则：成功率退化 $< 3\%$ 且组内 return 的标准差显著非零。
- 这是 P1 的**前置门禁**：若不存在这样的 $\lambda$，整条 GRPO 路线需要重新考虑（fallback 见 §11）。

### 3.4 需要新增的接口（不改动现有行为）

| 新增 | 位置 | 说明 |
|---|---|---|
| `step_stochastic(...)` | `scheduler_continuous.py` | 返回 $x_{k+1}$ 与 $\log \mathcal N$；默认不启用，保持现有 `step` 不变 |
| `infer_action(..., stochastic=False, return_trajectory=False)` | `fastwam.py:906` | 开启后额外返回 $\{x_k\}_{k=0}^{N}$ 与逐步 log-prob |
| batch 支持 | `fastwam.py:906-1048` | 见 §8，当前硬编码 batch=1 |

**兼容性要求**：所有新增参数默认值必须使 `infer_action` 行为与现在逐比特一致，否则会破坏 `test_action_with_infer_action` 的自证断言与已发布权重的评测复现。

---

## 4. Reward 设计

仿真场景 reward 免费，先用最简形式：

$$R_i = \underbrace{\mathbb 1[\text{success}_i]}_{\text{主项}} - \alpha \cdot \frac{\text{steps}_i}{T_{\max}}$$

- `success`：LIBERO 从 `run_single_episode` 的 `bool(done)` 取（`eval_libero_single.py:521, 581`）；RoboTwin 走官方 eval 接口
- 步数惩罚 $\alpha \approx 0.1$：抑制"磨蹭到超时"与抖动型 reward hacking
- **不做**任何基于动作平滑度的人工 shaping（容易引入偏置，且 KL 锚定已提供正则）

后续阶段（不在 P1）：video expert 提供进度奖励 / success detector，用于真机与稀疏性缓解。

---

## 5. Chunk-GRPO 算法设计

### 5.1 组（group）的定义 —— 核心设计决策

GRPO 需要「同一状态下的 $G$ 个样本」来算组内 advantage。有三种实现，代价与方差差异很大：

#### 方案 A：Episode-level 分组（P1 采用）

- 固定 `initial_state`，用不同采样噪声跑 $G$ 条完整 episode
- $R_i$ 为整条 episode 的 return
- advantage $A_i$ **广播**到该 episode 内所有 $\approx 40$ 个决策点
- **优点**：零环境改造，直接复用 `run_single_episode`（`eval_libero_single.py:446`）与现有 8-GPU 并行 manager
- **缺点**：40 个决策点共享同一 advantage，credit assignment 粗、方差大

#### 方案 B：State-fork chunk-level 分组（P2 升级）

- 在决策点 $s_t$ 保存仿真状态，对同一 $s_t$ 采 $G$ 个不同 chunk
- 每个 chunk 执行 $H$ 步后，用**冻结的 SFT policy** 贪心续跑到 episode 结束，得到该 chunk 的 return
- advantage 在这 $G$ 个 chunk 间计算 → **真正的 chunk-level credit assignment**（VinePPO 思路）
- **可行性**：LIBERO 基于 robosuite/MuJoCo，已在用 `env.set_init_state(initial_state)`（`eval_libero_single.py:467`）；需验证 `env.get_sim_state()` / `env.env.sim.get_state()` 能否精确 round-trip（含渲染器状态）。RoboTwin 基于 SAPIEN，state fork 能力**需要单独验证**
- **成本**：每个决策点 $G \times (H + \text{续跑长度})$ 步环境交互，比方案 A 贵约 $G$ 倍 → 只在**随机抽样的部分决策点**上做

#### 方案 C：Return-to-go baseline（可与 A 组合）

在方案 A 基础上，用 episode 内 return-to-go 替代常数 advantage，缓解广播带来的方差。零额外成本，建议与 A 同时上。

**推荐路线**：P1 用 **A + C** 打通并拿到第一个正向信号，P2 视方差表现升级到 **B**。

### 5.2 Advantage

组内归一化（GRPO 标准形式，天然免 critic、免 reward scale 调参）：

$$A_i = \frac{R_i - \operatorname{mean}(\{R_j\}_{j=1}^G)}{\operatorname{std}(\{R_j\}_{j=1}^G) + \varepsilon}$$

- $G \in [8, 16]$；稀疏 0/1 奖励下 $G$ 太小会导致大量组全 0 或全 1（std=0）
- **必须显式丢弃退化组**（组内全成功或全失败 → $A \equiv 0$，无信号但会稀释 batch）。建议记录退化组比例作为核心监控指标：若 $> 80\%$，说明任务难度与当前 policy 不匹配，需换 task 子集

### 5.3 目标函数

对每个决策点、每个去噪步 $k$ 定义重要性比：

$$
\rho_{i,k} = \exp\!\left(\log \pi_\theta(x_{k+1}^{(i)} \mid x_k^{(i)}, s) - \log \pi_{\theta_{\text{old}}}(x_{k+1}^{(i)} \mid x_k^{(i)}, s)\right)
$$

$$
\mathcal L_{\text{policy}} = -\,\mathbb E_{i,k}\Big[\min\big(\rho_{i,k} A_i,\ \operatorname{clip}(\rho_{i,k}, 1-\epsilon, 1+\epsilon) A_i\big)\Big]
$$

$\epsilon = 0.2$。在去噪步级别做 clip 而非整链聚合，避免 10 步乘积导致 ratio 数值爆炸。

**KL 锚定**（防止 SDE 噪声与稀疏奖励把 policy 推离 SFT 流形）：

flow matching 下 KL 有干净的闭式——两个策略只差均值，方差相同，故

$$
\mathcal L_{\text{KL}} = \mathbb E_{k}\left[\frac{\lVert v_\theta - v_{\text{ref}} \rVert^2 \Delta_k^2}{2\eta_k^2}\right]
\;\propto\;
\mathbb E_k\big[\lVert v_\theta - v_{\text{ref}}\rVert^2\big]
$$

**这是 flow-matching policy 相对 diffusion policy 的一个实质优势**：KL 退化为速度场的 L2 距离，无需近似估计。

$$\mathcal L = \mathcal L_{\text{policy}} + \beta\, \mathcal L_{\text{KL}}, \qquad \beta \approx 0.01\text{–}0.1$$

reference policy $= $ 冻结的 SFT 权重副本（额外一份 action expert，显存可控，因为 action expert hidden 只有 1024）。

### 5.4 Credit assignment：32 步 chunk 只执行 $H$ 步的问题

**这是本设计最容易出错的地方。**

模型输出 32 步，LIBERO 只执行前 10 步。若对**整个 32 步 chunk** 计 log-prob 并乘以 advantage，等于把 reward 的 credit 分配给了 22 个**从未进入环境**的动作维度 —— 这些维度与 reward 无因果关系，纯粹是梯度噪声，且会系统性地把后 22 步推向"看起来像成功轨迹"的偏置。

**处理方案**（推荐）：log-prob 只在**已执行的前 $H$ 步动作维度**上累加：

$$
\log \pi_\theta(a \mid s) = \sum_{k=0}^{N-1} \log \mathcal N\!\left(x_{k+1}^{[0:H]};\ \mu_k^{[0:H]},\ \eta_k^2 I\right)
$$

即在 $\lVert \cdot \rVert^2$ 求和时对动作时间维做 $[0{:}H]$ 切片，$d = H \times \text{action\_dim}$。

注意这不是严格的边缘化（后 22 步与前 10 步在去噪链中通过 self-attention 耦合，`action_dit.py:286` 的全双向 attention），而是一个有偏但方向正确的近似。备选：对 chunk 内做几何衰减加权 $\gamma^j$，$j$ 为 chunk 内步索引，让梯度平滑过渡而非硬截断。建议 P1 用硬切片（简单、可解释），P2 对比衰减加权。

**KL 项则应在全部 32 步上计算** —— 我们希望未执行的部分也保持在 SFT 流形上，不要自由漂移。

---

## 6. 可训练参数与冻结策略

| 模块 | P1 是否训练 | 理由 |
|---|---|---|
| `action_expert`（后 $K$ 层 + `head`） | ✅ 训练 | policy 本体；只训后几层可显著降显存与漂移风险 |
| `action_expert` 前 $30-K$ 层 | ❄️ 冻结 | 保留 SFT 表征 |
| `video_expert` | ❄️ **必须冻结** | ① 它对 action 前向零贡献，训它对 policy 无收益；② 保护 world model 供 P2/P3 复用 |
| `proprio_encoder` | ❄️ 冻结 | 属于观测编码，RL 阶段不应漂移 |
| VAE / text encoder | ❄️ 冻结（已 eval） | `trainer.py:404-412` 现状 |

现成的冻结机制可复用：`_apply_dit_only_train_mode`（`trainer.py:404-412`）、`warmup_proj_only`（`trainer.py:356-397`）。建议新增 `rl_trainable_layers: K` 开关，不复用 `warmup_proj_only`（语义不同，避免混淆）。

$K$ 建议初值 $= 6$（30 层的最后 1/5）。

---

## 7. 基础设施改动清单

按性价比排序：

| # | 改动 | 位置 | 说明 |
|---|---|---|---|
| 1 | **`infer_action` 支持 batch > 1** | `fastwam.py:906-1048`（`:961` 等处硬编码单样本） | **最高优先级**。GRPO 每个决策点要采 $G$ 个 chunk，batch 化后是一次前向而非 $G$ 次 → rollout 吞吐提升接近 $G$ 倍。`prefill_video_cache`（`mot.py:257-341`）只需 prefill 一次、K/V 沿 batch 维 expand，因为组内共享同一观测 |
| 2 | SDE sampler + log-prob 返回 | `scheduler_continuous.py`, `fastwam.py` | §3.4 |
| 3 | Rollout worker + experience buffer | 新增 | 复用 `experiments/libero/run_libero_parallel_test.sh` 的多进程多 GPU 骨架；worker 只做采样，训练进程消费 |
| 4 | RL trainer | 新增，与 `Wan22Trainer` 并列 | 不要改造现有 trainer（它是纯监督 loop，`trainer.py:749-941`），另写以免破坏 SFT 复现 |
| 5 | 独立评估器 | 新增 | 现有 `evaluate()` 不可用，见 §8.4 |
| 6 | reference policy 副本 | RL trainer 内 | 冻结 SFT action expert，用于 KL |

**关于 #1 的额外收益**：batch 化 `infer_action` 对现有评测链路也直接有用（LIBERO 2000 episodes 的评测会明显加速），且是纯粹的工程改动、无算法风险，可以独立先做、独立验证。

---

## 8. 数值陷阱与规避

这几条来自代码精读，每一条都可能静默地让 RL 失效。

### 8.1 不要把 `training_weight` 套到 policy gradient 上

`scheduler_continuous.py:39-47` 的时间步加权是一个以 $\sigma=0.5$ 为中心的高斯 bump：

$$w(t) \propto \exp\!\left(-2\left(\tfrac{t-500}{1000}\right)^2\right) - y_{\min}$$

它在 $\sigma \to 0$ 与 $\sigma \to 1$ 处权重趋 0。而 $\sigma \to 0$ 恰好是去噪链末端、最终动作成形的地方 —— **RL 最需要梯度的区间会被清零**。这个权重是为 SFT 的 loss reweighting 设计的，RL 目标函数中不应出现。

### 8.2 归一化空间不可逆

`SingleFieldLinearNormalizer.forward` 有 `clamp(-5, 5)`（`normalizer.py:127`），而 `backward` 无 clamp（`:129-131`）。因此归一化空间 → 原始空间不是双射。若在归一化空间计算 reward 或 KL，边界样本会失真。**建议**：reward 全部在原始动作空间/环境层面计算；KL 在归一化空间计算（policy 的原生空间）但监控被 clamp 的比例。

### 8.3 action_l2 其实是 MSE，且 evaluate 只抽 1 个样本

- `trainer.py:634` 的 `action_l2` 是 `pow(2).mean()`，即 MSE 而非欧氏距离
- `evaluate()` 每次只随机抽 **1 个** val 样本（`trainer.py:539-542`），metric 噪声极大
- `evaluate()` 还**跳过**了 `action_state_transforms.backward()`（对比 `fastwam_processor.py:295-299`），所以 delta 配置下它报的是 delta 空间误差

**结论：`evaluate()` 完全不能作为 RL 的评估信号**，必须另建评估器（§8.4）。

### 8.4 评估协议必须重建

- LIBERO：4 suites × 10 tasks × 50 trials = 2000 episodes，现有 manager 支持 8 GPU 并行（`run_libero_manager.py:105-111`；`configs/sim_libero.yaml:17-19, 49-51`）
- **必须 paired comparison**：SFT 与 RL 用完全相同的 `initial_state` 列表与 seed，否则 50 trials 的噪声（$\pm 2$–$3\%$）会淹没提升
- 评估时 **关闭 SDE 噪声**（$\lambda = 0$，回到确定性 Euler），否则测的不是部署配置
- held-out：留出一部分 task 完全不参与 RL 训练，用于检验是否过拟合到训练 task

### 8.5 train/deploy horizon 与 dummy 前缀

- chunk 执行长度 $H$ 必须 $=$ 部署 `replan_steps`（§2.2）
- `num_steps_wait = 30` 的 dummy action 前缀（`eval_libero_single.py:472`）不产生梯度，收集时显式标记
- RoboTwin 的 `skip_get_obs_within_replan: true`（`configs/sim_robotwin.yaml:35`）会在 replan 窗口内跳过渲染。RL 收集数据时若需要中间观测，必须关掉它，注意这会改变采样速度

---

## 9. 监控指标

除 reward/成功率外，以下指标对 debug 至关重要：

| 指标 | 健康范围 | 异常含义 |
|---|---|---|
| 退化组比例（组内全 0 或全 1） | $< 50\%$ | 过高 → 任务难度不匹配，换 task 子集或调 $\lambda$ |
| 组内 return std | 显著 $> 0$ | 趋 0 → $\lambda$ 太小，无探索 |
| ratio $\rho$ 的分布 / clip 触发率 | clip 率 $10$–$30\%$ | 过高 → lr 太大或 off-policy 太远 |
| KL to SFT | 缓慢单调上升 | 突增 → 崩塌前兆 |
| 被 clamp 的归一化动作比例 | 稳定 | 上升 → policy 在往动作空间边界跑（reward hacking 信号） |
| 平均 episode 步数 | 下降或平稳 | 上升 → 在"磨蹭"，检查 $\alpha$ |

---

## 10. 里程碑

| 阶段 | 内容 | 交付判据 |
|---|---|---|
| **P0.1** | `infer_action` batch 化 | 与 batch=1 结果逐元素一致（atol 1e-5）；评测吞吐提升 |
| **P0.2** | SDE sampler + log-prob | $\lambda$ sweep 报告：存在 $\lambda$ 使成功率退化 $<3\%$ 且组内 std 非零 **（门禁）** |
| **P0.3** | Rollout worker + buffer + 独立评估器 | 能稳定产出 $\ge 500$ episodes/小时；paired 评估可复现 SFT 基线 |
| **P1** | Chunk-GRPO（方案 A + C），单个 suite | 在 `libero_spatial` 上成功率相对 SFT 提升 $\ge 3\%$，KL 不崩 |
| **P2** | 升级 state-fork 分组（方案 B）+ chunk 内衰减加权 | 方差下降、样本效率提升；扩展到 4 个 suite |
| **P3**（本文外） | video expert value head / dense reward / imagined rollout | —— |

---

## 11. 风险与 fallback

| 风险 | 缓解 |
|---|---|
| $\lambda$ sweep 找不到可用窗口（P0.2 门禁失败） | fallback 到 **加权 BC（AWR/RWR）**：用 advantage 加权的 flow-matching loss，完全不需要 log-prob 与 SDE。收益上限低但无数值风险 |
| 稀疏奖励下退化组过多 | 先在成功率 $30$–$70\%$ 的 task 子集上训（advantage 信号最强）；或提前引入 P3 的 dense 进度奖励 |
| Reward hacking（抖动、绕路、贴边界） | 步数惩罚 + KL 锚定 + 监控归一化动作 clamp 比例 |
| World model 退化 | 冻结 `video_expert`（§6），并周期性检查 video loss 不变 |
| 分布漂移导致崩塌 | KL 锚定 + 定期用 paired 评估做早停；保留 SFT 权重随时回滚 |
| 改动破坏 SFT 复现性 | 所有新增参数默认值保持现有行为；不改 `Wan22Trainer`，另写 RL trainer；CI 校验 `test_action_with_infer_action` 断言仍通过 |

---

## 附录：关键代码位置索引

| 主题 | 位置 |
|---|---|
| flow matching scheduler（加噪/采样/Euler/加权） | `src/fastwam/models/wan22/schedulers/scheduler_continuous.py:18-88` |
| `training_loss`（video + action 双分支） | `src/fastwam/models/wan22/fastwam.py:448-568` |
| MoT attention mask（uncond） | `src/fastwam/models/wan22/fastwam.py:386-407` |
| `first_frame_causal` 定义 | `src/fastwam/models/wan22/wan_video_dit.py:501-505` |
| `infer_action` 快路 + KV cache | `src/fastwam/models/wan22/fastwam.py:906-1048`；`mot.py:257-341, 343-445` |
| action expert 结构 | `src/fastwam/models/wan22/action_dit.py:74, 98-99, 226-302` |
| 未启用的 `action_conditioned` 路径（P2 的 Q(s,a) 载体） | `src/fastwam/models/wan22/wan_video_dit.py:559-591` |
| LIBERO 闭环 rollout | `experiments/libero/eval_libero_single.py:446-581` |
| RoboTwin 闭环 policy | `experiments/robotwin/fastwam_policy/deploy_policy.py:136-311` |
| 归一化 forward/backward | `src/fastwam/datasets/lerobot/utils/normalizer.py:89-131` |
| 现有冻结机制 | `src/fastwam/trainer.py:356-412` |
