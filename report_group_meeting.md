# FastWAM Franka 真机后训练闭环 — 组会材料

## 1. 闭环流程图

PNG: `report_post_training_loop.png`

Mermaid 源码(可贴飞书/语雀/Notion 渲染):

```mermaid
flowchart LR
    subgraph DEPLOY["部署侧(已跑通)"]
        A["① 真机 Rollout<br/>Franka server + client"]
        B["② 自动成败判定<br/>夹爪状态 / 末端高度 / 图像检测"]
    end
    subgraph DATA["数据侧"]
        C["③ 失败数据回流<br/>失败轨迹 + 新场景追加进 mix3"]
    end
    subgraph TRAIN["训练侧"]
        D["④ 后训练<br/>LoRA / fixlora,约 1 天 / 9750 step"]
        E["⑤ 离线评估<br/>PSNR 24.5(VAE 上限 29.4)/ action-L2 0.0015"]
        F["⑥ 分析与下一轮<br/>定位 offline↑ 真机↓ 的 gap"]
    end
    A --> B --> C --> D --> E --> F --> A
    X["训练-部署一致性<br/>server 复用 dataset processor<br/>text-mask bug:12.7 → 26.2 dB"] -.-> F
    Y["世界模型置信度<br/>预测视频 vs 真实视频偏差<br/>→ 早停 / 重规划 / 标记待采集"] -.-> A
```

## 2. 已有实验结果(可直接用)

| run (step 9750) | PSNR pr↔gt | VAE上限 rd | action_l2 | val_loss |
|---|---|---|---|---|
| **fixlora (joint+delta)** | **24.51** | 29.40 | **0.0015** | 0.249 |
| full (joint+delta) | 24.29 | 29.16 | 0.0019 | 0.474 |
| uncond fixlora | 24.27 | 29.14 | 0.0016 | 0.379 |
| absolute lora | 24.24 | 29.30 | 0.0018 | 0.131 |
| lora (joint+delta) | 24.01 | 29.06 | 0.0019 | 0.235 |
| uncond lora | 23.94 | 28.97 | 0.0027 | 0.368 |
| warmup lr1e-4 (step 3250) | 20.83 | 25.52 | 0.0065 | 0.380 |

mask 消融: train-mask 26.2 dB vs raw-mask 12.7 dB(部署一致性 bug,已修 server)

## 3. 可讲的三个发现

1. **文本条件几乎无效**: cond vs uncond 差距 < 0.6 dB;raw-mask 下 PSNR 崩到 12.7 —— text conditioning 链路有 bug/没生效
2. **fixlora 参数效率最优**: 以部分冻结的参数达到 SOTA(full/lora 之上),且 full 的 val_loss 异常偏高(0.474 vs 0.235)
3. **离 VAE 上限还有 5 dB**: PSNR 24.3 vs VAE recon 29.2,train/loss 仍在下降 → 训练未饱和,继续训练有空间

## 4. 现有数据能做的实验

### 零成本(纯读已有文件)
- [ ] 全 run 指标柱状图(上表画成 bar chart)
- [ ] 训练早期曲线: wandb 本地文件可解析 step 10~1340 的 eval 指标(26 个 eval 点)
- [ ] 文本条件消融图: cond/uncond × lora/fixlora 四宫格
- [ ] mask gap 可视化: train-mask vs raw-mask 两个 dump 的视频/指标对比

### 今晚可跑(GPU 0 空闲)
- [ ] **val-split 泛化评估**(推荐): `scripts/eval_ckpt_on_dataset.py --split val`,用 fixlora + full 两个 ckpt,~1h,得到 train vs val PSNR 泛化数字
- [ ] **多 ckpt 收敛曲线**: step 500/1500/3000/5000/7500/9750 各跑一次 eval,画 PSNR vs step
- [ ] **继续训练过夜**: resume full/fixlora 到 ~14k 步(约 8h),明天展示持续收敛或过拟合
- [ ] **skiphead 重跑**: `mix3_joint_delta_lr2e-4_bs128_fixlora_skiphead` 上次没训起来(无 ckpt),修复后重跑,对比 fixlora 验证数据清洗收益
