# Tail-W4 改了什么：总览

这份文档回答三个问题：**我们在上游 verl 和 vLLM 上改了什么、改在哪里、每块代码做什么**。偏高层，只讲结构和数据流；每个 fork 的逐文件清单在它自己的 `TAILW4_CHANGES.md` 里：

- verl fork：[huanchen-stack/verl @ tailw4-release](https://github.com/huanchen-stack/verl/tree/tailw4-release) → [`TAILW4_CHANGES.md`](https://github.com/huanchen-stack/verl/blob/tailw4-release/TAILW4_CHANGES.md)
- vLLM fork：[huanchen-stack/vllm @ tailw4-release](https://github.com/huanchen-stack/vllm/tree/tailw4-release) → [`TAILW4_CHANGES.md`](https://github.com/huanchen-stack/vllm/blob/tailw4-release/TAILW4_CHANGES.md)

入口仓库里 `third_party/verl` 和 `third_party/vllm` 是子模块，固定在上面两个分支的某个 commit（GitHub 上点子模块会跳到那个 commit，内容就是分支在那个时间点的样子）。

---

## 1. 一句话说清楚这个工作

LoRA RL 训练里，rollout（让模型生成回答）占了大部分时间，而 rollout 的尾部最慢：一个 batch 里大部分回答早就结束了，只剩少数很长的回答还在一个 token 一个 token 地生成，GPU 吃不满。

**Tail-W4** 的做法：每个 rollout 先用 BF16 权重生成；等到"剩下的都是长尾"时，整个 rollout 一次性切换到 INT4（W4A16）权重继续生成，直到这一轮结束。什么时候切由一张**策略表（policy）**决定，表是根据实测的速度和回答长度分布算出来的，并且训练过程中每一步都会根据新观察到的长度分布**在线更新**。

LoRA 训练本身不变：训练仍然对着 BF16 base 做，INT4 只用在 rollout 的尾部。

---

## 2. 两个 fork 怎么分工

| | vLLM fork（推理端） | verl fork（训练端） |
|---|---|---|
| 角色 | **执行**切换 | **决定**切换策略，并驱动训练 |
| 核心内容 | 同时在显存里放 BF16 和 INT4 两份 base 权重；调度器按策略表在 rollout 中途切到 INT4；两种精度各自的 CUDA graph；单 adapter 的 LoRA 快速路径 | 校准（算出初始策略表）；在线更新策略表；把配置翻译成 vLLM 环境变量；训练器里等待新策略的同步点；请求级 trace；Qwen3.5 / Phi-4-mini 的 Megatron LoRA 支持；所有运行脚本 |
| 自有代码量（不含测试和文档） | 核心约 4.2K 行新文件 + 约 1.4K 行改动上游文件；工具约 3.3K 行 | `verl/` 下约 5K 行；脚本和数据准备约 3–4K 行 |
| 默认行为 | 不设任何环境变量时和原版 vLLM 一样 | 不设 `precision_scheduler.*` 配置时和原版 verl 一样 |

**两边之间不走 RPC，全靠文件和环境变量通信**：

```
verl 配置 actor_rollout_ref.rollout.precision_scheduler.*
   │  (verl 翻译成 VLLM_DUAL_PRECISION_* 环境变量，启动 vLLM server 时注入)
   ▼
vLLM 读取：INT4 checkpoint 路径、策略文件路径 policy.json、是否每轮重读策略
   │
   │  rollout 中写出两个文件 ──────────────────────────────┐
   │   - switch_observations.jsonl（每次切换时哪些请求还活着） │
   │   - traces/request_lifetimes_*.jsonl（每个请求的长度）   │  ← 这个由 verl 的 tracer 写
   ▼                                                        ▼
verl 的 online EMA watcher（旁路进程）读这两个文件 → 重算策略 → 原子覆盖 policy.json（revision+1）
   │
   ▼
下一轮 rollout 开始前，训练器等 policy.json 的 revision 变大；vLLM 在 rollout 边界重读 policy.json
```

---

## 3. 一个实验完整跑一遍，各块代码依次登场

入口仓库的 `./run.sh run configs/xxx.yaml` 按下面顺序调用两个 fork 里的东西（`tailw4/plan.py` 里能看到每个任务的具体命令，`./run.sh plan` 会全部打印出来）。

### 3.1 数据（data）
`verl: examples/precision_scheduler/data/prepare_{gsm8k,bigmath,math_sets}.py` 生成训练集和 held-out 测试集 parquet。奖励函数在 `examples/precision_scheduler/rewards.py`，按 `data_source` 分派。

### 3.2 共享资产（assets）
- 共享初始 LoRA：`verl: long_run/train_arm.sh` 只存第 0 步的 adapter 然后退出。所有组、所有 seed 都从这同一个 adapter 开始。
- 全零 LoRA（测速用）：`vllm: tools/rollout_lora/make_zero_lora.py`。
- （如果有 uniform W8 对照组）`verl: scripts/precision_scheduler/quantize_w8a16.py` 生成 W8A16 checkpoint。

### 3.3 校准（calibrate，只有 Tail-W4 组需要）
这一步回答"在这台机器上、这个模型、这个数据分布下，什么时候切最划算"。四个子任务：

1. **测速表（TPOT heatmap）** — `vllm: tools/precision_scheduler/tpot_heatmap.py`
   在不同的"同时在跑的请求数 × 上下文长度"组合下，分别测 BF16 和 INT4 每生成一个 token 要多久。结果 `heatmap.json` 是成本模型的输入。**换硬件必须重测**（A100 上 INT4 快，不代表 H100 上也快）。
2. **长度分布** — `verl: recipes/calibrate_tail_w4.sh`，两遍：
   - 第一遍：纯 BF16 跑几轮 rollout，记下每个请求的长度（BF16 trace）。
   - 第二遍（`cli calib-tail-w4`）：把在几个切点（BF16 长度的 66.7/75/80/90 分位）还没结束的请求，带着它们已经生成的 BF16 前缀，换成 INT4 接着生成，记下切换后还会再生成多长（W4 continuation trace）。这样测的是"中途切换"的真实效果，而不是"从头就用 INT4"。
3. **训练端成本斜率（slope probe）** — 跑一小段 BF16 完整训练，拟合"rollout 之外的训练时间 ∝ token 数"的斜率（`verl: downstream_regression.py`）。因为回答变长不只拖慢 rollout，也拖慢 log-prob 和 update，这个斜率把这部分成本算进去。
4. **初始策略** — 用上面三样东西做一次全局搜索，写出 `policy.json`（见 4.2）。

校准总耗时单独记在 `calib/timing.json`，作为"准备开销"。

### 3.4 训练（train）
每个组 × 每个 seed 一次训练，训练后端是 verl 的 FSDP2（纯 PyTorch，免编译；论文里的数字是 Megatron 跑的，Megatron 支持代码仍在 fork 里，但 release 环境不装）：
- **Tail-W4（在线更新）**：`verl: recipes/continuous_ema.sh`。先用 watcher 写出第 0 版策略，然后后台起 watcher、前台起训练。每一步：
  1. 训练器等 `policy.json` 的 revision 前进（`trainer_base.py` 的 `_policy_revision_barrier`）；
  2. vLLM 在 rollout 边界重读策略，先 BF16 生成，到策略指定的位置切 INT4；
  3. 切换时 vLLM 记一条 switch 记录，verl 的 tracer 记每个请求的开始和结束；
  4. watcher 读这些记录，更新长度分布估计，重算策略，覆盖 `policy.json`，同时往 `online_ema_history.jsonl` 追加一行（**这就是"policy 随分布变化而更新"的证据**）；
  5. 训练器照常做 reward、old log-prob、update、把 LoRA 权重同步给 vLLM（INT4 那份不动）。
- **其他组**（BF16、uniform W4/W8、固定切点 fixed_k、静态 Tail-W4）：`verl: long_run/train_arm.sh`，策略是一个固定的字符串或固定的文件，不起 watcher。
  - 注意 **BF16 基线也跑在双精度引擎上**（策略是"永不切换"），这样它和 Tail-W4 用的是同一套 LoRA 快速路径和 CUDA graph，比较才公平。原版 vLLM 的 BF16（`bf16_plain`）只作参考组。

### 3.5 评测（eval，只有 accuracy 线）
`verl: long_run/evaluate_lora_patch.py`，对指定 checkpoint 做 held-out 贪心解码评测。

### 3.6 manifest
入口仓库 `tailw4/protocol.py` 检查各组设置是否一致、是否都跑完、效率记录是否齐全，写 `manifest.json`。

---

## 4. 核心机制再展开一点

### 4.1 双精度常驻（vLLM：`vllm/model_executor/dual_precision/`）
- 启动时先正常加载 BF16 模型和 LoRA，再加载一份 INT4 checkpoint，按模块名把 INT4 的线性层挂到对应的 LoRA 层旁边（"shadow"）。
- 每个 LoRA 层的 base GEMM 走同一个自定义算子，算子内部看当前精度是 BF16 还是 INT4 来选权重。所以模型结构不变，torch.compile 的图也只有一份。
- 启动时自动做一次检查：INT4 和 BF16 输出的余弦相似度太低就拒绝启动（防止挂错 checkpoint）。
- verl 同步权重时只更新 LoRA，INT4 shadow 不动；sleep/wake 时两份一起卸载和恢复。
- 支持 GPTQ / AutoRound / compressed-tensors INT4（以及 NVFP4，只在 Blackwell 上验证过）。

### 4.2 策略表和切换（vLLM：`vllm/v1/core/sched/precision_policy.py`、`precision_switch.py`；verl：`verl/experimental/precision_scheduler/`）
- **决定权在调度器**：调度器每一步看三个量：当前最长回答已经生成到第几个 token（frontier，按 250 token 一格）、prompt 长度档、还剩几个请求在跑。拿这三个量去查表，表里给出"应该在哪个 frontier 切"。到了就切，**单向**，一直 INT4 到这一轮 rollout 结束。
- 为什么放调度器而不是 worker：需要看整轮 rollout 的历史，而且必须单向锁定，否则 prefill 和请求结束交错时会来回切。
- **表怎么算**（verl `policy_builder.py` + `cost_model.py` + `hazard.py`）：对每个状态比较"一直 BF16"和"BF16 到 f 然后 INT4"的预期总成本 = rollout 时间（测速表 × 预期还剩多少请求）+ 训练端时间（斜率 × 预期 token 数）。预期还剩多少请求来自长度分布（hazard 表），INT4 会让回答变长这一点由 W4 continuation 数据体现。只有严格更便宜时才切。
- **在线更新**（verl `online_ema.py`）：训练中模型的回答长度分布会变（通常越训越长或越短），watcher 每一轮用新数据加权更新分布估计并重算表；每轮最多挪 2000 token，防止抖动。

### 4.3 LoRA 快速路径（vLLM：`vllm/lora/` 下几处）
RL rollout 里所有请求用同一个 adapter，原版 vLLM 的多 adapter（Punica）路径在这种情况下有不少浪费（包括每步一次 GPU→CPU 同步）。快速路径换成两次普通 GEMM，并把 QKV、gate-up 等合并成一次。消融里可以用 `fast_path: false` 关掉它，单独看它贡献了多少。

### 4.4 两种精度的 CUDA graph（vLLM：`vllm/v1/cudagraph_dispatcher.py`、`gpu_model_runner.py`）
精度成为 CUDA graph 键的一部分，小 batch 下 INT4 也有自己的 graph（尾部恰好都是小 batch，没有 graph 的话 INT4 的加速会被 launch 开销吃掉）。

---

## 5. 训练端为支持新模型做的改动（verl）

和 Tail-W4 方法无关的 Megatron LoRA 支持（论文用；release 默认走 FSDP2，不用这些）：
- `verl/utils/megatron_peft_utils.py`：Megatron 的 LoRA 层名和 HF / vLLM 层名的对应（Qwen3.5 的 GatedDeltaNet `in_proj` 拆成四个，Phi3 的 fused `qkv_proj` / `gate_up_proj`）。
- `verl/models/mcore/phi3_bridge.py`：Phi3 的 Megatron-Bridge。
- 若干小修：Qwen3.5 M-RoPE 的 position_ids、多模态 token 标注的崩溃、权重同步分项计时、显存回收等。

---

## 6. 哪些是可选的、哪些是历史遗留

主流程（`run.sh` 实际会调用的）之外还有一些东西留在 fork 里：
- **可选工具**：LoRA kernel 消融（`vllm: tools/rollout_lora/kernel_ablation.py`）、策略日志回放、离线 trainer 计时（verl `replay_regression/`、`recipes/train_replay.sh`）。不影响主流程，需要补证据时用。
- **默认关闭的功能**：切换时重新 prefill（re-prefill，实验证明不如直接复用 BF16 的 KV cache，所以默认关）、NVFP4 shadow（Blackwell 才有意义）、Marlin 输入补齐（给已删除的 Nemotron 用的）。
- **旧环境脚本**：verl 的 `scripts/precision_scheduler/env/{activate.sh,check_env.py,...}`，已被入口仓库的 `setup.sh` 取代。
- **部分设计文档已过时**：vLLM `docs/design/model_support.md` 还写着已删除的 Gemma-4 / Nemotron；verl `docs/precision_scheduler/pending_vllm_patches/` 描述的补丁其实已经合进 vLLM fork。以本文档和两个 `TAILW4_CHANGES.md` 为准。

---

## 7. 想找某样东西时去哪里

| 想看… | 去这里 |
|---|---|
| 一个实验具体跑了哪些命令 | 入口仓库 `./run.sh plan configs/xxx.yaml` |
| 切换在哪里发生 | vLLM `vllm/v1/core/sched/precision_switch.py`（`tick`） |
| 策略表格式和查表规则 | vLLM `vllm/v1/core/sched/precision_policy.py` |
| 策略表怎么算出来 | verl `verl/experimental/precision_scheduler/policy_builder.py`、`cost_model.py` |
| 在线更新 | verl `verl/experimental/precision_scheduler/online_ema.py` |
| 所有配置项和对应环境变量 | verl `verl/workers/config/precision_scheduler.py`（`ENV_BY_KEY`）；vLLM `vllm/envs.py` |
| 训练器等新策略的地方 | verl `verl/trainer/ppo/v1/trainer_base.py`（`_policy_revision_barrier`） |
| INT4 权重怎么加载和挂上去 | vLLM `vllm/model_executor/dual_precision/loader.py`、`binding.py` |
| 每个运行脚本吃哪些环境变量 | verl `examples/precision_scheduler/common.sh` 文件头 |
