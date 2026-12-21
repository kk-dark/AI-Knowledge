# LLM 关键技术栈知识地图

**版本日期：2026 年 12 月 15 日**  
**范围：** 从模型与训练、推理执行、KV cache 与 GPU 内核，到分布式部署、应用集成和评测。以 Transformer 自回归语言模型和 vLLM 部署为主线。

**专题导航**　模型平台与 Hugging Face 工具链见 §12.8，PEFT 方法与 Qwen 参数量算例见 §13.7，训练、交付与评测见 §13.8，本机工具调用实验见 §17.1。

**容量计算导航**　§5.5–5.6 计算 CPU 与 SSD 放得下多少 KV、读回要多久。§6.2–6.6 对照数值格式并手算量化误差与分组开销。§16.2 从模型结构推导参数量、权重大小和可用并发。§16.3 计算微调显存、训练步数与耗时。

> 文中的论文结论会标出实验条件或研究范围。论文中的加速比来自作者特定硬件、模型和请求分布，不能直接当作另一套机器的性能承诺。vLLM 参数、支持矩阵和特性处于持续演进中，实际配置需要按已安装版本核对。

## 目录

- [1. 一张总览图](#1-一张总览图)
- [2. LLM 推理的一次请求如何运行](#2-llm-推理的一次请求如何运行)
  - [2.1 从对话文本到 token](#21-从对话文本到-token)
  - [2.2 自回归生成](#22-自回归生成)
  - [2.3 Prefill 和 decode 的硬件特征](#23-prefill-和-decode-的硬件特征)
- [3. Transformer 模型结构与模型制品](#3-transformer-模型结构与模型制品)
  - [3.1 Attention、位置编码和 KV 状态](#31-attention位置编码和-kv-状态)
  - [3.2 MHA、MQA、GQA 与 MLA](#32-mhamqagqa-与-mla)
  - [3.3 Dense 与 MoE](#33-dense-与-moe)
  - [3.4 权重文件不是完整模型](#34-权重文件不是完整模型)
- [4. 请求调度技术](#4-请求调度技术)
  - [4.1 静态 batching、动态 batching 与连续批处理](#41-静态-batching动态-batching-与连续批处理)
  - [4.2 Chunked prefill](#42-chunked-prefill)
  - [4.3 排队、准入、抢占与公平性](#43-排队准入抢占与公平性)
- [5. KV cache、PagedAttention 与前缀复用](#5-kv-cachepagedattention-与前缀复用)
  - [5.1 KV cache 为什么消耗显存](#51-kv-cache-为什么消耗显存)
  - [5.2 PagedAttention 是什么](#52-pagedattention-是什么)
  - [5.3 FlashAttention 与 PagedAttention 的分工](#53-flashattention-与-pagedattention-的分工)
  - [5.4 Prefix caching](#54-prefix-caching)
  - [5.5 KV cache 的量化、offload 与远端缓存](#55-kv-cache-的量化offload-与远端缓存)
  - [5.6 KV 回迁的盈亏平衡点](#56-kv-回迁的盈亏平衡点)
- [6. 量化与精度](#6-量化与精度)
  - [6.1 先区分被量化的对象](#61-先区分被量化的对象)
  - [6.2 FP、BF 与整数格式](#62-fpbf-与整数格式)
  - [6.3 训练后量化与量化感知训练](#63-训练后量化与量化感知训练)
  - [6.4 量化对性能的条件性影响](#64-量化对性能的条件性影响)
  - [6.5 量化对象的组合与部署读数](#65-量化对象的组合与部署读数)
  - [6.6 手算 INT4、INT8 的误差和实际位宽](#66-手算-int4int8-的误差和实际位宽)
- [7. 注意力 kernel、GEMM 与执行图](#7-注意力-kernelgemm-与执行图)
- [8. 推测解码与多 token 预测](#8-推测解码与多-token-预测)
- [9. 多 GPU 与集群并行](#9-多-gpu-与集群并行)
  - [9.1 MoE Expert Parallelism 的 token 路径](#91-moe-expert-parallelism-的-token-路径)
- [10. Prefill / Decode 分离（PD disaggregation）](#10-prefill--decode-分离pd-disaggregation)
  - [PD 分离需要回答的问题](#pd-分离需要回答的问题)
- [11. 推理引擎、API 与工具调用](#11-推理引擎api-与工具调用)
  - [11.1 推理引擎负责什么](#111-推理引擎负责什么)
  - [11.2 Tool calling 是协议闭环](#112-tool-calling-是协议闭环)
  - [11.3 结构化输出](#113-结构化输出)
  - [11.4 生成控制参数](#114-生成控制参数)
  - [11.5 解码策略与束搜索](#115-解码策略与束搜索)
  - [11.6 按任务设置参数的起点](#116-按任务设置参数的起点)
  - [11.7 推理输出的后处理](#117-推理输出的后处理)
- [12. RAG、Embedding、Reranker 与 Agent](#12-ragembeddingreranker-与-agent)
  - [12.1 上下文工程与记忆](#121-上下文工程与记忆)
  - [12.2 缓存命中率与上下文利用指标](#122-缓存命中率与上下文利用指标)
  - [12.3 RAG 与 Agent 的评测闭环](#123-rag-与-agent-的评测闭环)
  - [12.4 ReAct 与 Agent 编排框架](#124-react-与-agent-编排框架)
  - [12.5 MCP 与模型工具接口](#125-mcp-与模型工具接口)
  - [12.6 开源项目选型与组合实践](#126-开源项目选型与组合实践)
    - [常见组合方式](#常见组合方式)
  - [12.7 模型研发方与服务提供商](#127-模型研发方与服务提供商)
  - [12.8 模型与数据平台、工具库与托管推理](#128-模型与数据平台工具库与托管推理)
    - [12.8.1 在 Hugging Face 上如何读懂一个模型](#1281-在-hugging-face-上如何读懂一个模型)
    - [12.8.2 Hugging Face 生态中各库分别解决什么问题](#1282-hugging-face-生态中各库分别解决什么问题)
    - [12.8.3 平台和工具的选型边界](#1283-平台和工具的选型边界)
- [13. 训练数据、预训练与后训练](#13-训练数据预训练与后训练)
  - [13.1 预处理与训练数据治理](#131-预处理与训练数据治理)
  - [13.2 预训练目标与训练系统](#132-预训练目标与训练系统)
  - [13.3 后训练：SFT、偏好数据与对齐目标](#133-后训练sft偏好数据与对齐目标)
  - [13.4 强化学习后训练](#134-强化学习后训练)
  - [13.5 教师模型蒸馏](#135-教师模型蒸馏)
  - [13.6 微调与适配方法](#136-微调与适配方法)
  - [13.7 PEFT 参数高效微调](#137-peft-参数高效微调)
    - [13.7.1 方法谱系与取舍](#1371-方法谱系与取舍)
    - [13.7.2 LoRA 参数怎么算](#1372-lora-参数怎么算)
    - [13.7.3 训练参数与常见误判](#1373-训练参数与常见误判)
    - [13.7.4 QLoRA 与显存预算](#1374-qlora-与显存预算)
  - [13.8 从训练到 vLLM 交付](#138-从训练到-vllm-交付)
- [14. 多模态扩展](#14-多模态扩展)
- [15. 性能指标与正确的测试方法](#15-性能指标与正确的测试方法)
  - [建议的评测顺序](#建议的评测顺序)
- [16. 容量估算、生产部署与优化决策框架](#16-容量估算生产部署与优化决策框架)
  - [16.1 三类显存预算](#161-三类显存预算)
  - [16.2 推理部署参数的容量估算](#162-推理部署参数的容量估算)
  - [16.3 训练参数、显存与步数估算](#163-训练参数显存与步数估算)
    - [训练显存先分账](#训练显存先分账)
    - [batch、token 数、步数与 checkpoint](#batchtoken-数步数与-checkpoint)
    - [从目标质量到训练成本的估算顺序](#从目标质量到训练成本的估算顺序)
    - [训练耗时和 checkpoint 算例](#训练耗时和-checkpoint-算例)
  - [16.4 先定位瓶颈，再挑优化](#164-先定位瓶颈再挑优化)
  - [16.5 生产推理参考架构](#165-生产推理参考架构)
  - [16.6 Docker 单机和多副本实践](#166-docker-单机和多副本实践)
  - [16.7 Kubernetes GPU Serving 与发布策略](#167-kubernetes-gpu-serving-与发布策略)
  - [16.8 分流、扩缩容与容灾](#168-分流扩缩容与容灾)
- [17. 对当前本机部署的映射](#17-对当前本机部署的映射)
  - [17.1 用 Qwen2.5-1.5B 走通一次 PEFT 实验](#171-用-qwen25-15b-走通一次-peft-实验)
- [18. 阅读路线](#18-阅读路线)
- [19. 术语速查](#19-术语速查)
- [20. 参考文献与官方资料](#20-参考文献与官方资料)
  - [模型基础、架构与训练](#模型基础架构与训练)
  - [Serving、调度与显存管理](#serving调度与显存管理)
  - [GPU 内核、量化与生成加速](#gpu-内核量化与生成加速)
  - [部署、接口、评测与应用](#部署接口评测与应用)
  - [上下文、Agent、缓存指标与互操作协议](#上下文agent缓存指标与互操作协议)
  - [开源推理、应用与观测项目](#开源推理应用与观测项目)
  - [生成参数、API 与模型研发方](#生成参数api-与模型研发方)
  - [数据治理、预训练与后训练](#数据治理预训练与后训练)
  - [模型平台与参数高效微调](#模型平台与参数高效微调)
  - [数值格式、量化与内存预算](#数值格式量化与内存预算)
  - [MoE、稀疏路由与专家并行](#moe稀疏路由与专家并行)
  - [生产部署、Kubernetes 与弹性扩缩容](#生产部署kubernetes-与弹性扩缩容)
  - [引文与版本说明](#引文与版本说明)

## 1. 一张总览图

```mermaid
flowchart LR
    A["语料与数据治理"] --> B["Tokenizer 与词表"]
    B --> C["Transformer 模型结构"]
    C --> D["预训练"]
    D --> E["后训练<br/>SFT / 偏好优化 / RL"]
    E --> F["模型制品<br/>权重 / config / tokenizer / chat template"]
    PE["可训练参数<br/>全参数 / PEFT（如 LoRA）"] --- E
    Hub["模型与数据平台<br/>Hugging Face / ModelScope"] --> A
    F --> Hub
    Hub --> G

    F --> G["推理服务引擎<br/>vLLM 等"]
    H["API 请求<br/>messages / tools / sampling"] --> I["Chat template 与 tokenization"]
    I --> J["调度器"]
    G --> J

    J --> K["Prefill<br/>并行处理输入上下文"]
    K --> L["KV cache"]
    L --> M["Decode<br/>逐步生成 token"]
    M --> N["Sampling / stopping"]
    N --> O["流式响应 / tool call"]
    O --> P["应用层执行工具、RAG 或工作流"]
    P --> H
    P --> W["Agent loop / ReAct<br/>LangChain / LangGraph / DeepSeek Harness"]
    W --> P
    P --> X["上下文工程<br/>历史 / 检索 / 摘要 / 记忆"]
    X --> H
    Y["MCP / OpenAI-compatible API<br/>模型与工具互操作"] --- P

    J --> Q["连续批处理 / chunked prefill"]
    L --> R["Paged KV / prefix cache / KV 量化与 offload"]
    G --> S["Attention 与 GEMM 内核<br/>FlashAttention / FlashInfer / Triton"]
    G --> T["量化与执行图<br/>FP16 / BF16 / FP8 / INT4 / CUDA Graph"]
    G --> U["并行与集群<br/>TP / PP / DP / EP / CP / PD 分离"]
    V["指标与测试<br/>TTFT / TPOT / token cache hit / context utilization / SLO"] --- G
    V --- P
```

这张图按一次请求的真实数据流组织。模型架构和训练决定模型能做什么，模型制品决定运行时如何解释输入和权重，推理引擎负责高效执行，应用层负责把生成结果转成业务动作。服务效果最终由模型质量、请求分布、硬件、运行时和测量口径共同决定。

## 2. LLM 推理的一次请求如何运行

### 2.1 从对话文本到 token

应用一般提交一组带角色的消息，例如 `system`、`user`、`assistant` 和 `tool`。Tokenizer 将文本编码成 token ID，chat template 再按模型训练时见过的协议，将角色、正文、工具调用和结束标记拼成模型输入。许多所谓的“模型不遵循对话格式”或“工具调用异常”，根因其实是模板、special token 或解析器与模型不匹配。[2][26]

Token 不等于一个汉字或一个英文单词。模型的上下文长度以 token 计数。不同 tokenizer 对同一段文本可能产生不同数量的 token，因此容量估算、最大长度和 benchmark 都应使用实际模型 tokenizer。

### 2.2 自回归生成

典型 decoder-only LLM 根据前文逐 token 生成，概率分解可写成：

```text
P(y | x) = ∏t P(y_t | x, y_<t)
```

该分解表达了自回归模型逐步预测下一个 token 的方式。[1]

每轮生成都从当前序列预测下一个 token。输入 prompt 先经过 **prefill**，系统计算整段上下文的状态并产生首个输出 token。之后进入 **decode**，每轮通常只输入新 token，同时读取历史注意力状态，继续生成后续 token。

### 2.3 Prefill 和 decode 的硬件特征

| 阶段 | 输入工作 | 常见主要瓶颈 | 用户侧常见感受 |
|---|---|---|---|
| Prefill | 并行处理已有 prompt 的 token，计算各层注意力状态 | 大 prompt 时计算量和 attention 工作量高 | 首 token 等待时间 |
| Decode | 每次生成一个或少数 token，重复读取模型权重并访问 KV cache | batch 较小时常受显存带宽限制，长上下文会增加 KV 读取 | token 间隔与输出流畅度 |

Prefill 和 decode 的计算形态不同，所以同一批请求会有资源争用。短输出、长输入的负载重视首 token 时间，长输出负载更关注每 token 延迟和持续生成速度。Orca 的迭代级调度、Sarathi-Serve 的分块 prefill、DistServe 的 prefill/decode 分离分别从调度和资源分配角度处理这类差异。[9][13][16]

## 3. Transformer 模型结构与模型制品

### 3.1 Attention、位置编码和 KV 状态

标准自注意力可概括为：

```text
Attention(Q, K, V) = softmax(QKᵀ / √d) V
```

`Q`、`K`、`V` 分别表示 query、key 和 value 投影。解码时每个新 token 需要访问历史 token 的 key/value 状态，因此引擎会将这些状态存入 KV cache，避免每一步重新计算整段历史。

位置编码为模型提供 token 顺序信息。RoPE 将位置信息作用到 query 和 key 表示中，是许多 decoder 模型采用的位置编码方案。模型架构还会规定层数、hidden size、attention heads、KV heads、head dimension、词表和最大位置长度等关键配置。[3]

### 3.2 MHA、MQA、GQA 与 MLA

这些注意力结构会显著影响 KV cache 容量和 decode 的内存流量。

| 结构 | Key/Value heads | 直觉解释 | KV cache 影响 |
|---|---:|---|---|
| MHA | 每个 query head 都有独立 KV head | 表达能力灵活，KV 状态较多 | 基准占用较大 |
| MQA | 全部 query heads 共用一个 KV head | 大幅减少 KV 状态 | cache 更小，质量和架构需由模型训练适配 |
| GQA | 一组 query heads 共用一个 KV head | 在 MHA 与 MQA 之间折中 | 常能降低 KV 占用和带宽需求 |
| MLA | 将注意力状态压缩到 latent 表示，具体计算依模型实现 | 以模型结构设计降低缓存成本 | 需运行时和 kernel 支持，不能简单按 GQA 公式套算 |

GQA 的论文通过从 MHA checkpoint 转换并继续训练来构造多查询模型。关键是这些结构通常属于模型架构本身，不能只在启动命令里切换注意力头数而不改变模型。[4]

### 3.3 Dense 与 MoE

**Dense（稠密）模型**在每一层都会执行该层完整的 attention 和 FFN 权重。给定结构、序列长度和精度时，每个 token 的主要矩阵计算量大致随总参数量增长。它的执行路径相对规则，适合连续批处理和成熟的 GEMM kernel。

**Sparse MoE（稀疏混合专家）**通常保留 dense attention，在部分 FFN 层放置多个 FFN expert。router 根据每个 token 的隐藏状态计算 expert 分数，再选 top-k 个 expert；选中 expert 的输出按 gate 权重合并。某些架构还会有所有 token 都执行的 shared expert。因而应区分**总参数量**、**每 token 激活参数量**、每层专家数和每 token 选中的 expert 数 `k`。一个直观近似是：

```text
MoE 每 token 激活参数 ≈ 始终执行的参数
                        + 每个 MoE 层被选中的 k 个 expert 参数
                        + router 参数
MoE 总参数 ≈ 始终执行的参数 + 所有 expert 参数 + router 参数
```

这只是权重计数，不是完整 FLOPs 公式。attention、共享专家、router、词表层、激活函数、并行和 padding 都会影响计算。以论文报告为例，Mixtral 8×7B 有约 47B 总参数，每个 token 选 8 个 FFN expert 中的 2 个，推理激活约 13B 参数。DeepSeek-V3 报告 671B 总参数、每 token 激活 37B 参数。`8×7B` 不代表每个 token 做 56B 参数量的计算，也不代表只需 7B 权重显存。[147][149][150]

**“激活参数少”不等于“只存激活 expert”。** 为任意 token 执行准备模型时，权重总量依然需要由 GPU 集群、CPU/存储 offload 或按需装载来承载。Expert Parallelism 可以把 expert 权重分片到多个 rank，但不会消除整个部署的权重总量。高 top-k 会增加每 token 专家 FFN 计算和 dispatch 数据量。即使 top-k 不高，router 热点或跨节点搬运也可能成为瓶颈。MoE 通常用较低的激活计算换取更大的模型容量，实际速度是否更快取决于 batch、专家负载、GPU 数量和互连。[147][148][149][150]

**Router 与 top-k。** `E` 个 expert 的 router 对隐藏状态 `x` 计算分数 `g(x)`，再令 `S=TopK(g(x), k)`。典型输出可写为 `y=Σ(e∈S) p_e f_e(x)`，其中 `f_e` 是 expert FFN，`p_e` 是选中 expert 的路由权重。top-1 减少单 token 专家计算和通信，但增加单 expert 承载与路由稳定性压力。top-2 等多路由可组合多个 expert，但增加 FFN 执行量和网络交换。具体模型可能使用 softmax 或 sigmoid、分组 top-k、shared expert 或特定归一化，需查模型配置和论文，而不能仅从 MoE 标签推断。[148][149][150]

**负载均衡和容量限制。** 如果很多 token 同时涌入少数 expert，热点 expert 会拖慢该层，其他 GPU 可能空等。训练实现常按 token batch、专家数 `E` 和 top-k `k` 估算每专家容量，常见形式为 `capacity ≈ capacity_factor × tokens_per_batch × k / E`。capacity factor 越大，溢出或丢 token 的风险越低，但缓冲区、padding 和计算浪费可能更高。具体的溢出处理、token dropping、二次路由或动态扩容行为因模型和运行时不同。[148][151]

训练时可用 load-balancing auxiliary loss 促使 router 分数和实际分配更均匀。辅助损失过强可能干扰主任务目标。DeepSeek-V3 报告 auxiliary-loss-free 路由负载均衡，并保留较小的 sequence-wise balance loss 来抑制单序列内的极端不均衡，说明平衡策略存在不同设计取舍。部署侧的 Expert Parallel Load Balancer 可动态调整逻辑 expert 到 rank 的放置以降低 rank 间不平衡，但需要实测其重映射和通信成本。[148][150][152][153]

评估 MoE 不要只看总 tokens/s。至少观测每层 expert token count 的均值和分布、最大/平均 expert 负载比或变异系数、容量溢出/丢弃 token 数、router 熵或辅助损失（训练）、EP rank 利用率、dispatch/combine 字节和 all-to-all 时间、端到端 TTFT/TPOT/Goodput。总体吞吐升高而热点层 TPOT 或尾延迟变差时，通常需要同时检查流量和放置，而不只是扩大 `max_num_seqs`。[150][151][152]

评估模型能否部署时，分别估算**全体 expert 权重驻留需求**和**每 token 实际执行量**，再核对模型实现、权重格式、EP 支持、并行拓扑、通信 backend、KV cache 与请求长度。KV cache 由 attention 层数、KV heads、head dimension、dtype 和活动 token 数决定，不能用激活参数比例去缩小。MoE 只是模型内部条件计算机制，服务调度仍需给完整请求上下文预留 KV。[149][150]

### 3.4 权重文件不是完整模型

部署一个 checkpoint 通常还需要模型配置、Tokenizer、special token 定义、chat template 和量化元数据。权重文件描述张量数据，配置描述模型结构，Tokenizer 与模板描述输入输出协议。加载成功只说明权重可以执行，并不保证对话模板正确、工具协议兼容或能力达到预期。

## 4. 请求调度技术

### 4.1 静态 batching、动态 batching 与连续批处理

**Static batching** 把一批请求绑在一起执行。某个请求提前结束时，其他请求仍继续运行，批次结束前新请求通常不能加入。生成长度差异越大，GPU 空转和排队浪费越明显。

**Continuous batching** 在每个生成迭代边界更新活动请求集合。完成的序列退出，新到请求可以在调度器允许时加入。它也常被称为 iteration-level 或 iteration scheduling。关键改进来自批次生命周期不再被最长请求固定住，而非单纯“把 batch size 调大”。Orca 是这一调度思路的重要系统研究。[9]

连续批处理会提升资源利用和系统总吞吐，但排队、批量组成和公平性仍影响单请求延迟。必须同时看吞吐和延迟分位数。

### 4.2 Chunked prefill

长 prompt 可以被拆成多段 token chunk，分多个执行 step 处理。调度器可将 prefill chunk 与正在 decode 的请求一起组成批次，限制某一次长 prefill 对活跃 decode 的冲击。vLLM 文档说明其 V1 调度在可用预算内优先处理 decode，再为 prefill 分配剩余 token budget，较长 prompt 在需要时分块。[12][13]

调节相关参数时，要分清：

- `max_num_batched_tokens` 限制每个执行 step 可处理的 token 总预算，影响 prefill 粒度和执行批次规模。
- `max_num_seqs` 限制一个执行 step 中的序列数上限。
- `max_model_len` 限制单请求总上下文长度，包含输入与生成部分。
- `gpu_memory_utilization` 等参数影响引擎用于权重、运行时和 KV cache 的显存规划。

这些值不能孤立地越高越好。较大的 token budget 有利于吞吐或 prefill，但可能拉长某些迭代；更大的上下文和并发会竞争 KV cache。

### 4.3 排队、准入、抢占与公平性

调度器要决定请求何时入场、每步执行多少工作、显存不足时怎样处理请求，以及怎样避免某一类请求长期饥饿。KV block 不足时，引擎可能抢占请求并重新计算或交换状态。Chunked prefill 可以减少长输入一次占满执行预算的情况。工作负载的 prompt 长度、生成长度和到达速率，都会改变调度策略的结果。

## 5. KV cache、PagedAttention 与前缀复用

### 5.1 KV cache 为什么消耗显存

对标准 Transformer，每 token 的理论 KV cache 字节数可近似写为：

```text
KV bytes/token ≈ 2 × number_of_layers × number_of_KV_heads
                 × head_dimension × bytes_per_element
```

开头的 `2` 对应 key 与 value。BF16/FP16 元素一般按 2 bytes 估算。单个请求占用大约等于每 token 字节数乘以当前缓存 token 数。模型的 KV head 数、层数、缓存 dtype、上下文长度和并发请求都会改变总占用。混合 attention、滑动窗口、MLA、并行分片等架构还需要按具体实现计算。

**权重显存和 KV cache 是两份不同预算。** 量化权重能腾出空间，但每个 token 的 cache 是否也量化取决于 KV dtype 和内核支持。长上下文模型可能先耗尽 KV cache，而不是权重显存。

### 5.2 PagedAttention 是什么

PagedAttention 借鉴操作系统虚拟内存分页的思路，将每个请求的 KV cache 划分成固定大小的 block。逻辑 token 序列通过 block table 映射到 GPU 上不必连续排列的物理 block。这样避免为每个请求预留一段最大长度的连续显存，减少外部碎片，并便于按需分配、释放和共享 cache block。vLLM 原始论文指出，KV cache 管理低效会限制可并行请求数，并在其论文的测试负载上报告较基线更高的吞吐。[10]

PagedAttention 主要解决**KV cache 的分配与访问组织**。它不是“把显存分页后就能无限扩展上下文”，也不是与所有 attention kernel 同义。GPU 仍需存储或访问真实 KV 数据，分页结构本身也有 block table 和 kernel 访问成本。

### 5.3 FlashAttention 与 PagedAttention 的分工

FlashAttention 是 IO-aware 的精确 attention 算法，通过分块计算减少 GPU 高带宽显存与片上 SRAM 之间的读写。它降低 attention 的中间值物化和数据搬运量，不改变标准全注意力关于序列长度的二次算术复杂度。FlashAttention-2 又改进了并行度和工作划分。[18][19]

| 技术 | 主要优化对象 | 主要目标 |
|---|---|---|
| PagedAttention | 每请求 KV cache 的物理内存布局和 block 管理 | 减少碎片，按需分配，支持共享 |
| FlashAttention | attention 计算的数据流与 GPU kernel | 减少 HBM 读写，提高 attention kernel 效率 |
| Continuous batching | 活动请求集合和执行调度 | 提高请求混合执行效率 |
| Prefix caching | 相同 prompt 前缀对应的 KV 计算结果 | 避免重复 prefill |

这几项可以共存，因为优化层次不同。

### 5.4 Prefix caching

Prefix caching 复用相同 token 前缀已计算的 KV blocks。常见收益是重复系统提示词、模板或共享文档上下文的请求可以降低 prefill 计算和 TTFT。缓存命中通常减少重复 prompt 处理，并可能提高同一显存可承载的请求数量。它不会自动让模型每个输出 token 的自回归计算消失。是否命中取决于 token 前缀、模型及相关缓存标识和 block 对齐等条件。[11]

缓存共享也要求正确隔离租户、模型版本和请求语义。公共前缀缓存不能被理解为“跨模型通用”或“任意近似文本复用”。

### 5.5 KV cache 的量化、offload 与远端缓存

KV cache 可用比 BF16/FP16 更低精度存储，也可以在满足条件时移到 CPU 内存、SSD 或远端 cache 层。低精度减少容量和带宽压力，但引入数值误差和 kernel 兼容性条件。Offload 扩大可管理容量，却会增加数据传输延迟。若数据搬运速度不足以覆盖 GPU 重算成本，offload 可能使请求变慢。

Mooncake 将 KV cache 作为跨 GPU、CPU、DRAM、SSD 与网络层调度资源，研究 cache 复用和 prefill/decode 资源解耦。vLLM 的 disaggregated prefill 功能通过 KV connector 在不同 vLLM 实例间传递状态，当前文档标注该功能仍在演进，部署前应以实际版本和 connector 支持情况为准。[14][15]

**KV offload 是分层缓存与按需回迁。** vLLM 的 offloading connector 将已完成的 GPU KV block 复制到更大但较慢的存储层，后续相同前缀命中时再提升回 GPU。普通 CPU tier 使用 pinned host memory 和异步 DMA；多层 tier 可以在 CPU 后再接存储层。offload 记录可复用的 KV，不会把正在每个 decode step 读取的活跃 KV 变成“零成本显存”。是否更快取决于命中率、块大小、传输吞吐和重新 prefill 的成本。[138]

| 层级 | 数据常驻位置 | 好处 | 主要代价或限制 |
|---|---|---|---|
| GPU 显存（如 GDDR6、HBM） | 活跃请求与近期热点块 | decode 可直接访问，带宽高 | 容量有限、单位成本高 |
| CPU DRAM | 被 GPU 淘汰但仍可能复用的块 | 容量通常大于显存，可经 PCIe/NVLink 搬运 | 回迁有总线和同步开销，pinned memory 会占用不可换页内存 |
| 本地 NVMe SSD | 更冷的历史前缀块 | 持久容量高、重启后可保留文件 | 随机 I/O、排队与回迁延迟高于 DRAM，需容量和写入寿命管理 |
| 远程存储/缓存 | 多实例共享的前缀或 KV 块 | 跨实例复用与弹性扩容 | 网络 RTT、带宽、租户隔离、版本一致性与缓存淘汰更复杂 |

vLLM v0.35.0 的 `OffloadingConnector` 有三条数据路径。双向存取时，在 `--kv-transfer-config` 里设置 `kv_connector="OffloadingConnector"`、`kv_role="kv_both"`，再用 `kv_connector_extra_config` 里的 `spec_name` 选择路径。使用文件层时，还需将可写的存储路径映射到 Docker 容器内的 `root_dir`，并确认该目录实际位于目标 SSD 上。[138]

| 目标 | `spec_name` | 数据路径和参数 |
|---|---|---|
| 在主机内存保留前缀 | `CPUOffloadingSpec` | GPU ↔ 锁页内存。`cpu_bytes_to_use` 是所有 worker 合计的字节数。16 GiB 对应 17,179,869,184 B |
| 在内存后增加文件层 | `TieringOffloadingSpec` | GPU ↔ CPU ↔ 文件。在 `secondary_tiers` 里设置 `type="fs"` 和 `root_dir`。读写线程数影响 I/O 并发，需给 CPU 中转留空间 |
| GPU 直接读写文件 | `FSOffloadingSpec` | GPU ↔ 文件。内置 `fs_backend="gds"` 需要 NVIDIA GPU、`libcufile` 和支持 GDS 的文件系统。应在容器内单独验证这条路径 |

该版本 `offload_prompt_only` 默认为 `true`，默认写出已完成的 prompt 块。`block_size` 以 token 为单位，需为 GPU 块大小的整数倍。使用直接文件层时，`fs_index_size` 限制内存索引条数，从索引淘汰条目后文件仍可留在磁盘上，磁盘配额与清理策略需单独管理。[138]

以 Qwen2.5-1.5B 的 BF16 KV 为例，原始 KV 约 28 KiB/token。若每个独立前缀有 32,768 个 token，理论上每条约 896 MiB，100 条约 87.5 GiB，1,000 条约 875 GiB，尚未包含索引、文件系统、对齐和副本开销。启用去重时按**唯一缓存块**估算。采用 FP8 存储可将原始张量减半。跨实例读取需核对模型、缓存格式和分片布局，跨 TP 规模共享还需检查 `canonical_layout` 的支持条件。[32][131][138]

**做 offload 的判断式**可以先看冷前缀重算与回迁成本：

```text
复用收益 ≈ 避免的 prefill 时间
           - 查找耗时
           - KV 回迁耗时
           - 排队与格式转换耗时
```

若短前缀重算只需几毫秒，SSD 查找和回迁可能更慢。适合 offload 的通常是足够长、重复率高且缓存键稳定的前缀。评测至少记录按 token 计算的 offload 命中率、CPU/SSD 读写吞吐、回迁时延、被淘汰块、TTFT、Goodput 与 SSD 写入量。请求中若含敏感提示，跨租户共享还需要按模型权重版本、模板、LoRA、租户与安全域隔离缓存键。[28][138]

| 类似名词 | 实际处理的数据 | 解决的问题 |
|---|---|---|
| KV offload | Prefill 后的注意力 K/V block | 让冷前缀可回迁，减少重复 prefill |
| 权重 offload | 模型层参数或参数分片 | 权重不能全驻 GPU 时分层执行，逐层搬运会影响 decode 时延 |
| CPU/GPU 虚拟内存或 Unified Memory | 页面或统一地址空间中的数据迁移 | 降低显式管理复杂度，不保证缺页或迁移没有性能代价 |
| NVMe checkpoint/offload | 训练状态或模型参数 | 训练恢复或扩展可用内存，和在线请求的 KV prefix cache 不同 |
| PagedAttention | GPU 上 KV block 的分配和映射 | 减少碎片、按需分配 GPU KV block，本身不代表数据落在 SSD |

训练阶段的 **ZeRO-Offload / ZeRO-Infinity** 则可以把优化器状态、梯度或参数分片卸载到 CPU/NVMe，以牺牲传输和计算调度开销换取 GPU 容量。它是训练运行时的状态分片/搬运机制，不是服务时按前缀读取 KV 的 connector。[142]

### 5.6 KV 回迁的盈亏平衡点

**先看搬运发生的频率。** vLLM 的上述路径在命中历史前缀时搬回可复用块，重点测 TTFT。Transformers 的 `cache_implementation="offloaded"` 会在同一请求的前向计算中逐层预取下一层 KV，并把算完的层送回 CPU。后者可以降低活跃 KV 的显存峰值，每生成一个 token 都要考虑往返流量，重点测 TPOT。两套机制的参数分别属于各自的引擎。[138][143]

**容量与回读算例。** 用 32,768 个 token 作为容量单位，每份 BF16 KV 为 896 MiB，即 0.875 GiB。16 GiB 主机缓存理论可放 `floor(16 / 0.875) = 18` 份，1 TB 十进制 SSD 约为 931.32 GiB，理论可放 1,064 份。若 CPU 与 SSD 都存了同一份，只计一次唯一前缀。真实生成还要给新增输出留上下文空间。[131][138]

假设 GPU 已淘汰整段前缀，需要回读全部 896 MiB。下面的带宽是演算输入，实际应测相同块大小、队列深度与并发下的有效吞吐。

| 回读路径 | 假设有效带宽 | 仅数据传输时间 |
|---|---:|---:|
| 主机内存 → GPU | 20 GiB/s | `0.875 / 20 ≈ 44 ms` |
| SSD → 主机内存 | 3 GiB/s | `0.875 / 3 ≈ 292 ms` |
| SSD → 主机内存 → GPU，全程串行 | 分别为 3、20 GiB/s | 两段相加约 335 ms，按未舍入值计算 |
| 同一条两段路径，充分流水化 | 慢段为 3 GiB/s | 理想下界约 292 ms，另计流水线填充和排空 |

假设重新 prefill 同一段需 200 ms，查找和排队合计 10 ms。回迁要占优，端到端有效带宽需高于 `0.875 / (0.200 − 0.010) ≈ 4.61 GiB/s`。在此假设下，CPU 命中能节省约 146 ms，SSD 命中反而更慢。若 GPU 已保留前一半，只对缺失部分重新测 prefill 时间和传输量，注意力计算量会随历史长度改变。

**如何验证收益。** 固定模板、输入 token、输出长度和到达率，分组测冷启动后的首次请求、GPU 热命中、GPU 淘汰后 CPU 命中、CPU 淘汰后 SSD 命中。通过各层实际读写字节和命中 token 确认请求路径，排除操作系统页缓存命中的干扰。比较各组 P50/P95 TTFT、TPOT 与整组 Goodput，并记录后台写入对未命中请求的影响。若每天写出 1,000 份完整且不同的前缀，逻辑写入量约 875 GiB/天，可用磁盘计数器核对实际写入量。[36][138]

## 6. 量化与精度

### 6.1 先区分被量化的对象

| 方式 | 被压缩的内容 | 常见记法 | 主要效果 |
|---|---|---|---|
| 权重量化 | 模型 weights | W4A16、W8A16 | 降低权重内存和显存带宽需求 |
| 权重与激活量化 | weights 与 activations | W8A8、FP8 W8A8 | 降低权重和中间计算数据量，依赖硬件矩阵指令 |
| KV cache 量化 | attention keys/values | FP8 KV、INT8 KV 等 | 降低长上下文或高并发时 KV 的容量与流量 |
| 混合精度 | 不同层、张量或运算采用不同格式 | 混合 INT4/INT8/FP16 等 | 在质量和效率之间做更细的分配 |

`W4A16` 表示 4-bit 权重和 16-bit activation。不同发布者对量化方法、分组大小、scale、zero point、未量化层和文件格式的处理不同，因此同为“4-bit”的模型体积、精度和速度都可能不同。

### 6.2 FP、BF 与整数格式

“FP16 / BF16 / FP8”说的是浮点表示，“INT8 / INT4”说的是整数表示。位数相同不代表数值范围相同。浮点格式用指数与尾数表示数值，整数权重通常还要按 tensor、channel、group 或 token 配置 scale，有时还加 zero point。实际占用要把这些元数据和未量化层一起计入。[139][140]

| 格式 | 每元素位数 | 直观特征 | LLM 中常见用途 |
|---|---:|---|---|
| FP32 | 32 bit / 4 B | 动态范围和精度较高，存储、计算开销大 | 优化器状态、部分累积与数值敏感计算 |
| FP16 | 16 bit / 2 B | 半精度浮点，指数范围比 BF16 小，尾数精度较高 | 模型权重、激活、KV cache 与训练计算 |
| BF16 | 16 bit / 2 B | 与 FP32 相同位数的指数、较短尾数，范围大而精细分辨率低 | Transformer 混合精度训练、权重、KV cache |
| FP8 E4M3 | 8 bit / 1 B | 4 个指数位、3 个尾数位，有限范围内精度较好 | 部分 GPU 上的权重/激活矩阵计算与量化权重 |
| FP8 E5M2 | 8 bit / 1 B | 5 个指数位、2 个尾数位，范围较大、精度较低 | 动态范围更大的梯度或中间量表示，依赖训练栈 |
| FP4 E2M1 / NVFP4 | 4 bit / 0.5 B 理论值 | 极低精度浮点，通常依赖分块 scale；NVFP4 是 NVIDIA 特定 recipe | 新一代硬件上的研究/推理或训练路径，需特定 GPU、库和 kernel |
| INT8 | 8 bit / 1 B | 定点整数范围有限，需 scale，常用对称或非对称量化 | W8A8、权重量化或 KV cache |
| INT4 | 4 bit / 0.5 B 理论值 | 有符号整数通常取 −8 到 7，常按 group 存 scale | AWQ/GPTQ W4A16 |
| NF4 | 4 bit / 0.5 B 理论值 | 用 16 个非均匀码点表示归一化后的权重，按近似正态分布设计 | QLoRA 冻结基座，反量化后可用 BF16 计算 [130][141] |
| INT2 / 低于 4 bit | 2 bit / 0.25 B 理论值 | 极端压缩，打包、反量化和误差控制复杂 | 研究型低比特权重或 KV cache |

**BF16 与 FP16 的对比**。二者内存相同。BF16 的指数范围接近 FP32，因此大范围激活溢出的风险较低；FP16 的尾数更长，单位范围内可表示更细的数值。硬件对两者的吞吐也可能不同。若训练出现 NaN/Inf，应检查损失缩放、归一化、累积精度和模型算子支持，而不是只看格式名称。[139]

**FP8 仍是浮点，不等同于 INT8。** E4M3、E5M2 有不同的指数/尾数配置。使用 FP8 通常还需缩放因子、校准或动态 scaling，并依赖 GPU 指令和 runtime kernel。**INT8** 则常用 `x ≈ scale × (q - zero_point)` 将浮点映射到整数，scale 的粒度会影响精度和元数据量。[139][140]

**FP4 也不等同于 INT4。** FP4 使用极少指数和尾数位表达浮点数，NVFP4 等 recipe 用块级 scale 减少动态范围压力。INT4 则把数值映射至离散整数，再用 scale/zero point 还原近似值。两者即使每元素都是 4 bit，也需要不同的量化、kernel 和检查点格式。不能因为有 4-bit 权重文件，就推断任意 4-bit 浮点或整数模型都能在同一 GPU 上加速。[140][141]

**INT4/INT8 的“位宽”不是完整算法规格。** 要同时记录权重/激活位宽（W/A）、对称性、分组大小、scale 粒度、校准集、是否量化 embedding/lm_head、KV 是否单独量化、计算时的累积精度，以及权重文件格式。一个常见组合是 W4A16：仅将权重量化，乘法时 activation 仍用 16-bit；W8A8 同时处理权重和激活，需要对应的快速矩阵 kernel。[23][141]

### 6.3 训练后量化与量化感知训练

- **GPTQ** 使用近似二阶信息进行训练后逐层权重量化，目标是在低 bit 下限制模型输出误差。[20]
- **AWQ** 使用 activation-aware 思路保护对激活更重要的权重通道，再进行权重量化。[21]
- **SmoothQuant** 将 activation 中的量化难点迁移到 weights，以支持 W8A8 的训练后量化。[22]
- **量化感知训练（QAT）** 在训练或微调时模拟量化误差，让参数适应目标数值格式。前三项属于训练后量化（PTQ）的典型方法，可从已有权重出发，用代表性输入估计统计量。QAT 还需执行反向传播与参数更新。[144]

vLLM 的量化格式支持随版本和硬件变化，官方文档列出 AWQ、GPTQ、FP8、INT8、INT4、compressed-tensors 等不同格式与支持方式。支持格式并不代表每张 GPU 都走相同的快速 kernel。[23]

### 6.4 量化对性能的条件性影响

权重量化通常先改善**能否装入显存**。在小 batch、decode 受权重带宽限制时，更小权重可能减少读取字节数。若低比特反量化 kernel 效率不佳、并发较高使计算成为瓶颈，或运行时需要额外转换，吞吐未必按 bit 数成比例提升。模型质量也需要在目标任务上实测，特别是指令遵循、工具参数格式、代码和推理任务。

容量估算可先用下面的粗略下界，再为 scale、元数据、未量化模块和运行时预留额外空间：

```text
weight bytes ≈ 参数量 × bits_per_weight / 8
```

最终以模型仓库实际文件、vLLM 启动后的显存使用和 KV cache token 数为准。

### 6.5 量化对象的组合与部署读数

不要把“4-bit 模型”当作端到端配置。可能的组合包括 FP16/BF16 权重 + BF16 KV、INT4 权重 + FP16 activation + FP8 KV，或 FP8 W8A8 + FP8 KV。每项由不同 kernel、架构与误差预算控制，模型文件的权重量化不会自动压缩 KV cache。[23][141]

| 名称 | 权重 | 激活 / GEMM | KV cache | 典型优化目标 |
|---|---|---|---|---|
| BF16 baseline | BF16 | BF16 | BF16 | 作为质量与速度对照基线 |
| W8A16 | INT8 权重 | BF16/FP16 | 保持原配置 | 降低权重常驻和内存读取量 |
| W4A16 | INT4 权重 | BF16/FP16 | 保持原配置 | 进一步降低模型权重显存 |
| W8A8 / FP8 W8A8 | 8-bit 权重 | 8-bit 激活或按 kernel 混合计算 | 保持原配置 | 减少 GEMM 数据量并使用硬件低精度矩阵指令 |
| W4A16 + FP8 KV | INT4 权重 | BF16/FP16 | FP8 | 分别压低权重和长上下文缓存 |
| NVFP4 | NVFP4 浮点权重 | 按引擎进行混合精度计算 | 单独设置，不自动变为 FP4 | 面向支持该格式的特定 GPU 和软件栈 |

任何一种组合都要同时报告**模型质量、实际权重文件大小、加载显存、KV 容量、TTFT、TPOT、吞吐与峰值显存**。短 prompt 的平均 tokens/s 不足以说明长上下文配置是否可用。

### 6.6 手算 INT4、INT8 的误差和实际位宽

**从一个权重看量化误差。** 设分组的最大绝对值为 1.4，采用对称量化，令零点 `z = 0`。为便于手算，分别使用对称子集 `[-7, 7]` 和 `[-127, 127]`。一般仿射量化先算 `q = clip(round(x / s) + z, qmin, qmax)`，再按 `x̂ = s × (q − z)` 还原。实际格式还需核对整数范围、分组维度和舍入规则。[144][145]

| 原始权重 `x = 0.53` | 步长 `s` | 整数 `q` | 还原值 `x̂` | 绝对误差 |
|---|---:|---:|---:|---:|
| 对称 INT4 | `1.4 / 7 = 0.2` | 3 | 0.60000 | 0.07000 |
| 对称 INT8 | `1.4 / 127 ≈ 0.01102` | 48 | 0.52913 | 0.00087 |

若同组出现绝对值为 14 的离群点，INT4 步长增至 2，0.53 会被舍入到 0。缩小分组可限制离群点影响的范围，裁剪离群点则会引入饱和误差。静态量化用校准集预估范围，需覆盖部署时的中文对话、长文、代码和工具 JSON。动态激活量化在运行时按张量或 token 等粒度估计范围，额外开销取决于算子融合。[21][22][144]

**算上每组的 scale。** 设每组有 `G` 个权重，打包完整，每组另存一个 FP16 scale，零点固定为 0。平均每权重位数 `bpw = 4 + 16/G`。若还要显式存一个 4 bit 零点，再加 `4/G`。分组不足时按实际张量各行的分组数和对齐规则计费。[144]

| 假设分组大小 G | 每组打包权重 + scale | 平均 bpw | 相对 16 bit 的理想压缩倍数 |
|---:|---:|---:|---:|
| 32 | 16 + 2 B | 4.500 | 3.56 倍 |
| 64 | 32 + 2 B | 4.250 | 3.76 倍 |
| 128 | 64 + 2 B | 4.125 | 3.88 倍 |

该表演算存储开销，具体可用分组由后端决定。§16.2 将这个公式用于完整 Qwen 模型，进一步计入保留 BF16 的词表和归一化参数。

**本机选型。** RTX A4000 属于 Ampere。vLLM v0.35.0 的兼容表列出 AWQ、GPTQ 和 llm-compressor INT8 W8A8 支持 Ampere，llm-compressor FP8 W8A8 的原生支持从 Ada 开始。读取启动日志时检查实际 linear backend 和激活 dtype，该版本在部分情况下会把 W8A8 回退到 W8A16。KV 的存储格式由 `--kv-cache-dtype` 和 attention backend 另行决定。[33][146]

在同一评测集上先测 BF16，再只换权重格式，最后固定权重单独改变 KV 精度。记录长文检索正确率、工具名与参数完全匹配率、峰值显存和 P95 TTFT。若低比特组工具调用成功率下降，先核对模板和解析器版本，再比较量化误差。

## 7. 注意力 kernel、GEMM 与执行图

推理引擎由调度器调用模型执行代码，再由 kernel 执行矩阵乘、attention、归一化、采样、MoE 路由等运算。优化是否生效，取决于模型结构、GPU 计算能力、CUDA/驱动、数据 dtype、张量形状和 kernel backend。

**GEMM** 指通用矩阵乘法，模型的大部分线性层都依赖它。**融合 kernel** 会把若干相邻操作合并，减少 kernel launch 和中间张量读写。**CUDA Graph** 可捕获固定或可兼容的 GPU 操作图，降低重复执行时 CPU launch 开销，但动态图形状、内存地址和算子支持会影响捕获范围。`torch.compile`、Triton、CUTLASS 及针对特定 GPU 的 backend 解决层次不完全相同。

FlashAttention/FlashInfer 等属于注意力实现或算子 backend 的范畴。它们可能针对 prefill、decode、paged cache 或特定模型结构提供不同 kernel。更换 attention backend 后，建议比较正确性、首 token 延迟、TPOT、整体吞吐和显存占用，而非只比较单一 microbenchmark。

## 8. 推测解码与多 token 预测

自回归 decode 必须逐 token 依赖前一个输出。**Speculative decoding** 让较轻的 draft model 或其他预测机制先提出若干候选 token，再由目标模型并行验证候选。验证通过的 token 可一次接受多个，在保持目标分布等价条件的经典方案中减少目标模型串行 decode 轮数。收益取决于草稿接受率、验证批次开销、内存带宽和任务文本的可预测性。[24]

推测解码有额外模型或候选状态成本，不会对所有模型和工作负载带来加速。评估要同时测平均输出速度、质量/采样分布要求和额外显存占用。vLLM 的具体实现方式和可用 draft 方法随版本演进。[24]

## 9. 多 GPU 与集群并行

| 并行方式 | 切分维度 | 常见用途 | 主要代价 |
|---|---|---|---|
| Data Parallelism（DP） | 复制完整模型，分配不同请求 | 增加副本数量和请求吞吐 | 每副本需要一份模型显存 |
| Tensor Parallelism（TP） | 将单层矩阵运算切到多卡 | 单卡装不下权重，或单请求需要更多计算资源 | 层间需要频繁通信，对互连带宽敏感 |
| Pipeline Parallelism（PP） | 不同层放在不同 GPU/stage | 跨节点或模型层数较大时分层放置 | stage 间传 activation，调度不佳时有 pipeline bubble |
| Expert Parallelism（EP） | MoE expert 分配到不同 GPU | 分摊专家权重和专家计算 | token dispatch/combine 的 all-to-all 通信 |
| Context Parallelism（CP） | 长序列或 KV context 分片 | 长上下文 prefill/decode 和 KV 容量 | 需要 attention/KV 通信和模型支持 |

TP/PP 主要把一个模型副本拆到多个 GPU 上，DP 则复制模型并分担请求。MoE 可以对 attention 和 expert 层采用不同并行方式。Megatron-LM 研究了组合 TP、PP、DP 扩展模型规模和训练吞吐。vLLM 官方部署建议也按模型能否装入单卡、单节点或多节点选择相应切分方式，并强调观察启动日志中的 KV cache 总 token 数和并发估算。[6][25]

跨卡通信拓扑非常关键。单节点 NVLink/NVSwitch、PCIe 和跨节点 RDMA 的通信带宽和延迟不同。TP 每层通信较频繁，通信链路慢时可能抵消分片带来的算力收益。PP 通信频率较低，但会引入 stage 调度和气泡。多卡并非自动意味着单请求更快。

### 9.1 MoE Expert Parallelism 的 token 路径

EP（Expert Parallelism）把不同 expert 分配给不同 GPU/rank。一个 MoE 层通常执行以下过程：

```text
hidden states
  → router 选择 expert 与 gate 权重
  → token 按目的 expert 分桶并 dispatch（跨 rank 时 all-to-all）
  → 各 rank 执行本地 expert FFN
  → 按源 token 顺序 combine，并聚合选中 expert 输出
  → 后续 Transformer 层
```

All-to-all 通常分为 dispatch 和 combine 两段，实际 backend 会把打包、collective、解包和计算进行融合或重叠。EP 的作用是分布专家参数和专家计算，attention/embedding 等非 expert 参数仍要通过其他并行方式处理。Hybrid EP+TP、EP+DP 或 EP+PP 的具体切分由框架和模型实现决定，不能只按 GPU 数量相乘推算显存或吞吐。[147][151]

**EP 的并行粒度和拓扑。** 若有 `E` 个 routed experts 分到 `P` 个 EP rank，简单均匀放置时每 rank 平均持有约 `E/P` 个 expert。真实放置还需考虑 expert size、shared expert、TP 切分和负载。优先让高频 expert 交换留在高速节点内互连域，跨节点流量受限时尤其要测 all-to-all。增大 EP degree 能降低单 rank expert 权重和计算量，却增加 token 经过网络的机会，故要比较每层通信时延、expert GEMM 利用率和端到端 tokens/s。[147][151]

**MoE 通信的性能观测。** 至少对齐同一模型、prompt/output 长度和并发，分别记录 token dispatch/combine 的 P50/P95 时间、collective bytes、EP rank 间 token 数差异、最慢 expert 的计算时长、expert GEMM 利用率和端到端 TPOT。平均 all-to-all 时间低但单个 rank 因热点 expert 落后，依然会被最慢 rank 的同步等待拖住。启动和压测日志中应记录实际并行组、expert 放置、通信 backend 与是否启用负载均衡。[150][151][152]

## 10. Prefill / Decode 分离（PD disaggregation）

PD 分离把 prefill 和 decode 放到不同的 GPU 池或服务实例。研究动机是 prefill 更偏计算密集，decode 更偏内存/带宽密集，两者共享 GPU 时会相互干扰。独立资源池可以分别设置硬件、并行策略和容量，并在两阶段间传输 KV cache。[14][16][17]

### PD 分离需要回答的问题

1. Prefill 与 decode 的请求比例和时延目标分别是什么。
2. KV cache 的大小与传输耗时会不会抵消解耦收益。
3. 两端模型权重如何加载，版本和 tokenizer/template 如何保持兼容。
4. KV transfer 使用何种网络、GPU-direct/RDMA/connector，是否会形成新的瓶颈。
5. 调度器如何路由、重试和处理 transfer 失败。
6. 单个阶段扩容时，另一阶段是否成为排队瓶颈。

DistServe 从 SLO goodput 角度联合优化阶段资源与并行策略。Splitwise 关注阶段特征与异构资源匹配。PD 分离适合有规模、负载和多 GPU 池的在线服务，不是小型单卡部署的默认优化手段。vLLM 当前文档将 disaggregated prefill 描述为基于 KV connector 的多实例功能，并说明相关实现仍在演进。[14][16][17]

## 11. 推理引擎、API 与工具调用

### 11.1 推理引擎负责什么

推理引擎一般承担模型加载、Tokenizer/template 处理、请求排队、连续批处理、KV cache 生命周期、GPU 执行、采样、流式返回和 API 暴露。vLLM 提供 OpenAI-compatible HTTP API、Paged KV cache、连续批处理、量化及多种并行能力。API 兼容方便客户端复用，但模型行为、可选参数、工具 parser 和模板支持仍需按服务端实现核实。[10][23][27]

### 11.2 Tool calling 是协议闭环

一次工具调用至少包含以下环节：

1. 客户端把工具名称和参数 schema 随请求发送。
2. Chat template 将工具定义转换成该模型训练时使用的表示。
3. 模型生成符合协议的 tool call。
4. 服务端 parser 把模型输出解释成结构化调用。
5. 应用/harness 检查调用权限并执行真实工具。
6. 工具结果以 `tool` 消息加入对话，再发给模型生成最终答复。

只启用服务端 parser 不会凭空给模型增加工具规划能力。模型需要学会相应协议，模板和 parser 要与该模型输出格式一致，应用还要实现工具执行和循环。vLLM 文档对自动工具选择要求启用相应模式和 parser，并说明 chat template 负责工具消息的序列化。Qwen2.5 文档列出的工具格式使用 Hermes parser。模型输出符合协议，也不等于工具已经由模型服务器执行。[2][26][27]

这一分层有助于定位“客户端没有收到 tool_calls”“返回了格式错误的参数”或“模型只说要调用工具却没有真正执行”等问题。先检查 raw model output 和渲染后的 prompt，再分别检查 parser、API response 和应用层执行闭环。

### 11.3 结构化输出

JSON schema、grammar 或 regex 约束可把输出限制在语法范围内，降低 JSON 格式错误。约束解码仍无法保证字段语义正确、工具调用安全或内容事实准确。Schema 的严格支持、grammar backend 和多模态支持取决于服务端版本。[31]

### 11.4 生成控制参数

自回归模型每一步先产生词表 logits，再经温度缩放、惩罚项和候选过滤得到下一个 token 的分布。参数会相互作用，不能把“调高某项”简单等同于“提升质量”。先固定模型、prompt、模板和评测集，一次改变少数参数，记录任务质量、格式通过率、延迟和输出 token 数。[71][72]

| 参数 | 控制对象与作用 | 常见风险与注意点 |
|---|---|---|
| `temperature` | 对 logits 做温度缩放。低温让分布更尖锐，高温让分布更平坦 | 高温会增加多样性，也可能增加跑题和格式错误。`temperature=0` 常用于贪心或近似确定输出，但服务端实现及并发执行仍可能影响复现 |
| `top_k` | 每一步仅保留概率最高的 k 个 token，属于固定数量截断 | k 太小会压缩表达空间。部分 API 不暴露此参数，vLLM 等引擎的取值约定也需按版本核实 |
| `top_p` | nucleus sampling，保留累计概率达到 p 的最小候选集合，候选数随分布变化 | 与 temperature 同时大幅调整时较难定位效果来源。部分提供商建议二者选一作为主要随机性控制量 |
| `min_p` | 以当前最高概率 token 为基准，过滤相对概率低于阈值的 token | 与 top-p 不同，它按相对概率筛除尾部候选。API 支持范围和默认值依服务而异 |
| `typical_p` | 按 token 信息量与整体熵的典型程度筛选候选 | 支持和实现并不统一，跨服务迁移时不能假设语义完全一致 |
| `repetition_penalty` | 对 prompt 或生成内容中出现过的 token 施加重复惩罚，具体范围取决于实现 | 过高可能损害专有名词、代码、引用和必要术语复现 |
| `presence_penalty` | 按 token 是否已经出现施加惩罚，正值倾向引入新 token/话题 | 过高会让回答偏离问题或减少有意重复 |
| `frequency_penalty` | 按 token 在已生成文本中出现的次数施加惩罚 | 可能压制列表、术语或代码中的必要重复。不同 API 的公式与取值范围需查各自文档 |
| `seed` | 初始化随机采样状态，帮助复现实验 | 只能在相同模型版本、服务实现和请求条件下提高可复现性，不能保证跨硬件、版本或并发调度完全相同 |
| `max_tokens` / `max_completion_tokens` | 限制生成上限，字段名称随 API 变化 | 太小会截断正文、JSON 或工具参数。还要确认该上限是否计入推理 token |
| `stop` / `stop_sequences` | 遇到一个指定字符串后结束生成 | 停止串可能出现在正常正文中而造成截断，且服务端通常不返回停止串本身 |
| `n` / `candidate_count` | 为一个输入生成多个候选 | 计算、显存和费用通常随候选增加。候选数不是 beam 数，也不代表服务端会替调用方挑出最佳答案 |
| `logprobs` / `top_logprobs` | 返回已选 token 或候选 token 的对数概率，支持置信度分析、调试和打分 | 不是校准后的事实置信度。模型与 API 对 token 数、上限和可用场景有差异 |
| `logit_bias` | 按 tokenizer token ID 调整指定 token 的 logits | tokenizer 或 token ID 对错会导致误控，偏置也可能破坏语法或生成质量 |
| `do_sample` | Transformers 等框架中的开关，控制是否按分布采样 | `False` 通常走贪心或与 beam 参数组合，不能与 temperature/top-p 的行为割裂理解 |
| `num_beams` / `use_beam_search` | 每一步保留若干条高分候选路径进行搜索 | beams 越多计算越重。vLLM 等服务引擎是否支持，以及 OpenAI-compatible API 如何传参，取决于具体版本 |
| `length_penalty` | 束搜索中调整候选序列长度对评分的影响 | 不同库公式可能不同，主要对 beam search 有意义 |
| `early_stopping` | 束搜索中控制何时认为已找到足够候选并停止扩展 | 布尔值或字符串枚举的解释因框架而异 |

OpenAI、Anthropic、Gemini、DeepSeek 与 vLLM 暴露的参数并不构成完全相同的通用 API。比如 Google 的生成配置包含 `topK`、`topP`、`candidateCount` 等字段；vLLM 的 SamplingParams 还覆盖 `min_p`、beam search 和多种 logits 控制。迁移客户端时应检查字段映射、默认值、范围限制及不支持字段是报错还是被忽略。[71][72][73][74][75]

### 11.5 解码策略与束搜索

| 策略 | 每步如何选 token | 常见适用场景 |
|---|---|---|
| 贪心解码（greedy） | 选择当前概率最高的 token | 可重复的抽取、简单格式任务；局部最高概率不保证全局最佳文本 |
| 随机采样（sampling） | 按处理后的概率分布随机抽取 | 对话、开放式问答、创意生成 |
| Top-k / top-p / min-p 采样 | 先截断候选，再按概率采样 | 控制生成多样性和低概率尾部风险 |
| 束搜索（beam search） | 同时扩展并保留多个累计分数较高的序列 | 翻译、摘要等可用序列分数比较候选的任务，或需搜索候选的生成 |
| 对比搜索（contrastive search） | 在概率分数之外加入退化/重复惩罚 | 研究和特定文本生成实现，需确认模型与框架支持 |
| 推测解码（speculative decoding） | 草稿模型先提议多个 token，目标模型并行验证 | 在目标模型验证成本允许且草稿匹配度较好时降低 decode 延迟 |

束搜索中的 `num_beams`、`length_penalty`、`early_stopping` 是一组相关设置。它通过保留多条路径提高搜索覆盖，但大 beam 会增加计算，且并不天然比采样更适合开放式聊天。它与推测解码解决的问题不同，后者以目标模型验证草稿 token 的方式加速执行，不是多路径文本搜索。[72][75]

### 11.6 按任务设置参数的起点

下列区间是离线调优的实验起点，不是跨模型保证值。模型训练方式、思考模式、服务端默认值和任务评分标准都可能改变合适设置。

| 任务 | 可作为起点的设置 | 应观察的结果 |
|---|---|---|
| JSON / schema 输出 | `temperature` 取 0–0.2，关闭不必要的随机采样，启用服务支持的 JSON Schema 或 grammar 约束，按 schema 留足输出预算 | JSON 可解析率、schema 校验通过率、字段语义正确率 |
| 工具调用 | 低温或服务默认的稳定设置，明确 `tool_choice`，为工具参数使用 schema；为执行器设超时、权限、重试与步数上限 | 工具选择正确率、参数有效率、首调成功率、任务完成率 |
| RAG 问答 | 低至中低温作为起点，约束回答依据并保留引用字段 | 检索 Recall@k、忠实度、引用正确性、端到端延迟 |
| 普通对话 | 以中等温度和默认/接近默认的 top-p 开始 | 人工偏好、事实错误率、重复率、长度和延迟 |
| 创意写作 | 较高温度或 top-p，逐步调一项采样参数 | 多样性、连贯性、重复率和用户偏好 |
| 代码生成 | 低温起步，明确语言、依赖和输出格式 | 编译/测试通过率、修复轮数、生成成本 |
| 束搜索任务 | 仅在运行时支持时设置 beams，并联调长度惩罚和停止条件 | 任务指标、长度偏差、计算成本和延迟 |

Agent 的 `max_steps`、工具超时、重试上限和终止条件属于编排/执行器配置，不是模型采样参数，但它们决定整条任务链是否可控。约束解码可以保证输出满足语法或 schema 的可表达约束，仍需应用验证业务规则、授权和工具副作用。[31][46][47]

### 11.7 推理输出的后处理

“后处理”在训练语料处理和在线推理中指不同环节。这里的**推理输出后处理**发生在模型生成之后，通常包括 token 解码、停止串截断、tool-call/JSON 解析、schema 与业务规则校验、内容策略检查、引用核验、渲染，以及必要的脱敏。模型权重在这个阶段没有被更新。[26][31][46]

| 输出类型 | 常见后处理步骤 | 建议的失败处理 |
|---|---|---|
| 普通文本 | 按模型协议解码，移除协议规定的结束标记，保留原始生成用于调试 | 不要用宽泛的字符串替换清理正文，以免误删代码、引用或专有名词 |
| JSON / 结构化数据 | 解析 JSON，再验证 schema、字段类型、枚举和业务约束 | 解析失败时返回明确错误或受控重试，不能把无效内容当有效对象继续执行 |
| 工具调用 | 解析工具名和参数，校验权限、参数范围与调用状态，再交给应用执行 | 模型输出只是调用请求。执行器应独立完成授权、超时、幂等和审计 |
| RAG 答案 | 检查引用标识是否存在、引用内容是否支持结论，并按产品规则显示来源 | 引用缺失或无法验证时，可要求模型补答或标记为待核验 |
| 面向用户的响应 | 按应用策略执行安全审查、PII 处理和输出格式化 | 记录拦截原因与版本，避免将策略过滤误记为模型原始输出 |

应分别记录模型原始输出、解析/校验结果和最终返回内容，并衡量 parser error rate、schema pass rate、工具参数拒绝率、引用正确率及安全拦截率。这样能分辨生成错误与应用处理错误。[28][31][46]

## 12. RAG、Embedding、Reranker 与 Agent

**RAG** 在生成前检索外部材料，把检索内容放入 prompt，让模型据此回答。它通常包括文档解析、分块、embedding、索引、召回、可选 reranker、上下文拼装和答案生成。RAG 可降低知识更新必须重训模型的需求，但效果取决于检索覆盖、切片策略、排序、上下文长度和答案引用设计。原始 RAG 论文把参数化模型记忆与外部非参数化检索记忆结合起来。[30]

Embedding 模型把文本编码成向量以便语义检索。Reranker 对候选 query-document 对重新打分，可改善排序，增加一次模型调用和延迟。向量数据库只是检索系统的一种实现，全文检索、混合检索和图结构也可能参与。

Agent 是应用层循环，将 LLM 决策、工具执行、观测结果和下一轮模型请求组合起来。模型、推理引擎、工具 parser 和 harness 是不同层。工具权限、参数校验、超时、重试、幂等和审计应由应用系统负责，不能把模型文本当作已验证的系统命令。

### 12.1 上下文工程与记忆

**上下文窗口（context window）**是模型一次调用可接收和生成的 token 总预算；**最大上下文长度**是具体模型/运行时支持的上限。可用预算还要扣除序列化后的 system/developer/user 消息、chat template 特殊 token、工具 schema、多模态 token 和预留输出 token。模型卡上的架构上限不保证服务能以同样长度和并发运行，KV cache、GPU 余量和服务端限制都会制约实际可用长度。[2][32][33]

本项目 Compose 当前把 `--max-model-len` 设为 **32,768 token**，这是服务启动配置，不是经当前在线服务核实的实测最大值。此前的部署工作流写有 4,096 token，与 Compose 不一致；部署前应以实际使用的 `compose.yaml`、启动日志和 `/v1/models` 响应核准，避免照抄过期步骤。[33]

**上下文利用率**在文档中应注明具体口径。对一次调用，可报告 `(输入 token + 输出 token) / 运行时允许的总 token 数`；对应用的上下文预算，可报告“已装入的输入 token / 预留给输入的 token 预算”。两者分别刻画模型服务使用量和上下文构造效率，不能混称为检索质量。应用应按目标模型 tokenizer 计数，并给工具结果和输出留出空间。[54]

上下文工程决定哪些信息进入当前请求。常见方法包括保留近期对话、淘汰重复或过时消息、将旧轮次压缩成摘要、抽取需长期保存的事实、只检索相关文档，以及按重要性/新近性/来源去重后排序。LangGraph 将线程内短期状态与跨线程长期存储分开，持久化状态不代表每次都把所有记忆发给模型。[35][57] 长上下文可能增加成本、prefill 延迟和 KV 占用，且模型对关键信息的位置敏感，Liu 等人的实验观察到部分任务中间位置的信息利用较差（“Lost in the Middle”）。[34][55]

若产品声明 **有效上下文长度（effective context length）**，应给出任务、准确率/召回质量阈值和评测数据。它表示在该任务质量仍达标的输入长度，不是模型配置的最大 token 数。历史压缩也应测事实保留率、摘要错误率与任务成功率，避免只看输入缩短比例。

### 12.2 缓存命中率与上下文利用指标

**Prefix cache 命中率**必须连同分子、分母和统计粒度一起报告。vLLM v0.35.0 的 `vllm:prefix_cache_hits` 和 `vllm:prefix_cache_queries` 均按 token 数计，可用 `hits / queries` 估算 token 级前缀缓存命中比例，不能解释成“有多少请求命中过”。每个请求可能只有前缀的一部分命中；若要统计请求级命中率，需另行统计至少复用了一个 token 的请求数。还应查看 `vllm:prompt_tokens_cached`、实际 prefill token 数、KV cache 占用和命中/未命中分组的 TTFT。监控名称、标签与计算口径需以实际服务版本的 `/metrics` 为准。[36]

| 指标 | 建议定义 | 解读 |
|---|---|---|
| Token cache hit ratio | `vllm:prefix_cache_hits / vllm:prefix_cache_queries` | vLLM 计数器以 token 数为单位，不是命中请求比例 |
| Cached-prompt ratio | `vllm:prompt_tokens_cached / (prompt_tokens_cached + prompt_tokens)` | 表示本地与外部缓存复用 token 在总 prompt token 中的份额 |
| Prefix reuse ratio | 复用输入 token 数 / 输入 token 总数 | 反映整个请求中的复用份额 |
| Request hit rate | 至少有一个缓存 token 的请求数 / 可缓存请求总数 | 需应用侧按请求记录，不能直接从 token counter 推出 |
| Cache occupancy | `vllm:kv_cache_usage_perc` | 观察 KV cache 使用水位，单独记录淘汰事件时须确认版本提供相应指标 |
| TTFT delta | 可比命中组与未命中组的 TTFT 差 | 用来验证真实延迟收益，需控制 prompt 长度和排队 |
| Context budget utilization | 已用输入 token / 预留输入预算 | 反映上下文构造是否挤占输出空间 |

Cache 命中依赖相同模型与兼容配置、精确 token 前缀、稳定的模板/消息顺序以及缓存生命周期等条件。将动态内容插入 system prompt 中间会破坏后续共享前缀。vLLM 的 prefix caching 和其他服务商的 prompt caching 机制及统计口径并不必然相同。[11][56][58] 命中统计应按模型版本和关键租户/路由维度切分；不要把缓存命中直接解释为答案质量或端到端成本收益。

### 12.3 RAG 与 Agent 的评测闭环

RAG 应分别评估检索、上下文和生成，不以“答案看起来正确”替代分层诊断。检索常用 **Recall@k**、**Precision@k**、MRR 和 nDCG；上下文/答案评测可用 context precision、context recall、faithfulness、answer relevancy，并对引用覆盖和引用正确性做任务集核验。另记录 embedding、检索、reranker 和生成各阶段延迟与失败率。自动指标适合回归和定位，关键业务仍需人工标注样本校准。[37][38]

Agent 的任务成功率之外，还应记录工具选择正确率、参数/schema 有效率、工具执行成功率、首调成功率、每任务步数、重试次数、超时率、人工接管率、P50/P95/P99 端到端延迟及每个成功任务成本。固定数据集、工具 stub 和确定性环境有助于回归；生产 trace 则用于发现真实分布问题。LangSmith、Phoenix 等可观测性项目提供 trace 与评测工作流，业务侧仍需定义成功标准。[39][40]

### 12.4 ReAct 与 Agent 编排框架

**ReAct** 是 Reasoning 与 Acting 交替的 agent 模式：模型根据当前上下文选择动作，执行器调用工具并返回 observation，模型再根据观测继续，直到结束或交还控制。原始论文研究这种交替提示方式如何结合推理与环境交互。实际实现应设最大迭代次数、超时、重试和停止条件，并校验工具权限。[46][47] 论文中的 `Thought / Action / Observation` 文本轨迹，与现代 chat API 中结构化的 `tool_calls` 是相关但不同的表示。[41]

**LangChain** 提供模型、prompt、retriever、tool、parser 和 middleware 等应用组件及 agent 抽象，可快速组合模型调用、检索和工具。它处于应用开发/编排层，不负责代替 vLLM 执行 GPU 推理。通过 OpenAI-compatible 客户端接本地模型时，应核对 base URL、served model name、模板和 tool parser 的匹配。[42][27]

**LangGraph** 面向有状态、可循环或长时间运行的 agent/workflow。开发者用节点、边、共享 state 和条件路由表达执行逻辑，可配合 checkpointer 保存线程内状态，配合 store 管理跨线程长期记忆，并在适当位置中断以等待人工确认和恢复。需区分持久化的应用状态与实际送给模型的上下文，后者仍由调用节点选择和裁剪。[43][44]

### 12.5 MCP 与模型工具接口

**Model Context Protocol（MCP）** 定义 host、client 与 server 之间发现和调用上下文能力的协议，server 可暴露 tools、resources 和 prompts。它便于不同客户端接入工具服务，但不负责模型的推理能力，也不自动执行服务端之外的动作。MCP 与 OpenAI tool calling 位于不同接口边界：前者描述应用和 MCP server 互操作，后者是模型 API 的工具声明/调用表示。应用仍须实施认证、授权、参数校验、超时、审计和执行隔离。[45][46][47]

### 12.6 开源项目选型与组合实践

LLM 应用常由模型、推理引擎、网关、数据检索、编排和可观测性组件组合而成。下表按主要职责归类。同一个项目可能覆盖多个环节，表中定位表示常见用法，实际能力要按当前版本和部署环境验证。

| 层级 | 代表项目 | 主要职责与适用场景 |
|---|---|---|
| GPU 推理服务 | **vLLM** | 高吞吐在线模型服务，提供连续批处理、Paged KV、前缀缓存及 OpenAI-compatible API。适合把单模型或多卡模型以服务形式提供给应用。本文第 11 节已介绍其工具调用和结构化输出。[10][11][23][27] |
| 本地模型运行时 | **Strata** | 本次按 GitHub 上 `Niko1221/Strata` 项目说明。它定位为跨 Windows/Linux/macOS 与 Intel/AMD/NVIDIA/Apple 硬件的本地模型推理引擎，强调消费级硬件和 GGUF/MoE 模型；应与 vLLM 的服务端吞吐取向分层比较。该仓库迭代频繁，具体模型、量化和设备支持要看当前 release/capabilities，不据项目自述推断特定模型一定可运行。[51][52][53] |
| Agent 应用与 Harness | **DeepSeek Harness（DSH）** | DeepSeek 发布的插件化 agent harness，负责连接模型 provider、会话与工具/MCP 扩展，是应用执行与编排层。官方模型设置允许添加自托管的 custom model API，可选择 OpenAI Chat Completions 等协议，填写 base URL 和模型 ID；连接本地 vLLM 时，仍需核对 API 协议、chat template、tool-call 解析和 harness 工具执行流程。此处项目指 `deepseek-ai/deepseek-harness`，本机曾安装的 npm 包版本为 `@deepseek-ai/dsh 0.2.2-rc.1`，配置与能力应以正在运行的版本为准。[48][49][50][59] |
| GPU 推理服务 | **SGLang** | 面向 LLM/VLM 的 serving 框架，重点优化共享前缀和结构化生成。RadixAttention 通过 radix tree 管理并复用前缀 KV 状态，适合 system prompt、few-shot 示例或 agent 工具上下文重复度较高的负载。[60][61] |
| 本地与边缘推理 | **llama.cpp** | 以 GGUF 模型格式和量化推理见长，支持 CPU 与多种硬件后端，可用于个人设备、边缘设备和资源受限的本地服务。部署前需检查模型架构、量化格式和所选后端的支持情况。[62] |
| NVIDIA 推理优化 | **TensorRT-LLM** | NVIDIA 面向 GPU 推理的优化工具链，覆盖模型构建、运行时和多种并行/低精度执行路径。适用于希望围绕 NVIDIA GPU 做性能调优的服务，需将模型、GPU 架构、软件版本和构建产物一并验证。[63] |
| KV cache 管理层 | **LMCache** | 把 KV 状态在 GPU、CPU 内存及其他存储层间保存和复用，可与支持的推理引擎集成。适合重复长前缀、跨请求/会话复用或需要扩展 GPU KV 容量的场景。除 cache hit 外，也应观察命中 token 数、读写耗时和 TTFT 收益。[69] |
| 模型 API 网关 | **LiteLLM** | 统一连接多个模型服务，提供路由、重试/fallback、负载分配和成本统计等能力。适合应用需要按任务或预算切换模型后端的场景，后端推理性能仍由模型服务决定。[64] |
| RAG 与数据接入 | **LlamaIndex** | 提供数据连接器、索引、retriever、reranker 和 query engine 等组件，适合以自有文档、数据库或 API 数据构建检索增强应用。[65] |
| RAG 与工作流 | **Haystack** | 以显式 pipeline 和组件组织文档处理、检索、排序、生成及 agent workflow，适合需要清晰控制数据流和替换组件的 RAG 应用。[66] |
| 声明式 LM 编程 | **DSPy** | 用可组合程序模块表达语言模型任务，并通过优化器自动调整指令或示例。适合有可执行评测集、需要系统优化多阶段提示程序的项目。[67] |
| 向量检索 | **pgvector** | 在 PostgreSQL 中存储向量并执行相似度查询，可从精确最近邻搜索起步，也可选择 HNSW 或 IVFFlat 索引折中速度与召回率。适合已使用 PostgreSQL、希望让业务数据与向量数据共同管理的场景。[70] |
| 追踪与评测 | **Arize Phoenix** | 为 LLM 应用采集 trace、运行检索/回答评测并管理实验数据，提供 OpenTelemetry 相关集成。可与应用编排框架和模型网关并用，用于定位检索、工具调用或生成环节的质量与延迟问题。[68] |

#### 常见组合方式

- **单机 GPU 对话服务**：vLLM 加模型 API 客户端。若主要负载是重复长前缀，可评估 vLLM prefix caching，并用命中 token 和 TTFT 对照测试。[11][27]
- **共享前缀或结构化生成负载**：将 SGLang 与 vLLM 在同一组 prompt、模型和并发条件下做基准测试，观察首 token 延迟、输出吞吐、显存占用和约束输出正确率。项目论文的实验数字来自其指定环境，不能直接视为本机收益。[60][61]
- **低显存或无独立 GPU 服务的本地推理**：使用 llama.cpp 与适配的 GGUF 量化模型，按目标硬件选择 CPU/GPU offload，并分别测内存占用、首 token 和生成速度。[62]
- **多模型业务路由**：应用通过 LiteLLM 统一调用 vLLM、云模型或其他兼容后端，再由网关做路由、fallback 和成本统计。应将网关延迟与模型本身的 TTFT/TPOT 分开观测。[64]
- **企业文档 RAG**：用 LlamaIndex 或 Haystack 完成数据接入与检索编排，pgvector 保存向量，推理服务完成生成，再用 Phoenix 记录检索结果、引用和回答评测。先建立检索 Recall@k 与答案忠实度基线，再调 chunk、top-k、reranker 和上下文预算。[65][66][68][70]

选型时先确定主要瓶颈和职责边界。推理引擎解决模型执行与 GPU 资源调度，网关处理多后端接入和路由，RAG 框架处理数据到上下文的链路，agent 编排框架管理多步状态与工具循环，可观测性工具则关联每一步的耗时、输入输出和评测结果。组件增加会带来部署、升级和排错成本，宜从可测量的单条端到端链路开始，再针对实际瓶颈增加组件。

### 12.7 模型研发方与服务提供商

“模型提供商”通常混合了不同角色。**模型研发方**训练并发布模型，**API 服务方**托管模型并提供推理接口，**开放权重发布方**提供可下载权重及许可，**云平台**可代为托管模型，**网关**则统一连接多个服务。一个机构可能同时承担多个角色。下表用于建立选型地图，不构成能力排名；具体型号、可用区域、上下文窗口、速率限制、价格和退役日期都应以官方实时目录为准。[76][77]

| 研发方 / 品牌 | 代表模型家族或产品 | 公开形态与常见调用路径 | 重点关注 |
|---|---|---|---|
| OpenAI | 截至整理日官方目录列有 GPT-6.3 Astra、GPT-6.2 Sol、GPT-6 Luna 等型号 | 以托管 API 和 ChatGPT 产品为主，具体 API 能力按模型目录及接口文档查询 | 通用任务、推理、多模态、工具调用和结构化输出。不同模型支持的采样参数并不相同。[76] |
| Anthropic（常称“a 社”） | 截至整理日官方目录列有 Claude Opus 5.5、Sonnet 5.5、Haiku 5.5、Fable 5.2 等型号 | Claude 产品与 Anthropic API，也可通过部分云平台调用 | 长文档、代码、工具使用和扩展思考等能力；按具体模型卡核对输入/输出上限及支持参数。[77] |
| Google | Gemini 4 系列，包括 Carbon、Neon、Hydrogen 等官方列出的型号 | Gemini API、Google AI Studio、Vertex AI 等路径 | 原生多模态、长上下文和 Google 云/应用生态；注意 Gemini API 与 Vertex AI 的接口、配额和可用模型可能不同。[78] |
| DeepSeek | 截至整理日 API 目录列出 `deepseek-flash`（服务版本 DeepSeek-V4.1-Flash-1214）和 `deepseek-v4-pro` | DeepSeek API，另有官方开放权重模型与模型代码发布 | 推理与代码任务、成本/吞吐以及开放权重部署选择；API 型号名、思考模式和参数支持需看当前 API 文档与模型仓库。[79][80] |
| MiniMax | 开放平台目录列有 MiniMax-M4、MiniMax-M4-Highspeed、MiniMax-M3.1-Flash 等型号 | MiniMax API 与产品服务，部分模型/能力通过官方平台提供 | 文本、语音、多模态与 Agent 能力；按业务需要检查相应 API 的输入模态、输出模态和地区/配额。[81] |
| 月之暗面 / Moonshot AI | Kimi API 目录列有 Kimi K3.1 Pro、Kimi K3 等型号 | Kimi 产品、Moonshot API，以及官方开放的部分模型权重 | 中文长文档处理、搜索/Agent 产品能力和开放模型生态；消费产品与开发者 API 的能力边界并不相同。[82] |
| 阿里巴巴 / Qwen | Qwen4、Qwen3.8、Qwen3-VL、Qwen3-Omni 等官方模型系列 | Hugging Face、ModelScope 等开放权重渠道，以及阿里云 DashScope | 多尺寸、多模态和语言/代码任务选择；部署时根据模型许可证、量化格式和硬件要求筛选。[83] |
| Meta | Llama 开放权重模型系列与当前 Muse 产品线并行 | 官方模型渠道、Meta Model API 和生态分发平台 | 本地部署、微调与托管调用的路径不同；须按确切模型版本的许可和 API 条款核对。[84] |
| Mistral AI | Mistral Large 4、Mistral Small 4、Ministral 3、Codestral Embed 等官方目录型号 | Mistral API、云平台及部分开放权重发布 | 开放部署与托管模型并行，按模型页面核对许可证、推理能力、区域和上下文规格。[85] |
| 智谱 / Z.ai | GLM-5.4、GLM-5.3-Flash 等 GLM 系列 | Z.AI Open Platform、BigModel 平台、部分开放权重及第三方托管 | 中文任务、工具/Agent 和多模态方向；区分开放权重版本与托管 API 型号。[86] |
| 字节跳动 / 火山引擎 | Doubao-Seed-Evolving、Doubao-Seed 2.1 Pro/Turbo/Lite 等 | 火山引擎模型服务与相关产品入口 | 中文、多模态和平台工具链，部署与调用受云端产品目录、区域和配额约束。[87] |
| Cohere | Command、Embed、Rerank 等产品家族 | Cohere API 与云平台托管 | 企业检索增强、embedding 和 rerank 产品组合；按任务比较召回、排序与生成，而不只比较聊天能力。[88] |
| xAI | 截至整理日官方目录列有 Grok 4.7 | xAI 产品与 API | 托管模型与工具/API 能力，型号和可用特性以官方模型目录为准。[89] |

本地部署通常使用开放权重，并通过 vLLM、SGLang、Transformers、llama.cpp 或 TensorRT-LLM 等运行时加载；这些运行时属于推理软件层，不是模型研发厂商。云托管同样不意味着权重开放。模型授权、量化权重是否为官方制品、工具调用模板、上下文长度与推理接口，都应对照确切模型版本和运行时验证。[10][27][76][83][84][85]

模型选型应将质量与系统约束一起评估。建议用目标任务集测准确率/成功率、结构化输出与工具调用通过率，再测输入输出 token 成本、TTFT、TPOT、并发吞吐、长上下文有效性和可用区/配额。闭源 API 与开放权重模型的评测数据、提示模板和解码设置应尽量一致，报告测试日期、模型 ID、API 版本和参数，以便后续复测。

### 12.8 模型与数据平台、工具库与托管推理

以 `Qwen/Qwen2.5-1.5B-Instruct` 为例，Qwen 团队发布模型，Hugging Face Hub 保存某个版本的权重、配置和模板。开发者可以用 Transformers 在 Python 中检查输入输出，用 PEFT 训练适配器，再由 Docker 中的 vLLM 向应用提供推理接口。用户问“模型从哪里来”和“这次请求在哪张卡上运算”，需要分别查看仓库记录和应用连接的服务地址。[32][105][109][120][134]

#### 12.8.1 在 Hugging Face 上如何读懂一个模型

| 入口 | 能查到什么 | 选型时要回答的问题 |
|---|---|---|
| Models → Model Card | 发布者、用途、训练来源、许可证、评测、限制和用法，由发布者填写 | 是 Base、Instruct、量化版还是适配器？评测使用了哪套模板、数据和生成设置？缺失项需另查原始资料。[32][106] |
| Files and versions | 各提交的实际文件，含配置、权重分片、分词器或适配器 | 能否复现同一份权重？用完整提交哈希固定快照，分别核对适配器和基座。[108][133] |
| Datasets → Dataset Card / Viewer | 数据来源、字段、划分、许可与可预览样本 | `messages` 含哪些角色？是否含工具定义及返回值？训练集和评测集有没有重复任务？[106] |
| Spaces | 可交互的演示应用及其运行配置 | 演示是否调用外部接口？系统提示、检索、工具和采样设置分别贡献了什么？[105][110] |
| Gated models | 发布者设置的访问条件、申请与审批流程 | 实际下载者是否已获得访问权？使用、微调和再分发权分别按对应许可确认。[106][107] |
| Inference Providers / Inference Endpoints | 前者通过统一入口调用支持该模型的推理提供商，后者用于配置专属托管部署 | 谁在运行推理？目标模型、地区、资源和所需接口是否受支持？[110] |

**仓库快照的最小核对项**。先看 `config.json` 的架构、层数和注意力头，再看 `tokenizer_config.json` 或独立模板文件中的角色、工具和结束标记。检查权重索引指向的分片是否齐全。仅有 `adapter_config.json` 与 `adapter_model.safetensors` 的典型 PEFT 仓库还需要匹配的基座。文件后缀说明张量存储格式，模型用途和加载方式由配置与实际内容共同确定。[2][108][112][131][133]

#### 12.8.2 Hugging Face 生态中各库分别解决什么问题

| 环节 | 组件 | 典型输入与输出 |
|---|---|---|
| 下载与版本管理 | `huggingface_hub`、`hf` CLI | 仓库 ID 与 revision → 单文件或快照的本地路径。`hf_hub_download` 取单文件，`snapshot_download` 取一组文件，可按模式筛选。[108] |
| 数据处理 | Datasets | 数据文件、Hub 数据集 → 训练或测试划分，可做映射、过滤与流式读取。记录数据版本和预处理脚本。[109] |
| 文本编码 | Tokenizers、Transformers 的 tokenizer 接口 | 模板把多轮消息组织成模型约定的序列，分词器生成 token ID。检查重复特殊符号和实际截断位置。[2][54] |
| 模型实现 | Transformers | 配置与权重 → 模型对象、logits 或生成序列。可作为服务端结果的对照实现。[109][132] |
| 参数适配 | PEFT | 基座与适配配置 → 可训练的增量参数及适配器检查点。方法选择见 §13.7。[120][133] |
| 后训练 | TRL | 示范、偏好对或奖励信号 → SFT、DPO、GRPO 等训练过程，可结合 PEFT。[111][122] |
| 训练执行 | Accelerate | 训练代码与硬件配置 → 设备放置、混合精度和分布式执行安排。[109] |
| 评测 | Evaluate | 预测和参考答案 → 所选指标值。工具调用还需提供参数校验器与任务结果判定逻辑。[109] |
| 张量存储 | Safetensors | 命名张量与元数据 → 权重文件。对仓库里的自定义 Python 代码另做审阅，必要时固定代码版本。[112] |

#### 12.8.3 平台和工具的选型边界

| 平台或工具 | 典型任务 | 为复现保留什么 |
|---|---|---|
| Hugging Face Hub | 查找、比较、下载和分享模型、数据集及演示 | 发布者、仓库类型、仓库 ID、完整提交哈希、许可和关键文件摘要。[105][108] |
| ModelScope（魔搭） | 查模型与数据集，用 SDK 获取并缓存指定版本 | 来源平台、组织、仓库、revision 和文件摘要。跨平台同名模型要比对具体文件。[113] |
| ms-swift | 接入 ModelScope 或 Hugging Face 的模型与数据，执行微调、评测、合并和部署 | 框架版本、训练配置、目标模块、适配器与基座对应关系。[114] |
| Kaggle | 复现数据处理、Notebook 实验、数据集或模型变体 | 数据集版本、模型框架与变体、Notebook 和输出版本。[115] |
| GitHub | 追踪训练脚本、模型实现、推理引擎代码及兼容性修复 | 代码提交、依赖锁定文件，以及单独的权重和数据版本。[118] |
| Ollama Library | 选取 Ollama 可直接运行的模型变体。官方 `qwen2.5:1.5b` 条目标注了 Q4_K_M | 模型摘要、量化方式、模板、系统提示。与本地 vLLM 比较时先对齐这些变量。[117] |
| NVIDIA NGC Catalog | 获取 GPU 容器、模型、资源和 Helm Chart | 镜像摘要、制品版本、驱动和 GPU 要求。[116] |
| MLflow Tracking / Model Registry | 关联训练运行、参数、评测和产出，为发布模型管理版本及别名 | 运行 ID、模型版本、指标、制品位置与别名当时指向的版本。[119] |

**一次发布怎样追溯到训练数据？** 以“工具选择准确率回退”为例，从线上服务名追到发布版本，再查该版本对应的适配器、基座、训练运行和验证集。若两次发布复用了 `main` 或同一个服务别名，问题定位要依靠发布时记录的快照。Hub 的磁盘缓存、训练检查点和第 5 节的推理 KV cache 分别保存仓库文件、训练状态和注意力中间结果，三者的命中或恢复条件各不相同。[11][108][119][133][136]

```mermaid
flowchart LR
    Model["基座快照 + tokenizer"] --> Run["训练运行<br/>代码版本 / 配置 / 随机种子"]
    Data["数据版本 + 划分 + 预处理"] --> Run
    Run --> Adapter["适配器快照"]
    Model --> Test["固定测试集与模板"]
    Adapter --> Test
    Test --> Report["质量、吞吐与峰值显存报告"]
    Report --> Release["发布记录<br/>基座 + 适配器 + 镜像 + 服务参数"]
    Release --> API["服务别名"]
```

## 13. 训练数据、预训练与后训练

LLM 的研发是一条包含数据治理、预训练、后训练和评测的链路。不同团队会合并、迭代或省略部分阶段。以下流程是常见概念地图，不代表所有模型采用相同训练配方。[90][91][95]

```mermaid
flowchart LR
    A["语料来源<br/>网页 / 书籍 / 代码 / 专有数据"] --> B["预处理与治理<br/>抽取 / 去重 / 过滤 / 配比"]
    B --> C["Tokenizer 与训练样本<br/>切分 / mask / packing"]
    C --> D["预训练<br/>next-token 与扩展目标"]
    D --> E["Base model"]
    E --> F["SFT<br/>示范数据监督微调"]
    F --> G["偏好对齐<br/>偏好数据 / DPO / RM"]
    G --> H["可选在线 RL<br/>PPO / GRPO / 可验证奖励"]
    H --> I["评测 / 安全测试 / 发布"]
    T["教师模型<br/>人工或合成示范"] --> B
    T --> F
    I --> J["推理部署与监控"]
    J --> K["输出后处理<br/>解析 / 校验 / 安全策略"]
```

图中的箭头表示一种常见依赖关系。蒸馏数据可能进入 SFT 或专门的蒸馏目标，DPO 和在线 RL 也可以是替代路线或多阶段组合。评测应贯穿数据构建、训练检查点选择和部署回归，而不是只在发布前执行一次。

### 13.1 预处理与训练数据治理

**预处理**将原始来源转换成可审计、可采样、可供训练的样本。它不是单纯“清洗文本”，而是会改变最终训练分布的选择过程。Dolma、FineWeb 和 RedPajama 等数据集工作展示了大规模语料抽取、过滤、去重和来源记录的实际管线。[90][91][92]

| 阶段 | 常见工作 | 需要记录或验证的内容 |
|---|---|---|
| 来源盘点 | 收集网页、书籍、代码、论文、对话和授权数据，保留来源和版本 | 来源、采集日期、许可证/使用条款、地域与用途限制 |
| 内容抽取 | 去除 HTML 模板、导航和重复 boilerplate，解析文档、代码及多模态内容 | 抽取成功率、字段结构、字符编码和文档边界 |
| 归一化 | 处理 Unicode、空白、异常控制字符和损坏文本，按任务保留格式信息 | 规范化规则与原始数据可追溯性，避免误删代码或语言特征 |
| 质量筛选 | 语言识别、质量分类、长度/重复度启发式或模型评分，按领域采样 | 各语言/领域的保留率与样本质量，防止过滤造成覆盖偏斜 |
| 安全与合规治理 | 按政策处理 PII、违法有害内容、许可不明内容、恶意投毒或垃圾文本 | 策略版本、拦截量、抽样审查与例外流程 |
| 去重与污染检查 | 精确/近似去重，检查评测集、基准答案或测试集泄漏 | 去重粒度、相似度阈值、对覆盖率与下游指标的影响 |
| 数据混合 | 设定语言、领域、来源、质量、代码与合成数据的抽样比例 | 每个来源的 token/文档占比和训练中实际采样分布 |
| Tokenizer 与样本构造 | 依据语种、领域与压缩效率训练或选择 BPE/Unigram 等 tokenizer，再用固定词表编码训练语料，构造序列、padding、mask 与 packing | tokenizer/词表版本、序列长度、EOS/文档边界和 loss mask 规则。更改词表会影响 embedding 与输出层形状及 token ID 兼容性。[54] |

去重、过滤和污染移除都不是越强越好。过度过滤可能损伤长尾知识、少数语言、方言、代码和特定文体。应按语言与来源抽查，并通过消融训练或高质量评测集判断筛选规则的收益和副作用。[90][91][93]

**Packing** 将较短样本拼接到定长训练序列以减少 padding 浪费。拼接时的 EOS、attention mask 和 loss mask 决定模型是否能跨文档注意以及是否对边界 token 计算损失。不同训练实现对此有不同策略，必须和目标模型的数据协议一致。

### 13.2 预训练目标与训练系统

Decoder-only 语言模型常用**因果语言建模**目标，给定前文预测下一个 token，并对预测 token 的交叉熵损失进行优化。训练样本的 shift、padding mask、损失 mask、序列 packing 和文档边界会影响哪些位置参与训练。多模态模型还会加入图像、音频、视频或跨模态目标。[1][95]

预训练的主要设计项包括模型结构和 tokenizer、训练 token 数、数据混合、序列长度、学习率与调度、优化器、权重精度、梯度裁剪、batch/global batch、正则化和 checkpoint 策略。数据量、参数量和训练计算量需要联合考虑。Chinchilla 工作是在特定模型族和计算设置下研究计算最优的参数/数据配比，不能把其某个比例当成所有架构和数据集通用的常数。[94]

大规模训练还依赖分布式并行与容错执行。数据并行复制模型到不同设备处理不同样本，张量并行切分单层权重计算，流水线并行分配层，ZeRO/FSDP 类方法切分参数、梯度或优化器状态。混合精度、激活重计算、通信 overlap、checkpoint 与数据加载器共同决定效率和稳定性。Megatron-LM 等系统论文讨论了这些并行训练策略。[6]

监控除 loss 和 tokens/s 外，还应看梯度或激活异常、数据加载等待、GPU 利用率、通信时间、学习率、溢出/跳步、验证集曲线、checkpoint 恢复和重复数据比例。训练吞吐高并不等于有效学习质量高，数据分布和验证集回归同样重要。

### 13.3 后训练：SFT、偏好数据与对齐目标

**后训练（post-training）**是在预训练模型上调整交互能力、指令遵循、格式、工具使用、安全边界或特定任务表现的一组阶段。常见步骤如下，但实际顺序、配方和名称依模型项目而异。

1. **监督微调（SFT）**用示范输入/输出训练模型模仿目标回答。示范可由人工撰写、编辑或通过许可允许的教师模型生成。SFT 建立指令响应行为，但不自动证明偏好、安全性或事实可靠性。[8]
2. **偏好数据构建**对同一提示收集或生成多个回答，由标注员或 AI judge 排序、打分或判定胜负。比较数据受到标注指南、采样策略和评审模型偏差影响，需做质量控制与分歧分析。
3. **偏好优化**可以训练奖励模型再用策略优化，也可以直接用偏好对优化模型。经典 RLHF 流程使用示范、偏好比较、奖励模型与 PPO。DPO 则用偏好对构造直接优化目标，不应笼统称为在线强化学习算法。[8][97][98]
4. **评测与安全回归**检查目标任务表现、拒答行为、越狱鲁棒性、工具调用和格式可靠性，防止单一对齐目标造成能力退化或奖励投机。

RLAIF 使用 AI feedback 辅助生成偏好、批评或奖励信号，可以降低人工标注负担，也会引入教师/judge 的系统性偏差。应抽样人工复审，并将 judge 版本、提示、准则和生成温度纳入数据版本记录。[95][99]

### 13.4 强化学习后训练

强化学习式后训练将模型视为策略，根据奖励信号调整生成行为。与 SFT 的“拟合示范答案”相比，RL 可优化基于整段回答、执行结果或验证器的奖励，但增加采样、奖励设计、训练稳定性和评测成本。

| 方法 | 信号与优化思路 | 常见用途与注意事项 |
|---|---|---|
| PPO / RLHF | 用偏好数据训练奖励模型，再通过 PPO 更新语言模型策略 | 对话偏好、安全与风格对齐。需要控制 reward hacking、KL 偏移、采样质量和训练稳定性。[8][96][97] |
| DPO | 直接使用偏好胜负样本优化策略目标 | 可做离线偏好优化，不需要部署在线 rollout 的 PPO 训练循环，但仍依赖偏好样本质量。[98] |
| RLAIF | 用模型反馈代替或补充人工偏好评审 | 可扩展反馈生成，需监控 judge 偏见和反馈自我强化。[99] |
| RLVR / outcome reward | 用可验证的结果奖励模型，例如答案是否通过数学、代码或格式测试 | 适合有明确验证器的任务。验证器覆盖范围有限，奖励函数漏洞可能被策略利用 |
| GRPO | 对同一提示采样一组候选，以组内相对奖励构造优势估计 | DeepSeekMath 提出的 PPO 类方法，不代表无需奖励设计、采样或训练基础设施。[100] |

“RL 后训练”不是所有模型都必经的阶段，也不是只要接入奖励模型就能提高通用能力。报告结果应说明提示集、采样策略、奖励模型/验证器、优化算法、KL/约束、计算预算和独立评测集，才能区分真实能力进步与对奖励或测试集的过拟合。

### 13.5 教师模型蒸馏

**知识蒸馏**以教师模型提供的知识或行为监督学生模型。目标是让较小、较便宜或不同结构的学生在目标分布上获得有用能力。它与量化不同，量化改变数值表示以压缩权重或激活，蒸馏则通过训练数据和目标函数改变学生参数。[101][102]

| 蒸馏路径 | 教师提供什么 | 适用条件与局限 |
|---|---|---|
| Logit / soft-target 蒸馏 | 教师对词表 token 的概率分布，常结合温度软化 | 教师和学生输出词表/tokenizer 对齐较方便时效果直接；许多闭源 API 不开放完整 logits |
| Response / sequence 蒸馏 | 教师生成的答案、示范、工具轨迹或偏好标签，作为学生监督样本 | 易跨 tokenizer 使用；学生只看到采样结果，不会自动复制教师的内部参数或全部能力 |
| Step-by-step 蒸馏 | 教师生成的推理说明、子步骤或任务标签 | 学生可能学到可观察的解题模式；要核查解释是否正确、是否适合公开，并避免把“理由文本”当成忠实内部推理保证。[103] |
| On-policy / policy 蒸馏 | 在学生当前策略会遇到的上下文上，由教师提供动作或目标分布 | 有助于减少教师/学生分布不匹配，但需要持续生成、评分与训练 |
| 特征/中间层蒸馏 | 隐藏状态、注意力或中间表示 | 通常要求能够访问教师内部激活，并处理架构/层映射差异 |

DeepSeek-R1 技术报告展示了由推理教师输出构建数据并对较小 Qwen/Llama 系列学生进行监督微调的蒸馏路线，同时也报告直接对学生做 RL 的路线。该例说明“蒸馏一组教师轨迹”和“让学生自行通过奖励学习”是不同实验路径，不宜把它们统称为一种方法。[104]

蒸馏工程需要治理教师模型许可、API 条款、生成数据使用权、PII/版权与安全内容，并对教师样本做去重、验证和污染检查。评测应比较学生基线、蒸馏后学生和教师在目标任务上的质量、成本、延迟与失败类型，而不是只以学生模仿训练样本的准确率作为成功依据。[92][104]

### 13.6 微调与适配方法

先确定要改善的行为，再决定训练信号和可更新的参数。比如教师生成工具调用示范，学生用 SFT 学习这些示范，并仅更新 LoRA 矩阵。这一实验同时用了教师蒸馏、监督学习和参数高效微调。[7][104][120][122]

模型问题与可能手段需要对应：

- 缺少私有或近期知识，可评估 RAG、继续预训练或有监督的领域适配。
- 回答格式、风格、任务映射不稳定，可评估 SFT 或偏好优化，再按资源和质量要求选择全参数更新或 PEFT。
- 需要用小模型降低成本，可评估教师生成数据蒸馏，并在目标负载上验证学生质量。
- 工具选择或调用格式差，可检查工具示范、chat template、parser 和执行闭环。
- 延迟或并发不足，应先分析推理系统瓶颈，训练更小模型是可能的模型侧路线之一。

### 13.7 PEFT 参数高效微调

**PEFT（Parameter-Efficient Fine-Tuning）** 指冻结大部分预训练参数，只优化少量原有参数或新加参数的一类方法。Hugging Face 的 `peft` 库提供其中多种方法的实现。以 Adam 训练为例，冻结参数通常可以省去对应的权重梯度和优化器状态，反向传播仍需经过相关计算路径。[120][135]

读训练报告时，可以把“用教师数据对 4-bit 基座做 LoRA SFT”拆成四个问题。

| 问题 | 本例选择 | 决定什么 |
|---|---|---|
| 示范从哪里来？ | 教师生成，经校验筛选 | 学生能看到哪些任务、答案与错误恢复方式。[104] |
| 如何评价输出？ | SFT，在指定 token 上计算交叉熵 | 梯度来自哪些位置。换成 DPO 时，数据和目标变为偏好对与相对偏好优化。[111][122] |
| 更新哪些参数？ | LoRA 的低秩矩阵 | 可训练参数量、梯度和优化器状态规模、任务制品的形式。[7][121] |
| 基座如何存储和运算？ | 以 QLoRA 为例，冻结的基座权重采用 4-bit 存储，计算时按配置转换精度 | 常驻权重开销、反量化成本和数值误差。[130] |

#### 13.7.1 方法谱系与取舍

| 方法 | 训练时改变什么 | 实践中要检查什么 |
|---|---|---|
| 全参数微调（对照组） | 基座全部可训练权重参与更新 | 评估完整模型的梯度、优化器状态和每个任务副本的成本，同时测通用能力保留情况。[135] |
| 选择性微调 | 只解冻指定层、归一化参数或部分 token 的嵌入行 | 新增领域标记时，检查词表 ID、嵌入表、输出头权重绑定与保存策略。[120][121] |
| 瓶颈 Adapter | 在 Transformer 块中加入降维、非线性和升维模块，配合残差连接 | 额外模块会参与推理，需确认目标引擎支持该计算路径。论文实验以 BERT 迁移为主。[123] |
| Prompt Tuning | 在输入嵌入前加入学习到的连续向量，即虚拟 token | 需要梯度训练与嵌入注入能力，推理时将虚拟 token 计入输入预算。[124] |
| P-Tuning（初版） | 用提示编码器生成连续提示向量，可按模板分布在输入序列中 | 同时记录虚拟 token 的位置、数量、编码方式与实际输入模板。[125] |
| Prefix-Tuning | 为各层注意力学习连续前缀，常以额外的 K/V 表示 | 前缀长度影响注意力状态开销。第 5 节的前缀缓存则复用请求已经算出的状态。[11][126] |
| IA³ | 学习向量，对 key、value 和前馈网络的中间激活逐通道缩放 | 当参数预算很紧时，可和相近预算的低秩方法对照，核对缩放作用的位置。[127] |
| LoRA | 用两个低秩矩阵表达选定层的权重增量 | 比较 rank 与覆盖层数，可分开保存，也可在支持的精度下合并。[7][121] |
| AdaLoRA | 在训练中估计重要性，把有限的秩预算动态分配到不同权重矩阵 | 固定总预算比较，记录初始秩、目标秩、调度和最终各层分配。[128] |
| DoRA | 将权重分解为幅值与方向，学习幅值并用低秩增量调整方向 | 比较额外参数、前向开销、合并方式与引擎兼容性。[129] |
| QLoRA | 梯度通过冻结的量化基座传到 LoRA 分支 | 基座位宽、计算精度、目标模块和最终部署量化格式需分别记录。[130] |

文献中的 **adapter** 有两种常见含义。Houlsby 等人的工作描述一种插入网络的瓶颈模块。PEFT 文件名中的 `adapter` 常泛指任务适配参数，具体方法由 `peft_type` 标明。加载前先读配置，尤其要核对推理服务支持的方法。[123][133][134]

#### 13.7.2 LoRA 参数怎么算

设线性层权重 `W₀` 的形状为 `d_out × d_in`。标准 LoRA 在推理时计算 `y = W₀x + (α/r) B(Ax)`，其中 `A` 为 `r × d_in`，`B` 为 `d_out × r`。原层有 `d_in × d_out` 个权重，新增 `r × (d_in + d_out)` 个可训练参数。默认初始化通常让 `B` 为零，因此训练开始时增量为零，可用作加载自检。[7][121]

**Qwen2.5-1.5B-Instruct 算例**。模型有 28 层，隐藏维度为 1536，12 个查询头共享 2 个 KV 头，每头 `1536 ÷ 12 = 128` 维。Q 投影输出为 1536 维，K、V 各输出 `2 × 128 = 256` 维。按四个同宽矩阵估算，会高估 GQA 模型的适配参数。[131][132]

假设每层都用 `r=8`，只训练 A、B，冻结偏置、词嵌入和输出头。下表按每参数 2 字节计算纯张量大小，`1 MiB = 2²⁰` 字节。[7][121][131][132]

| 目标模块 | 每层参数量的计算 | 28 层合计 | FP16/BF16 纯增量 |
|---|---|---:|---:|
| `q_proj`、`v_proj` | `8 × [(1536 + 1536) + (1536 + 256)]` | 1,089,536 | 2.08 MiB |
| 再加 `k_proj`、`o_proj` | `8 × [2 × 3072 + 2 × 1792]` | 2,179,072 | 4.16 MiB |
| 再加 `gate_proj`、`up_proj`、`down_proj` | `8 × [9728 + 3 × (1536 + 8960)]` | 9,232,384 | 17.61 MiB |

在这个架构中，**Q/V 上用 `r=16` 与 Q/K/V/O 上用 `r=8` 参数量相等**。前者让两个投影各自能表示更高秩的更新，后者让四个投影都能调整。固定数据、训练 token 数和标准 LoRA 的 `α/r`，就能用相同的参数预算比较“增加秩”和“扩大覆盖面”哪种更适合任务。实际文件还受保存精度、额外模块和元数据影响。[121][131][132]

#### 13.7.3 训练参数与常见误判

| 配置 | 含义 | 如何验证 |
|---|---|---|
| `target_modules` | 选择注入适配器的模块 | 列出实际匹配的模块名、数量和形状。融合 QKV 和拆分 Q/K/V 的实现可能使用不同命名。[121][132] |
| `r`、`lora_alpha` | 秩和增量缩放。标准 LoRA 为 `α/r`，rsLoRA 为 `α/√r` | 只改秩时检查缩放是否也发生变化，记录 `use_rslora`。[121] |
| `lora_dropout` | 训练时在 LoRA 分支引入随机丢弃 | 对照训练和验证损失，生成对比时切换到评估模式。[121] |
| `bias`、`modules_to_save` | 决定额外可训练偏置或完整模块 | 重新统计所有可训练参数。若更新了基座偏置，关闭适配器后仍可能与原始基座不同。[121] |
| `assistant_only_loss` | 让监督集中在助手输出位置 | 抽样解码实际参与损失的 token，检查工具名、参数、结束标记。TRL 依赖能标出助手生成区段的模板，需验证模板或框架提供的补丁。[122] |
| 学习率、步数、梯度累积 | 控制更新幅度、更新次数与每次更新覆盖的数据量 | 同时报有效监督 token 数、样本长度分布和总更新步数，避免把不同训练量的结果归因于秩。[122][135] |

#### 13.7.4 QLoRA 与显存预算

QLoRA 原论文采用 **NF4** 表示近似正态分布的权重，用**双重量化**进一步压缩分块量化常数，用**分页优化器**缓解显存尖峰。反向传播经过冻结基座，更新低秩分支。分页优化器管理训练时的优化器状态，第 5 节 PagedAttention 管理推理时的 KV 块。训练用 NF4、推理权重量化和 KV cache 精度可以分别选择。[23][130][135]

估算单卡训练峰值时，分项考虑 `冻结基座及量化元数据 + 可训练权重及可能的主副本 + 梯度 + 优化器状态 + 保存的激活 + 临时张量与运行时开销`。各项峰值出现的时刻不同，容量判断以完整训练步的实测峰值为准。[135]

| 显存紧张出现的时机 | 优先检查 | 可做的对照实验 |
|---|---|---|
| 载入基座时 | 权重精度、设备映射、同卡其他进程 | 固定样本长度，比较普通 LoRA 与 4-bit 基座常驻占用。[130][135] |
| 长样本前向或反向时 | micro-batch、序列长度、激活与临时张量 | 减小 micro-batch，用梯度累积维持有效批大小。激活检查点通过反向时重算一部分前向结果来节省显存。[135] |
| 首次优化器更新时 | 延迟分配的优化器状态、意外解冻的层 | 核对可训练参数和优化器持有的参数，检查是否额外训练了整个嵌入表或输出头。[121][135] |

### 13.8 从训练到 vLLM 交付

1. **固定输入。** 记录基座和 tokenizer 的提交哈希、数据许可、划分规则、模板、代码和库版本。按任务或来源划分训练、验证与测试集，避免同一轨迹的改写跨集合出现。[106][108][119]
2. **验证监督信号。** 先渲染一条完整对话，检查 `tools`、助手调用、工具结果、最终回答和损失掩码。特别检查截断是否切掉末尾参数或结束符。用少量样本验证梯度和重新加载流程。[2][122]
3. **记录基线并训练。** 跑原始模型和仅改模板的对照组。训练时记录可训练参数、有效监督 token、验证集表现、峰值显存和每秒处理 token 数，并注明是否计入 padding。[119][121][135]
4. **保存两种用途的文件。** 发布适配器通常保留 `adapter_model.safetensors`、`adapter_config.json` 和说明文件，同时保存改动过的 tokenizer 与模板。想精确续训还需按训练器配置保留优化器、学习率调度器、步数与随机状态。[133][137]
5. **选交付方式。** 根据是否共享基座、目标引擎和权重精度选择下表方案。在新进程中从发布文件恢复，用同一批输入对比训练后模型与服务端结果。[133][134]
6. **验收与回退。** 先比模板渲染和 token ID，再比较可获得的 logits、生成结果、工具调用和最终任务成功率。保存基座与适配器的版本组合，便于按组合回退。[2][26][119]

| 交付形式 | 适用场景 | 需要验证的细节 |
|---|---|---|
| 同一基座 + 独立 LoRA | 多任务按请求选用不同适配器 | vLLM 的 `--enable-lora` 开启能力，`--lora-modules` 注册名称和路径。`--max-lora-rank` 需覆盖所用秩，`--max-loras` 约束单批不同 LoRA 的数量。按请求的 `model` 名验证实际路由。[33][134] |
| 合并后的完整模型 | 单一任务、固定发布版本 | 对支持合并的标准 LoRA 计算 `W₀ + (α/r)BA`，导出权重、配置和 tokenizer。使用 `merge_and_unload()` 后得到常规模型，切换任务需另保留基座和适配器。[121][133] |
| 合并后重新量化 | 服务端要求指定低比特格式 | 记录训练基座精度、合并用基座、量化器和校准数据。量化会舍入，先合并再量化与量化基座外接增量可有不同输出，应单独验收。[23][130][133] |

## 14. 多模态扩展

多模态模型会在文本 token 之外处理图像、音频或视频输入。常见路径包括视觉/音频 encoder、投影或适配模块、序列拼接，以及 decoder 生成文本或多模态输出。高分辨率图像和视频可能展开成大量 patch/frame token，显著增加 prefill 成本和 KV cache。部署时应验证模型架构、processor、图像/音频预处理、最大 multimodal token 配额和 attention backend 的兼容性。不同模型对图像裁切、音频分块和视频时间戳的处理可能不同。

## 15. 性能指标与正确的测试方法

| 指标 | 含义 | 适合回答的问题 |
|---|---|---|
| TTFT | 请求到首个输出 token 的时间 | 首响应是否够快，prefill/排队是否太慢 |
| TPOT | 输出阶段平均每 token 时间 | 单个用户持续生成速度如何 |
| ITL/TBT | 相邻输出 token 的间隔或 time-between-tokens | streaming 是否稳定，有无生成停顿 |
| Request latency | 单请求完整往返耗时 | 用户一次任务端到端要等多久 |
| Output token throughput | 单位时间生成 token 数 | 服务端持续生成能力如何 |
| Request throughput | 单位时间完成请求数 | 业务处理能力如何 |
| Goodput | 满足指定 TTFT/TPOT/错误率 SLO 的有效吞吐 | 满足服务质量约束时能接多少请求 |
| P50/P95/P99 | 指标分布分位数 | 尾延迟和抖动是否可接受 |

vLLM 将 TTFT、TPOT、ITL、KV cache 使用率、等待/运行请求数等作为服务指标。`vllm bench serve` 可以从客户端侧测在线服务延迟和吞吐。不同 benchmark 若 prompt/output 长度、请求到达方式、并发、warm-up、采样参数或 batch 条件不同，结果不可直接横向比较。[28][29]

### 建议的评测顺序

1. **正确性**：健康检查、模型名、模板、EOS、停止条件、流式响应、工具调用和结构化输出。
2. **单请求基线**：固定 prompt 与生成长度，分别记录 TTFT、TPOT、GPU 功耗和显存。
3. **并发阶梯**：从 1 开始增加并发，观察输出总吞吐、P95 TPOT、排队时间与 KV cache。
4. **长度分层**：短/长 prompt、短/长输出分开测试，避免平均值掩盖长上下文瓶颈。
5. **缓存测试**：相同前缀与不同前缀分开测试，确认 prefix cache 命中是否降低 TTFT。
6. **生产型负载**：按实际请求到达率回放，测 Goodput 和 P95/P99，而不只测饱和吞吐。
7. **质量回归**：比较模型原精度与量化版在目标任务上的答案质量、工具成功率和 schema 合规率。

## 16. 容量估算、生产部署与优化决策框架

### 16.1 三类显存预算

```text
GPU memory ≈ model weights
           + KV cache
           + activations / workspaces / CUDA graph pools
           + runtime / allocator overhead
```

权重大小约随参数量和权重精度变化。KV cache 随层数、KV heads、head dimension、缓存 dtype、上下文 token 数和并发增长。启动时的显存预留和 kernel workspace 需要单独留余量。模型声明的最大 context length 不是这张 GPU 在目标并发下必然能提供的上下文。

### 16.2 推理部署参数的容量估算

先估**静态权重**，再估活跃请求的 KV，最后给执行临时量和运行时留余量。单位用 GiB 时应除以 `2³⁰`，不要把十进制 GB 与二进制 GiB 混算。

```text
权重理论下界 GiB ≈ 参数量 × 位宽 / 8 / 2^30
                    + scales / zero-points / padding
                    + 未量化层 / embedding / lm_head

每 token KV bytes ≈ 2 × 层数 × KV heads × head dimension × KV bytes/element
活动 KV GiB ≈ 每 token KV bytes × 活动请求数 × 每请求已缓存 token / 2^30

KV 可用预算 ≈ GPU 实际可见显存
              - 模型权重
              - CUDA context / kernel workspace / 临时张量
              - 运行时与分配器余量
```

KV 活动 token 数包括**已经输入的 prompt token 和已生成 token**。PagedAttention 会按 block 粒度分配，因此部分末尾空间可能暂时未用满；共享前缀会减少重复块，但不能在没有真实命中时预先从容量预算中扣除。并行分片、滑动窗口和 MLA 等结构需要套用相应引擎的实际缓存布局。[10][33][138]

**Dense/MoE 的部署账本分开算。** Dense 模型可先用总参数量乘权重位宽估静态权重，FFN 参数在每个 token 都执行。MoE 模型要并列写出 `P_total` 和 `P_active/token`。总权重字节仍从 `P_total` 估算，激活计算量则从 always-on 参数、每层 top-k expert 参数和 router 估算。若 expert 均匀分片到 `P` 个 EP rank，单 rank expert 权重的理想下界约是 routed expert 权重总量的 `1/P`，还要加该 rank 的 attention、embedding、shared expert、router 和运行时显存。若有不均匀路由或复制的 shared expert，须按最重 rank 预算。EP 并不意味着模型集群总权重缩小。[147][149][150][151]

MoE 的推理显存和请求资源需分账：

```text
集群模型权重 ≈ 所有 dense/shared 参数 + 全部 routed expert 参数
单 rank 权重 ≈ 本 rank 分配的 expert + 本地 dense/shared 层分片
KV cache ≈ 按 attention 结构、dtype、活动 token 数计算
每批 MoE 计算 ≈ always-on 计算 + 所有 token 被选中 expert 的计算
通信量 ≈ dispatch/combine token hidden states × 实际路由次数
```

部署压测要使用会触发不同 expert 的真实请求。除总吞吐、TTFT、TPOT、KV token capacity 外，记录 routed expert 权重能否驻留、每卡 expert 分布、活跃 token 的 expert 路由直方图、all-to-all 时间和最慢 EP rank。仅凭模型卡中的“激活参数量”不能推出最大并发或速度。[149][150][151][152]

**本机 Qwen2.5-1.5B-Instruct 的量级估算**。架构参数可交叉检查模型卡约 1.54B 的总量。词嵌入约 `151,936 × 1,536 = 233.37M`，输出头与 embedding 绑定。28 层的注意力权重每层约 `2×1,536² + 2×1,536×256 = 5.51M`，MLP 的 gate/up/down 每层约 `3×1,536×8,960 = 41.29M`。于是总量约 `233.37M + 28×(5.51M + 41.29M) + 归一化与偏置 ≈ 1.544B`。下表按每参数 16/8/4 bit 估算，不含量化 scales、未量化张量、workspace、碎片和 Docker/driver 占用。最终以实际权重文件和服务启动后的 KV 报告为准。[32][131][132]

| 假设格式 | 权重理论下界 | 说明 |
|---|---:|---|
| FP32 | 约 5.74 GiB | 精度高，单卡推理通常不作为首选 |
| FP16 / BF16 | 约 2.87 GiB | 16-bit baseline，实际模型文件可能略有差异 |
| INT8 / FP8 | 约 1.44 GiB | 需区分整数与 FP8 算法，及 GPU/runtime kernel |
| INT4 | 约 0.72 GiB | 最低理论值，实际增加分组元数据和未量化层 |

**将分组和保留层算进去。** Qwen2.5-1.5B 的 tied embedding 约 233.37M 参数。假设除 embedding 外的约 1.311B 参数全部使用 4-bit、每 128 个权重共用一个 FP16 scale，则权重数据约 `1.311B × 4.125/8 + 233.37M × 2` bytes，合计约 **1.06 GiB**。这还没计入 bias/norm、打包对齐和格式元数据，是比 0.72 GiB 纯理论下界更接近的估算。若 embedding 也量化，需按实际格式、scale 分组和 kernel 另算。[131][141][144]

该模型使用 BF16/FP16 KV 时，每 token 约需 `2 × 28 × 2 × 128 × 2 = 28,672 bytes = 28 KiB`。仅按 KV 张量理论量估算：

| 每个活动序列总 token | 每序列 KV | 8 个同长度活动序列 |
|---:|---:|---:|
| 4,096 | 112 MiB | 896 MiB |
| 8,192 | 224 MiB | 1.75 GiB |
| 16,384 | 448 MiB | 3.5 GiB |
| 32,768 | 896 MiB | 7 GiB |

若 KV 用 FP8 且支持路径确实以 1 byte/element 保存，理论 KV 约减半，还要算 scale 与实现开销。INT8/INT4 权重量化不会自动改变上表 KV 数值。RTX A4000 的 16 GB 是显卡物理容量，不等于 vLLM 能把 16 GB 全分给 KV，显示输出、CUDA context、workspace 和其他进程都会占用显存。[23][32][33][131]

**如何反推服务上限。** 若测得权重、workspace 和运行时共占 `Mfixed`，可分给 KV 的空间约为 `Mtotal × utilization - Mfixed`。用该值除以每 token KV bytes，得到理论 KV token 总预算，再除以目标并发得到平均每请求预算。这个均值并不是 `--max-model-len` 的可靠取值，因为请求长度分布和调度峰值会变化。先按目标 P95 prompt、最大生成长度、并发和留存前缀估算，再跑长度分层压测，逐步增大 `max_model_len`、`max_num_seqs` 等参数，并检查启动日志报告的 KV token capacity。[33]

`gpu_memory_utilization` 与 `kv_cache_memory_bytes` 是两种预算控制方式。vLLM v0.35.0 中显式设置 `kv_cache_memory_bytes` 会覆盖 `gpu_memory_utilization` 对 KV cache 大小的推算。因此选择一种来设定 KV 预算并检查启动日志，不要把两者相加成额外额度。其他模型和运行时显存仍要计入整卡余量。[33]

**用当前 Compose 验算配置。** 本机 `compose.yaml` 设 `--gpu-memory-utilization 0.75`、`--max-model-len 32768` 和 `--max-num-seqs 4`。BF16 KV 下每个满长序列约 896 MiB，四个同为满长序列理论需 3.5 GiB KV。vLLM 启动时需要为目标长度及调度序列留出空间。以启动日志中的 KV token capacity 和长输入压测验证配置，不要用平均请求长度替代上限检查。[33][138]

`max_num_batched_tokens` 是调度迭代可处理 token 的预算，主要影响 prefill/decode 混合与吞吐/延迟，不会凭空增加 GPU 显存。`max_num_seqs` 表示同时调度序列上限，间接影响同时活跃 KV 的需求。任何一个参数的上限都不代表负载下能稳定达到该值。需用代表性长度的请求回放并观察 OOM、抢占、KV block 使用、TTFT、TPOT 和 P95/P99。[33][36]

### 16.3 训练参数、显存与步数估算

#### 训练显存先分账

全参数 Adam 类微调的粗估常以每参数 **约 16–18 bytes** 的模型状态作初筛：低精度权重、梯度、FP32 master weights（取决于训练栈）和两组 FP32 Adam moments。具体实现有优化器、梯度与状态精度差异，所以这不是精确常数，也未包括 activation、临时 workspace、通信 buffer、碎片或保存 checkpoint 的额外空间。[6][142]

按 1.544B 参数计算，单份 BF16 权重约 2.88 GiB，全参数 Adam 状态的 16–18 B 估值约 23.0–25.9 GiB。实际数值受优化器状态精度、是否保存 FP32 master weights、梯度分片和 ZeRO stage 影响，应查具体框架配置。LoRA 冻结基座仍需为前向计算和反向激活留存显存，只是基座不产生权重梯度与优化器状态。QLoRA 的量化块还需 scale 并在计算时反量化。[130][142]

| Qwen2.5-1.5B 训练方案 | 粗略静态状态 | 还需额外预留 |
|---|---:|---|
| 全参数微调 + Adam，按 16–18 B/参数 | 约 23.0–25.9 GiB | activation、临时量、CUDA context、通信 buffer 和安全余量 |
| LoRA，Q/V，`r=16`，2.18M 可训练参数 | 仅 adapter 的参数/梯度/优化器状态按 12–18 B 约 25–37 MiB | BF16 基座约 2.88 GiB；或 4-bit 基座约 0.72 GiB 理论下界；仍需 activation、临时量和量化元数据 |

因此，16 GB RTX A4000 上全参数 Adam 微调这组 1.5B 模型，按上述估值**仅状态就超过显存**。LoRA/QLoRA 才有机会把静态状态降下来，但是否能训练仍由序列长度、micro-batch、激活重计算、框架实现和峰值 workspace 决定。QLoRA 的 4-bit 基座显存并不等于整个训练只占 4 bit/参数。[32][130][142]

**Activation 与长度的影响**。标准 attention 的部分中间量随 batch、层数、序列长度增长，未做内存高效 attention 时会有长度平方项；FlashAttention、activation checkpointing 和 fused kernel 能减少保存或搬运的中间状态，但会改变算力/显存/速度折中。先用实际模型和目标长度跑一个 micro-batch，记录完整一步训练峰值显存，再调整序列长度和梯度累积。[18][135][142]

#### batch、token 数、步数与 checkpoint

```text
global batch samples = per_device_micro_batch × gradient_accumulation_steps × data_parallel_ranks
tokens/update ≈ global batch samples × packed_sequence_length
optimizer steps/epoch ≈ ceil(training_examples / global batch samples)
training tokens ≈ optimizer_steps × tokens/update
checkpoint bytes ≈ 参数量 × 保存权重位宽 / 8 + optimizer / scheduler / RNG / metadata
```

训练 token 数需按真正进入 loss 的 token 统计。packing、padding、assistant-only loss、丢弃不完整 batch 会让“样本数 × 最大长度”与有效监督 token 数不同。梯度累积扩大有效 batch，不等价于在所有通信与数值行为上增加 GPU 数。数据并行 rank 数通常以实际 DP world size 计算，TP/PP 会分割模型但不会简单乘大 global batch。[6][122][142]

以下参数会直接改变质量、显存、训练时长或复现实验能力：

| 参数 | 粗算关系 | 记录要求 |
|---|---|---|
| `per_device_train_batch_size` / micro-batch | 直接改变单卡并行样本数和激活占用 | 固定长度下逐步增加，测峰值而非只看空闲显存 |
| `gradient_accumulation_steps` | 与 micro-batch、DP rank 相乘得到全局样本 batch | 同时报全局 batch、token/update 和 optimizer steps |
| `max_seq_length` / packing | 限制样本长度并影响 attention activation 与 KV 目标范围 | 统计长度分布、截断比例、padding 比和有效 loss token |
| `learning_rate` 与 scheduler | 决定每次优化更新幅度和随步数变化的轨迹 | 报 warmup、峰值 LR、scheduler、总步数和 optimizer |
| `num_train_epochs` / `max_steps` | 决定数据重复次数或更新上限 | 同时报告实际处理样本和 token 数，明确两者哪个优先 |
| `save_steps` / checkpoint 策略 | 影响恢复粒度、磁盘占用和 I/O | 区分只保存 adapter、权重快照和含 optimizer/RNG 的可续训 checkpoint |
| `gradient_checkpointing` | 重算部分前向激活以降低显存 | 记录是否开启及吞吐变化 |

#### 从目标质量到训练成本的估算顺序

1. **先定任务与评价集。** 设定训练/验证/测试划分及成功标准，避免只根据训练 loss 选模型。
2. **估计有效监督量。** 用 tokenizer 统计实际 assistant loss token、平均长度和 P95 长度，确定数据重复轮数。
3. **估计优化步数。** 由样本量、global batch 和 epoch/步数约束计算 optimizer steps。
4. **估计资源下界。** 分别核算基座、可训练参数状态、activation、通信和 workspace。全参数与 PEFT 用不同可训练状态账目。
5. **短程实测校准。** 跑若干步，确认显存峰值、tokens/s、loss 是否正常、checkpoint 能否恢复。
6. **按预算选择策略。** 若 OOM，依次比较更短序列、较小 micro-batch + 梯度累积、activation checkpointing、QLoRA 或更小基座。不要一开始同时改多个因素。
7. **按质量早停与保存。** 用验证集任务成功率选 checkpoint，记录基座 revision、数据快照、配置、随机种子、代码 commit 和评测版本。

显存预算只回答“能否执行”，训练步数和每步 tokens/s 回答“多久能完成”，验证集质量回答“是否值得完成”。这三种估算应分别给出。

#### 训练耗时和 checkpoint 算例

目标处理 100M 个参与 loss 的 token。假设每卡 micro-batch 为 2 条，序列长 2,048，梯度累积 8 步，DP rank 为 1。每个 optimizer update 处理 `2 × 2,048 × 8 = 32,768` token，约需 `ceil(100,000,000 / 32,768) = 3,052` 次更新。若整轮训练实测有效吞吐为 2,000 token/s，纯训练约 `100,000,000 / 2,000 = 50,000 s = 13.9 小时`。验证和 checkpoint 时间另计。实际以进入 loss 的 token 计数，并在目标序列长度上实测吞吐。

检查点也需区分制品类型。1.544B BF16 权重单份理论约 2.88 GiB，INT4 理想下界约 0.72 GiB，实际模型文件还要计量化元数据和未量化模块。保存 3 份 BF16 权重的下界约 8.63 GiB。若只保存 Q/V LoRA 的 BF16 adapter，约 1.09M 参数、2.08 MiB。可续训 checkpoint 还可能包括 optimizer、scheduler、RNG、sampler 和 trainer 状态，显著大于 adapter 文件。[121][130][137]

### 16.4 先定位瓶颈，再挑优化

| 现象 | 优先调查 | 可考虑的技术 |
|---|---|---|
| OOM / KV cache 容量低 | 权重占用、上下文、并发、运行时余量 | 更小或量化权重、降低 context/并发、KV 量化、冷块 offload |
| 首 token 慢 | 排队、长 prompt、prefill kernel、重复前缀 | chunked prefill、prefix caching、attention backend、缩短上下文 |
| token 间隔慢 | 单请求低 batch、权重带宽、长 KV 读取、低效 kernel | 权重量化、GQA/MLA 模型、推测解码、优化 attention/kernel |
| 总吞吐低且 GPU 空闲 | batch 组成、请求率、CPU/tokenization、调度预算 | continuous batching、调度参数、优化 CPU 与请求输入 |
| 高负载尾延迟差 | 长请求干扰、过量准入、队列策略 | chunked prefill、限流/排队、公平策略、按 SLO 控制负载 |
| 多卡扩展不理想 | NCCL/互连拓扑、TP 通信比例、pipeline bubble | 调整 TP/PP/EP，优先使用快互连，按阶段做 profile |
| 重复长前缀较多 | cache hit ratio、路由粘性、cache 生命周期 | prefix caching、共享 KV connector 或外部 cache |

### 16.5 生产推理参考架构

生产部署把客户端接入、模型路由、GPU 推理、模型制品、观测和容量控制分层。推理副本内可以是 Dense 或 MoE 模型，路由器依据模型标识和当前负载选一个能满足上下文、精度与 SLO 的副本。模型权重、容器镜像和配置均应固定到可追溯版本。[154][156]

```mermaid
flowchart LR
    C["客户端 / 应用"] --> E["入口网关<br/>TLS / 鉴权 / 配额 / 限流"]
    E --> R["模型路由<br/>模型能力 / 队列 / token 负载 / KV 压力"]
    R --> S["模型服务"]
    S --> V1["vLLM 副本 A<br/>GPU"]
    S --> V2["vLLM 副本 B<br/>GPU"]
    S --> V3["vLLM 副本 N<br/>GPU"]
    M["模型制品仓库<br/>revision / tokenizer / template"] --> D["节点本地缓存"]
    D --> V1
    D --> V2
    D --> V3
    V1 --> O["指标 / 日志 / traces<br/>TTFT / TPOT / queue / KV"]
    V2 --> O
    V3 --> O
    O --> H["HPA / KEDA"]
    H --> S
    H --> G["GPU 节点自动扩容"]
    G --> V1
```

| 分层 | 负责的职责 | 设计检查点 |
|---|---|---|
| API 入口 | TLS、鉴权、租户配额、请求体限制、速率限制和流式转发 | 超限请求在 GPU 入口前拒绝，超时与取消能传递到推理服务 |
| 模型路由 | 根据模型 ID、版本、LoRA、模态、上下文长度与服务负载选目标 | 检查排队、token 负载、KV 使用和模型能力，避免只看请求数 |
| 推理副本 | vLLM scheduler、batching、attention kernel、KV cache | 每个副本暴露可验证的健康状态和 vLLM 运行指标 |
| 制品分发 | 镜像、权重、tokenizer、chat template、量化配置 | 固定镜像 digest 与模型 revision，启动后校验哈希或仓库 revision |
| GPU 编排 | GPU 资源分配、节点池、故障替换、扩缩副本 | 节点可用 GPU 数与副本的 TP/EP 布局一致，预留升级和故障余量 |
| 观测与控制 | SLO、队列、KV 压力、扩容和告警 | 从客户端端到端看 TTFT、TPOT、Goodput 与错误率，按模型版本分组 | 

普通对话、长上下文、embedding、reranker 和多模态模型可按资源特征拆成不同服务池。这样能给每池设置独立显存预算、SLO、扩缩容阈值和故障域。只有在 prefill 与 decode 负载明显分化且互连、KV connector、运维能力到位时，才把 PD 分离为不同部署池。[14][156]

### 16.6 Docker 单机和多副本实践

Docker Compose 适合作为单机 GPU 服务、开发环境或小规模固定负载的部署入口。Compose 可把镜像、模型参数、端口、环境变量和持久卷放在可复现的配置中。它本身不负责跨多 GPU 节点调度、节点级故障转移或集群弹性伸缩，不能单独当作多机高可用控制平面。[154][155]

**单机推理容器建议**如下。

- 固定 vLLM 镜像 tag，生产变更时再固定 image digest；另固定模型仓库 revision、tokenizer 与 chat template。通过灰度或维护窗口更新，保留上一组镜像与配置以便回滚。[155]
- 将模型缓存放在明确的宿主机数据盘或经过验证的共享存储上。用可写卷缓存下载内容，避免容器重建时无意清空权重。启动时核对模型 revision 与本地文件，监控冷启动下载和权重加载时间。[154][155]
- 将 HF token、API key 等凭据作为运行时 secret 注入。不要写进 Dockerfile、镜像层、Compose 明文提交文件或日志。容器只暴露需要的端口和设备权限，避免 `privileged`、无关 host path 和无必要的 host network。[154]
- 配好容器共享内存。只有在应用确实依赖较大的共享内存且部署环境允许时，选择 `--ipc=host`；更严格的主机隔离可显式设置容器 `/dev/shm` 大小并验证实际模型工作负载。[155]
- 容器日志写 stdout/stderr 并由宿主机日志系统收集。健康检查应区分进程存活与模型已经加载且能接收请求。更新前确认单机有足够显存承载新旧副本并行，否则用停止旧服务后启动新服务的计划，避免 GPU OOM。[27][155]

一张 GPU 上同时启动两个完整模型实例，通常会重复加载权重并争用显存。若需同机多模型或多副本，应先按每个进程的权重、KV、workspace 和并发做加总，再判断 GPU 与软件栈是否支持 MIG 等硬件分区、是否应物理拆卡，或让一个 vLLM 实例承载更高并发。模型副本数不能脱离硬件配额单独增加。

### 16.7 Kubernetes GPU Serving 与发布策略

Kubernetes 适合多节点 GPU 资源池、弹性副本和统一发布控制。典型实现是一个 `Deployment` 管理一类模型的 serving replica，由 `Service` 提供稳定入口，Ingress 或 Gateway 承担外部接入。NVIDIA GPU Operator 可管理 GPU 驱动栈和 device plugin。device plugin 将 GPU 作为扩展资源公布给调度器，Pod 在 `resources.limits` 请求 `nvidia.com/gpu`，GPU 节点用标签、taint 和 affinity 与普通 CPU 节点分开。[162][163][165]

每个可独立扩缩的 Pod 应代表一个完整的模型副本。单机 TP 可以把多个 GPU 分配给一个 Pod；跨节点 TP/EP 则需要匹配 vLLM 的分布式执行、NCCL/互连、Pod 间发现和调度组管理。扩副本时要扩完整模型 replica 或其 worker group，不能只横向增加一部分 EP rank 便期望模型自动成为可服务副本。[152][153][162][163]

Kubernetes 上可以按组织已有的控制平面选择实现方式。原生 `Deployment + Service + HPA` 适合简单、完整副本可独立扩缩的服务。vLLM Production Stack 提供 router 与 vLLM worker 的参考部署，便于进一步接入 load-aware routing。若要跨节点 TP/PP/EP、协调多个推理引擎或独立扩缩 prefill/decode，可评估 Ray Serve LLM 与 KubeRay。选择后仍需验证 GPU placement、网络拓扑、故障恢复和升级行为，不要把框架提供的自动扩缩能力当作已满足业务 SLO。[156][157][167][168]

生产 Pod 通常还需声明 CPU、host memory、临时盘、共享内存、GPU 和模型缓存需求，并对模型服务端点配置三类探针。[159][162][163][165]

| 探针 | 用途 | 推理服务注意事项 |
|---|---|---|
| `startupProbe` | 给权重下载、CUDA 初始化、模型加载和 kernel warm-up 足够时间 | 超过窗口仍未完成才重启容器，避免大模型冷启动时被 liveness 误杀 |
| `readinessProbe` | 决定 Pod 是否加入 Service 流量 | 模型未加载完、节点 draining 或依赖服务不可用时应保持未就绪 |
| `livenessProbe` | 检测进程是否失去恢复能力 | 不应因请求队列繁忙或暂时过载而反复重启健康进程 |

用 `topologySpreadConstraints` 或 anti-affinity 尽可能把副本分散到节点与可用区。配 `PodDisruptionBudget` 限制节点维护时自愿驱逐的并发数量，并用 RollingUpdate 的 `maxSurge` 与 `maxUnavailable` 控制更新过程。GPU 不足时，`maxSurge` 会导致升级 Pod 长期 Pending，因此先检查 GPU 节点池是否有升级余量。PDB 能约束自愿驱逐，不能防止节点突然损坏，也不能替代多副本和跨故障域部署。[160][161][162]

通过 canary 或分阶段流量切换比较新旧模型。除 HTTP 错误率外，检查格式正确率、工具调用成功率、TTFT/TPOT、KV 抢占和 GPU 峰值。新版本出现回归时，把路由权重切回旧版本。要预留升级期间模型权重重复驻留的 GPU 容量，或者使用短时中断的替换发布策略并明确其服务影响。[156][162]

### 16.8 分流、扩缩容与容灾

**分流先按语义约束，再按负载选择。** 第一步过滤掉模型、模型 revision、LoRA、输入模态、上下文长度或结构化输出能力不兼容的副本。第二步在可用副本中按队列时间、等待 token 数、预计输入输出 token 成本、KV cache 使用和副本吞吐选目标。vLLM production stack 提供 load-aware router 与 prefix-aware routing 作为实现参考，生产选择还需在自己的请求分布上验证。[156][157]

如果常见请求共享长前缀，可增加稳定的 prefix affinity，把相似前缀尽量送到已有缓存的副本。缓存命中能减少重复 prefill，但粘性路由可能造成单副本热点。设置回退阈值，在排队代价超过命中收益时转发到较空闲副本。请求数相同不代表 token 工作量相同，长 prompt、长生成和工具循环需计入负载估算。[11][58][157]

**按 SLO 触发扩容。** Kubernetes HPA 可消费 CPU、内存和自定义/外部指标，KEDA 可将队列或 Prometheus 指标转换为副本数。LLM 服务常用的扩容信号包括队列等待时间、排队 token、每副本处理 token 吞吐、并发、KV block 压力和 SLO 违约率。GPU utilization 可作为诊断信号，但单独用它扩容会漏掉队列已增长但 GPU 尚未饱和的情形，也可能在短时 kernel 峰值下过度扩容。[158][164]

对每个模型服务池，先在目标 prompt/output 长度和质量设置下测量单副本满足 SLO 的持续处理速率。粗略副本数可写成：

```text
需要的 serving replicas
  ≈ ceil(峰值到达负载 / 单副本在目标 SLO 下的可持续负载)
    + 故障备用副本数
```

“负载”应选与服务成本相关的指标，例如按输入与输出加权的 token/s 或压测得到的等价请求工作量，不能把短问答与长上下文请求简单视为相同请求。节点自动扩容还要覆盖 GPU 机器启动、驱动就绪、镜像拉取、模型下载和 warm-up 时间。延迟敏感的服务通常保留处于就绪状态的最小副本数（`minReplicas`）与 GPU 节点余量，缩容采用更长稳定窗口，避免短时流量下降后立刻卸载模型。[158][164][166]

**容灾把控制面、节点和模型副本分开处理。** 至少跨故障域运行多个健康副本，入口路由器移除未就绪副本；节点或 Pod 故障时由控制器重建副本，模型从固定 revision 的制品库重新加载。对模型权重和 tokenizer 做本地缓存以缩短恢复时间，但让制品仓库保持权威来源。副本丢失时其 GPU KV cache 通常随进程一起丢失，下一次请求可重新 prefill 或从被支持的远端 KV 层恢复，不能把进程内缓存当成持久会话状态。[138][156][159][160][161]

先为服务定义 RTO（恢复目标时间）与 RPO（可接受的数据/请求丢失范围）。若对话历史由客户端或应用数据库持有，模型副本可以按无状态服务重建，但进程故障仍会中断正在生成的流。RTO 需计入检测、路由摘除、GPU 节点供给、镜像与权重拉取、模型加载和 warm-up 时间；请求重试不保证从中断的 token 位置继续。[156][159][160][166]

| 故障 | 自动恢复路径 | 主要用户影响或演练项 |
|---|---|---|
| vLLM 进程退出 | readiness 失败，控制器在有 GPU 资源的节点重建副本 | 在途流式响应中断，验证客户端退避与重新提交 |
| GPU 节点故障 | 调度器将 Pod 放到健康节点，节点自动扩容补足容量 | 若无备用 GPU，恢复时间由节点启动和权重加载主导 |
| 可用区故障 | 跨区副本与路由切换；关键业务再评估跨区域灾备 | 检查剩余区域 GPU 余量、模型制品可访问性和跨区网络 |
| 新模型版本质量回退 | canary 停止扩流，路由回滚到上个固定 revision | 验证配置、权重和 tokenizer 版本可以成组回退 |
| 模型制品仓库暂时不可用 | 已加载副本继续服务，节点本地完整缓存可供重建 | 未缓存的新节点可能无法恢复，需演练冷节点启动 |
| prefix/KV cache 服务故障 | 降级为本地缓存命中或重新 prefill | 观察 TTFT、GPU 负载和缓存恢复后回切，避免把 cache 故障升级为全服务故障 |

为每个池设置有限队列、准入控制、并发和输出上限。过载时优先排队或返回可重试状态，避免无界队列拖垮所有副本。客户端重试设置退避和随机抖动，并识别生成请求可能重复消耗算力；流式响应中断后，不能假设新请求可以从旧请求精确续写。路由、限流、超时和取消应贯穿网关到推理进程。[156][158]

持续观察客户端端到端 TTFT、TPOT、P95/P99、超时率、重试率与 Goodput，同时监控模型加载时间、GPU OOM、每副本队列与 token 速率、KV 使用/抢占、节点 GPU 可分配量和扩容事件。以故障演练验证节点丢失、模型加载失败、升级期间容量不足、网关不可达和远端 cache 不可用时，系统能否限流、回退或恢复。[28][36][156]

## 17. 对当前本机部署的映射

本项目现有记录显示主机有一张 **RTX A4000 16 GB**，服务基于 Docker 运行 vLLM，并有 Qwen2.5-1.5B-Instruct 的测试基线。[本机容量评估](显卡模型容量与性能评估.md)

对这类单卡部署，建议按以下优先顺序理解技术栈：

1. **模型权重与量化**决定可选模型规模。AWQ/GPTQ 等 W4A16 先改善权重驻留空间，量化速度需要真实测量。
2. **KV cache 与最大上下文**决定剩余显存能容纳多少 token 和同时多少请求。模型卡最大长度不能直接作为服务设置承诺。
3. **Prefill/decode 调度**影响长 prompt 对输出流畅度的干扰。先测 `max_num_batched_tokens` 和 `max_num_seqs` 对当前负载的影响。
4. **Attention backend 与 kernel**影响各阶段算子效率，需以该 GPU、驱动、容器镜像和 vLLM 版本实际选择的 backend 为准。
5. **工具调用和对话模板**决定 harness 能否正确解释模型输出。工具能否执行还依赖客户端/harness 的闭环。
6. **DP/TP/PP/EP 与 PD 分离**主要面向多 GPU 或集群。单张 GPU 无法靠并行参数创造额外显存带宽或显存容量。

此前对当前 Qwen2.5-1.5B 服务的单请求测量约为 102 token/s 中位数，测量只有三次。它适合作为当前环境的粗略基线，不代表不同模型、长上下文或并发负载的性能。候选模型的容量和速度估值见本项目的[显卡模型容量与性能评估](显卡模型容量与性能评估.md)。

### 17.1 用 Qwen2.5-1.5B 走通一次 PEFT 实验

以“按用户给的工具说明输出正确工具调用 JSON”为单一目标。仓库里模型和容器部署资料可用作推理基线，微调结果本身需要重新训练和验证，本节不把训练结果预设为已经获得。

1. **判定任务边界。** 选一组工具 schema 和输入情境，明确工具名、必需字段、允许的额外字段及成功判定。保留一组训练中未出现的任务组合，检查学生是否学会规则而不是只记住样例。
2. **整理对话样本。** 使用模型模板中的 user、assistant 工具调用、tool 返回、assistant 最终答复序列。每种工具类型都同时准备成功案例、缺字段案例、拒绝或追问案例。执行本地 harness 将调用解析成 JSON，并统计必需字段校验率。教师生成样本要通过真实解析器过滤后再进入训练集。[2][104]
3. **建立未微调基线。** 在固定的留出集上运行当前 `Qwen/Qwen2.5-1.5B-Instruct` 服务，保存输入、渲染后的模板、参数、原始输出、解析结果及成功率。这里要把“模型有没有生成协议”与“harness 有没有执行工具”分别记账。[26][32]
4. **做小规模 LoRA SFT。** 先按 §13.7 计算目标模块参数预算。针对该模型可比较 Q/V rank 16 和 Q/K/V/O rank 8 两种同量级适配方案。检查 tokenizer 与模板是否能标记助手生成区段；若无法正确掩蔽 user 和 tool 文本，就先调整数据或损失掩码，不要直接开训。[121][122][131]
5. **测试训练后制品。** 保存适配器以及精确的基座快照。加载适配器单独检查训练集和留出集，不要仅用训练损失下降判断成功。将同一用例分别送入 Transformers 测试脚本和 vLLM 服务，比较最终模板、工具名、参数 JSON 和业务成功标记。[132][133]
6. **接入 vLLM 验证。** 只在该 vLLM 版本确认支持模型适配方式、架构和 PEFT 类型后再加载。分别检查适配器发现、请求 `model` 路由、并发请求串用风险、卸载或重启行为。当前主线服务使用的工具 parser 和自动选择参数仍需启用，LoRA 只改模型参数，不会替 harness 执行任何工具。[26][33][134]
7. **比较完整结果。** 固定提示词、数据和解码参数，至少报告工具调用率、JSON/schema 通过率、最终任务成功率、拒答/误调用率、TTFT、输出 token/s、峰值显存和模型加载/切换成本。把基座快照、适配器哈希、模板、parser、容器镜像摘要一起记到发布记录。[26][28][29][119]

这组实验的诊断顺序是：格式错先查模板与标签，参数错查数据覆盖和监督掩码，调用对但任务失败查工具执行和结果回填，质量提高但延迟恶化查适配器覆盖范围与并发服务开销。若基座已稳定掌握工具规则，LoRA 不一定提高成功率，应以留出集结果决定是否发布。

## 18. 阅读路线

| 阶段 | 建议掌握内容 | 完成标准 |
|---|---|---|
| 入门 | token、chat template、Transformer、prefill/decode | 能解释文本如何变成输入 token，以及首 token 与后续 token 为什么受不同瓶颈影响 |
| 单卡推理 | 权重预算、KV cache 公式、PagedAttention、量化、指标 | 能估算模型可用性，并通过启动日志和 benchmark 验证 |
| 服务调度 | 连续批处理、chunked prefill、prefix cache、准入控制 | 能根据 TTFT、TPOT 和吞吐变化调参 |
| 多卡系统 | TP/PP/DP/EP/CP、GPU interconnect、NCCL | 能为模型容量、请求吞吐和长上下文选择并行方式 |
| 大规模服务 | PD 分离、KV 远端存储、Goodput/SLO、缓存安全 | 能判断集群架构是否值得增加复杂度 |
| 应用工程 | RAG、tool calling、structured output、微调 | 能区分模型行为、API/parser、检索和工具执行故障 |
| 模型训练 | 数据治理、预训练目标、SFT、偏好优化、RL、蒸馏 | 能区分训练数据构造、监督微调、离线偏好优化和在线强化学习 |

## 19. 术语速查

| 缩写 | 全称 | 一句话说明 |
|---|---|---|
| LLM | Large Language Model | 通过大规模训练学习语言或多模态序列分布的模型 |
| KV cache | Key-Value cache | 保存历史 attention 的 key/value，避免每个生成 step 重算过去 token |
| PagedAttention | — | 用户也常写作 PageAttention。vLLM 论文和实现使用 PagedAttention，以 block 映射管理非连续 KV cache |
| Continuous batching | Continuous batching | 每个执行迭代动态更新活动请求集合的调度方式 |
| Chunked prefill | — | 把长输入分成 token chunk 执行，控制单次 prefill 工作量 |
| Prefix caching | Automatic prefix caching | 复用重复 token 前缀已计算的 KV block |
| TTFT | Time to First Token | 从请求到第一个生成 token 的延迟 |
| TPOT | Time Per Output Token | 输出阶段的平均每 token 时间 |
| ITL/TBT | Inter-Token Latency / Time Between Tokens | 流式输出中相邻 token 的时间间隔 |
| PD disaggregation | Prefill-Decode disaggregation | 将 prefill 与 decode 放到不同实例或 GPU 池 |
| AWQ/GPTQ | Activation-aware Weight Quantization / GPTQ | 训练后低比特权重量化方法 |
| PTQ | Post-Training Quantization | 从训练后权重出发，利用校准输入确定量化参数 |
| FP8 | 8-bit floating point | 有 E4M3、E5M2 等编码，精度范围与 INT8 不同，须匹配硬件和 kernel |
| BF16 | Brain Floating Point 16 | 16-bit 浮点格式，动态范围较大、尾数位少于 FP16 |
| W4A16 | 4-bit weights / 16-bit activations | 权重用 4-bit 存储、激活通常以 16-bit 运算的量化组合 |
| NVFP4 | NVIDIA FP4 recipe | 使用块级缩放等机制的 4-bit 浮点格式，依赖特定 GPU 和运行栈 |
| QAT | Quantization-Aware Training | 训练期间模拟量化误差以适配目标格式的方法 |
| CPU offload | CPU offload | 将冷数据或模型状态从 GPU 搬到主机内存，需要 PCIe/互联传输 |
| NVMe offload | NVMe offload | 将冷数据写入 SSD 层以换取容量，回迁和随机 I/O 有延迟代价 |
| DMA | Direct Memory Access | 设备间搬运数据而尽量减少 CPU 逐字节参与的机制 |
| GDS | GPUDirect Storage | 在支持的系统中实现存储与 GPU 数据路径的技术，需要兼容硬件和软件 |
| RAG | Retrieval-Augmented Generation | 检索外部内容并将结果提供给生成模型 |
| LoRA | Low-Rank Adaptation | 通过少量低秩适配参数微调大模型 |
| SLO | Service Level Objective | 服务延迟、错误率或质量目标 |
| Context window | Context window | 单次模型调用输入与输出共用的 token 上限预算，实际可用量受服务配置和显存制约 |
| Effective context length | Effective context length | 特定任务中仍达到约定质量阈值的上下文长度 |
| Context utilization | Context utilization | 需声明分子/分母的上下文预算使用比例 |
| Prefix cache hit rate | Prefix cache hit rate | 可按查找次数或 token 数计算，必须注明口径 |
| ReAct | Reasoning and Acting | 模型推理、调用动作、接收观测并继续决策的交替模式 |
| MCP | Model Context Protocol | 应用 host/client 与工具、资源提供方 server 之间的互操作协议 |
| PEFT | Parameter-Efficient Fine-Tuning | 冻结大部分基座权重，只训练一小部分参数或新增的适配参数 |
| Adapter | Adapter module / adapter checkpoint | 可指网络中的瓶颈层，也泛指一类可插拔任务增量，需按配置辨认具体类型 |
| DoRA | Weight-Decomposed Low-Rank Adaptation | 将权重更新拆成幅值与方向处理的低秩微调方法 |
| NF4 | 4-bit NormalFloat | QLoRA 中针对近似正态分布权重设计的 4-bit 表示 |
| Model Hub | 模型仓库平台 | 托管模型文件、配置、卡片和版本；需记录仓库与快照 |
| Training run | 训练运行记录 | 关联代码、配置、数据、资源、评测和产出制品的一次可追溯实验 |
| Pretraining | 预训练 | 在大规模语料上优化通用序列目标，形成基础模型能力 |
| SFT | Supervised Fine-Tuning | 用示范输入/输出监督微调模型行为 |
| RLHF | Reinforcement Learning from Human Feedback | 以人类偏好反馈构造奖励或训练信号，再优化策略 |
| RLAIF | Reinforcement Learning from AI Feedback | 使用 AI 生成或评估反馈作为偏好/奖励信号 |
| DPO | Direct Preference Optimization | 以偏好对直接优化语言模型的离线目标 |
| GRPO | Group Relative Policy Optimization | 以同提示下多个候选的组内相对奖励构造策略更新信号 |
| Knowledge distillation | 知识蒸馏 | 用教师模型的分布、样本、轨迹或中间表示监督学生模型 |
| Data packing | 样本打包 | 将多个较短训练样本拼进定长序列以减少 padding 浪费 |
| Inference post-processing | 推理后处理 | 对模型输出解码、解析、校验、过滤或渲染的应用阶段 |
| Training checkpoint | 训练检查点 | 恢复模型、优化器、调度器、步数等训练状态的保存点，区别于仅供发布的 PEFT adapter |

## 20. 参考文献与官方资料

### 模型基础、架构与训练

1. Vaswani et al. “Attention Is All You Need.” NeurIPS 2017. [论文页面](https://proceedings.neurips.cc/paper/7181-attention-is-all-you-need)
2. Hugging Face Transformers. “Chat templates.” [官方文档](https://huggingface.co/docs/transformers/main/chat_templating)
3. Su et al. “RoFormer: Enhanced Transformer with Rotary Position Embedding.” arXiv:2104.09864. [论文](https://arxiv.org/abs/2104.09864)
4. Ainslie et al. “GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.” EMNLP 2023. [论文](https://aclanthology.org/2023.emnlp-main.298/)
5. Fedus, Zoph, and Shazeer. “Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity.” JMLR 2022. [论文](https://www.jmlr.org/papers/v23/21-0998.html)
6. Narayanan et al. “Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM.” arXiv:2104.04473. [论文](https://arxiv.org/abs/2104.04473)
7. Hu et al. “LoRA: Low-Rank Adaptation of Large Language Models.” ICLR 2022. [论文](https://arxiv.org/abs/2106.09685)
8. Ouyang et al. “Training language models to follow instructions with human feedback.” NeurIPS 2022. [论文](https://proceedings.neurips.cc/paper_files/paper/2022/hash/b1efde53be364a73914f58805a001731-Abstract-Conference.html)

### Serving、调度与显存管理

9. Yu et al. “Orca: A Distributed Serving System for Transformer-Based Generative Models.” OSDI 2022. [论文](https://www.usenix.org/conference/osdi22/presentation/yu)
10. Kwon et al. “Efficient Memory Management for Large Language Model Serving with PagedAttention.” arXiv:2309.06180. [论文](https://arxiv.org/abs/2309.06180)
11. vLLM. “Automatic Prefix Caching.” [设计文档](https://docs.vllm.ai/en/latest/design/prefix_caching/)
12. vLLM. “Optimization and Tuning.” [官方文档](https://docs.vllm.ai/en/stable/configuration/optimization/)
13. Agrawal et al. “Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve.” OSDI 2024. [论文](https://arxiv.org/abs/2403.02310)
14. vLLM. “Disaggregated Prefilling.” [官方文档](https://docs.vllm.ai/en/latest/features/disagg_prefill/)
15. Qin et al. “Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving.” FAST 2025. [论文与会议资料](https://www.usenix.org/conference/fast25/presentation/qin)
16. Zhong et al. “DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving.” OSDI 2024. [论文](https://arxiv.org/abs/2401.09670)
17. Patel et al. “Splitwise: Efficient Generative LLM Inference Using Phase Splitting.” ISCA 2024. [论文](https://www.microsoft.com/en-us/research/publication/splitwise-efficient-generative-llm-inference-using-phase-splitting/)

### GPU 内核、量化与生成加速

18. Dao et al. “FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.” NeurIPS 2022. [论文](https://arxiv.org/abs/2205.14135)
19. Dao. “FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning.” ICLR 2024. [论文](https://arxiv.org/abs/2307.08691)
20. Frantar et al. “GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers.” ICLR 2023. [论文](https://arxiv.org/abs/2210.17323)
21. Lin et al. “AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration.” MLSys 2024. [论文](https://arxiv.org/abs/2306.00978)
22. Xiao et al. “SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models.” ICML 2023. [论文](https://arxiv.org/abs/2211.10438)
23. vLLM. “Quantization.” [官方文档](https://docs.vllm.ai/en/stable/features/quantization/)
24. Leviathan, Kalman, and Matias. “Fast Inference from Transformers via Speculative Decoding.” ICML 2023. [论文](https://proceedings.mlr.press/v202/leviathan23a.html)

### 部署、接口、评测与应用

25. vLLM. “Parallelism and Scaling.” [官方文档](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/)
26. vLLM. “Tool Calling.” [官方文档](https://docs.vllm.ai/en/latest/features/tool_calling/)
27. vLLM. “OpenAI-Compatible Server.” [官方文档](https://docs.vllm.ai/en/latest/serving/openai_compatible_server/)
28. vLLM. “Metrics.” [设计文档](https://docs.vllm.ai/en/latest/design/metrics/)
29. vLLM. “Benchmark CLI.” [官方文档](https://docs.vllm.ai/en/stable/benchmarking/cli/)
30. Lewis et al. “Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.” NeurIPS 2020. [论文](https://papers.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html)
31. vLLM. “Structured Outputs.” [官方文档](https://docs.vllm.ai/en/latest/features/structured_outputs/)

### 上下文、Agent、缓存指标与互操作协议

32. Qwen Team. “Qwen2.5-1.5B-Instruct.” [Hugging Face 模型卡](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
33. vLLM. “Engine Arguments.” [v0.35.0 官方文档](https://docs.vllm.ai/en/v0.35.0/configuration/engine_args/)
34. Liu et al. “Lost in the Middle: How Language Models Use Long Contexts.” TACL 2024. [论文](https://aclanthology.org/2024.tacl-1.9/)
35. LangGraph. “Memory.” [官方文档](https://docs.langchain.com/oss/python/langgraph/add-memory)
36. vLLM. “Metrics.” [v0.35.0 官方文档](https://docs.vllm.ai/en/v0.35.0/usage/metrics/)
37. Ragas. “Available Metrics.” [官方文档](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/)
38. Es et al. “RAGAS: Automated Evaluation of Retrieval Augmented Generation.” [论文](https://arxiv.org/abs/2309.15217)
39. LangChain. “Evaluate a trace.” [LangSmith 官方文档](https://docs.smith.langchain.com/evaluation/how_to_guides/evaluate_traces)
40. Arize AI. “Phoenix.” [官方文档](https://docs.arize.com/phoenix)
41. Yao et al. “ReAct: Synergizing Reasoning and Acting in Language Models.” ICLR 2023. [论文](https://arxiv.org/abs/2210.03629)
42. LangChain. “LangChain overview.” [官方文档](https://docs.langchain.com/oss/python/langchain/overview)
43. LangChain. “LangGraph overview.” [官方文档](https://docs.langchain.com/oss/python/langgraph/overview)
44. LangChain. “Persistence.” [LangGraph 官方文档](https://docs.langchain.com/oss/python/langgraph/persistence)
45. Model Context Protocol. “Architecture.” [官方规范](https://modelcontextprotocol.io/specification/2025-06-18/architecture)
46. OWASP. “Top 10 for LLM Applications.” [官方项目](https://owasp.org/www-project-top-10-for-large-language-model-applications/)
47. OWASP GenAI Security Project. “Top 10 for Agentic Applications 2026.” [官方项目](https://genai.owasp.org/top-10-for-agentic-applications-2026/)
48. DeepSeek. “DeepSeek Harness.” [官方 GitHub 仓库](https://github.com/deepseek-ai/deepseek-harness)
49. DeepSeek Harness. “Providers.” [官方文档](https://deepseek-harness.github.io/deepseek-harness/en/guide/providers.html)
50. DeepSeek Harness. “Tool Registry and Execution Pipeline.” [官方 GitHub 文档](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/core/tools/README.md)
51. Niko1221. “Strata.” [官方 GitHub 仓库](https://github.com/Niko1221/Strata)
52. Strata. “Capabilities.” [项目文档](https://github.com/Niko1221/Strata/blob/main/docs/CAPABILITIES.md)
53. Strata. “Models.” [项目文档](https://github.com/Niko1221/Strata/blob/main/docs/MODELS.md)
54. Hugging Face. “Tokenizers.” [官方文档](https://huggingface.co/docs/transformers/main/en/fast_tokenizers)
55. LangChain. “Context engineering.” [官方概念指南](https://docs.langchain.com/oss/python/langchain/context-engineering)
56. Anthropic. “Prompt caching.” [官方文档](https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching)
57. LangGraph. “Memory.” [官方概念文档](https://langchain-ai.github.io/langgraph/concepts/memory/)
58. vLLM. “Automatic Prefix Caching.” [v0.35.0 设计文档](https://docs.vllm.ai/en/v0.35.0/design/prefix_caching/)
59. DeepSeek Harness. “Tool Schema Catalog.” [官方 GitHub 文档](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/tool-catalog.md)

### 开源推理、应用与观测项目

60. Zheng et al. “SGLang: Efficient Execution of Structured Language Model Programs.” NeurIPS 2024. [论文](https://arxiv.org/abs/2312.07104)
61. SGLang. “SGLang.” [官方 GitHub 仓库](https://github.com/sgl-project/sglang)
62. ggml-org. “llama.cpp.” [官方 GitHub 仓库](https://github.com/ggml-org/llama.cpp)
63. NVIDIA. “TensorRT-LLM.” [官方 GitHub 仓库](https://github.com/NVIDIA/TensorRT-LLM)
64. BerriAI. “LiteLLM.” [官方文档](https://docs.litellm.ai/docs/)
65. LlamaIndex. “LlamaIndex.” [官方文档](https://docs.llamaindex.ai/)
66. deepset. “Haystack.” [官方文档](https://docs.haystack.deepset.ai/)
67. Khattab et al. “DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines.” [论文](https://arxiv.org/abs/2310.03714)
68. Arize AI. “Phoenix.” [官方 GitHub 仓库](https://github.com/Arize-ai/phoenix)
69. LMCache. “LMCache.” [官方 GitHub 仓库](https://github.com/LMCache/LMCache)
70. pgvector. “Open-source vector similarity search for Postgres.” [官方 GitHub 仓库](https://github.com/pgvector/pgvector)

### 生成参数、API 与模型研发方

71. Hugging Face Transformers. “Generation strategies.” [官方文档](https://huggingface.co/docs/transformers/main/en/generation_strategies)
72. Hugging Face Transformers. “GenerationConfig.” [官方文档](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
73. vLLM. “SamplingParams.” [v0.35.0 API 文档](https://docs.vllm.ai/en/v0.35.0/api/vllm/sampling_params/)
74. Google AI for Developers. “Generate content.” [Gemini API 文档](https://ai.google.dev/gemini-api/docs/generate-content)
75. DeepSeek. “Create Chat Completion.” [官方 API 文档](https://api-docs.deepseek.com/api/create-chat-completion)
76. OpenAI. “Models” 与 Chat Completions API。 [模型文档](https://platform.openai.com/docs/models) [API 参考](https://platform.openai.com/docs/api-reference/chat)
77. Anthropic. “Models overview” 与 Messages API。 [模型文档](https://docs.anthropic.com/en/docs/about-claude/models/overview) [API 参考](https://docs.anthropic.com/en/api/messages)
78. Google AI for Developers. “Models.” [Gemini API 文档](https://ai.google.dev/gemini-api/docs/models)
79. DeepSeek. “Models & Pricing.” [官方 API 文档](https://api-docs.deepseek.com/quick_start/pricing)
80. deepseek-ai. “DeepSeek-V3.” [官方 GitHub 仓库](https://github.com/deepseek-ai/DeepSeek-V3)
81. MiniMax. “模型概览.” [官方开放平台文档](https://platform.minimax.cn/docs/guides/models-intro)
82. Moonshot AI. “Kimi API 模型列表.” [官方开放平台文档](https://platform.moonshot.cn/docs)
83. Qwen Team. “Qwen.” [官方 GitHub 组织](https://github.com/QwenLM)
84. Meta. “Meta AI Models.” [官方模型与 API 入口](https://dev.meta.ai/)
85. Mistral AI. “Models.” [官方文档](https://docs.mistral.ai/getting-started/models/)
86. Z.AI. “Quick Start.” [官方开发者文档](https://docs.z.ai/guides/overview/quick-start)
87. Volcano Engine. “方舟模型列表.” [官方模型文档](https://docs.volcengine.com/docs/ark/model-list?lang=zh)
88. Cohere. “Models.” [官方文档](https://docs.cohere.com/docs/models)
89. xAI. “Models.” [官方 API 文档](https://docs.x.ai/docs/models)

### 数据治理、预训练与后训练

90. Soldaini et al. “Dolma: an Open Corpus of Three Trillion Tokens for Language Model Pretraining Research.” [论文](https://arxiv.org/abs/2402.00159)
91. Penedo et al. “The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale.” [论文](https://arxiv.org/abs/2406.17557)
92. Weber et al. “RedPajama: an Open Dataset for Training Large Language Models.” [论文](https://arxiv.org/abs/2411.12372)
93. Tirumala et al. “D4: Improving LLM Pretraining via Document De-Duplication and Diversification.” [论文](https://arxiv.org/abs/2308.12284)
94. Hoffmann et al. “Training Compute-Optimal Large Language Models.” [论文](https://arxiv.org/abs/2203.15556)
95. DeepSeek-AI. “DeepSeek-V3 Technical Report.” [论文](https://arxiv.org/abs/2412.19437)
96. Schulman et al. “Proximal Policy Optimization Algorithms.” [论文](https://arxiv.org/abs/1707.06347)
97. Ouyang et al. “Training language models to follow instructions with human feedback.” [论文](https://arxiv.org/abs/2203.02155)
98. Rafailov et al. “Direct Preference Optimization: Your Language Model is Secretly a Reward Model.” [论文](https://arxiv.org/abs/2305.18290)
99. Bai et al. “Constitutional AI: Harmlessness from AI Feedback.” [论文](https://arxiv.org/abs/2212.08073)
100. Shao et al. “DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.” [论文](https://arxiv.org/abs/2402.03300)
101. Hinton, Vinyals, and Dean. “Distilling the Knowledge in a Neural Network.” [论文](https://arxiv.org/abs/1503.02531)
102. Gu et al. “MiniLLM: On-Policy Distillation of Large Language Models.” [论文](https://arxiv.org/abs/2306.08543)
103. Hsieh et al. “Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes.” [论文](https://arxiv.org/abs/2305.02301)
104. DeepSeek-AI. “DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.” [论文](https://arxiv.org/abs/2501.12948)

### 模型平台与参数高效微调

105. Hugging Face. “Hugging Face Hub documentation.” [官方文档](https://huggingface.co/docs/hub/index)
106. Hugging Face Hub. “Model Cards and Dataset Cards.” [模型卡文档](https://huggingface.co/docs/hub/model-cards)；[数据集卡文档](https://huggingface.co/docs/hub/datasets-cards)
107. Hugging Face Hub. “Gated models.” [官方文档](https://huggingface.co/docs/hub/models-gated)
108. Hugging Face Hub. “Download files and repositories.” [官方文档](https://huggingface.co/docs/huggingface_hub/guides/download)
109. Hugging Face. “Documentation.” [官方工具文档入口](https://huggingface.co/docs)
110. Hugging Face Hub. “Inference Providers and Inference Endpoints.” [Inference Providers](https://huggingface.co/docs/inference-providers/index)；[Inference Endpoints](https://huggingface.co/docs/inference-endpoints/index)
111. Hugging Face TRL. “SFT Trainer” 与 “DPO Trainer.” [SFT 文档](https://huggingface.co/docs/trl/en/sft_trainer)；[DPO 文档](https://huggingface.co/docs/trl/en/dpo_trainer)
112. Hugging Face. “Safetensors documentation.” [官方文档](https://huggingface.co/docs/safetensors/index)
113. ModelScope. “ModelScope.” [官方仓库](https://github.com/modelscope/modelscope)
114. ModelScope. “ms-swift.” [官方仓库](https://github.com/modelscope/ms-swift)
115. Kaggle. “KaggleHub.” [官方仓库](https://github.com/Kaggle/kagglehub)
116. NVIDIA. “NGC Catalog User Guide.” [官方文档](https://docs.nvidia.com/ngc/latest/ngc-catalog-user-guide.html)
117. Ollama. “qwen2.5:1.5b Library entry.” [官方条目](https://ollama.com/library/qwen2.5:1.5b)
118. GitHub. “About repositories.” [官方文档](https://docs.github.com/en/repositories/creating-and-managing-repositories/about-repositories)
119. MLflow. “Tracking” 与 “Model Registry.” [Tracking](https://mlflow.org/docs/latest/ml/tracking/)；[Model Registry](https://mlflow.org/docs/latest/ml/model-registry/)
120. Hugging Face PEFT. “PEFT documentation.” [官方文档](https://huggingface.co/docs/peft/index)
121. Hugging Face PEFT. “LoRA.” [官方指南](https://huggingface.co/docs/peft/en/developer_guides/lora)
122. Hugging Face TRL. “Supervised Fine-Tuning Trainer.” [官方文档](https://huggingface.co/docs/trl/en/sft_trainer)
123. Houlsby et al. “Parameter-Efficient Transfer Learning for NLP.” ICML 2019. [论文](https://proceedings.mlr.press/v97/houlsby19a.html)
124. Lester et al. “The Power of Scale for Parameter-Efficient Prompt Tuning.” EMNLP 2021. [论文](https://aclanthology.org/2021.emnlp-main.243/)
125. Liu et al. “GPT Understands, Too.” arXiv:2103.10385. [论文](https://arxiv.org/abs/2103.10385)
126. Li and Liang. “Prefix-Tuning: Optimizing Continuous Prompts for Generation.” ACL 2021. [论文](https://aclanthology.org/2021.acl-long.353/)
127. Liu et al. “Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning.” NeurIPS 2022. [论文](https://arxiv.org/abs/2205.05638)
128. Zhang et al. “AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning.” ICLR 2023. [论文](https://arxiv.org/abs/2303.10512)
129. Liu et al. “DoRA: Weight-Decomposed Low-Rank Adaptation.” ICML 2024. [论文](https://arxiv.org/abs/2402.09353)
130. Dettmers et al. “QLoRA: Efficient Finetuning of Quantized LLMs.” NeurIPS 2023. [论文](https://arxiv.org/abs/2305.14314)
131. Qwen Team. “Qwen2.5-1.5B-Instruct configuration.” [官方模型仓库文件](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/config.json)
132. Hugging Face Transformers. “Qwen2 modeling implementation.” [官方源代码](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2/modeling_qwen2.py)
133. Hugging Face PEFT. “Checkpoint format” 与 “Checkpoint conversion.” [格式文档](https://huggingface.co/docs/peft/en/developer_guides/checkpoint)；[转换文档](https://huggingface.co/docs/peft/en/developer_guides/checkpoint#convert-the-peft-checkpoint-format)
134. vLLM. “LoRA Adapters.” [官方文档](https://docs.vllm.ai/en/v0.35.0/features/lora/)
135. PyTorch. “Performance Tuning Guide.” [官方文档](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
136. Hugging Face Hub. “Cache management.” [官方文档](https://huggingface.co/docs/huggingface_hub/guides/manage-cache)
137. Hugging Face Transformers. “Trainer checkpoint saving.” [官方文档](https://huggingface.co/docs/transformers/en/main_classes/trainer)

### 数值格式、量化与内存预算

138. vLLM. “KV Offloading Connector Usage.” [v0.35.0 官方文档](https://docs.vllm.ai/en/v0.35.0/features/kv_offloading_usage/)
139. Google Cloud. “Bfloat16: The secret to high performance on Cloud TPUs.” [官方技术说明](https://cloud.google.com/blog/products/ai-machine-learning/bfloat16-the-secret-to-high-performance-on-cloud-tpus)
140. NVIDIA Transformer Engine. “FP8 Primer.” [官方文档](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/fp8_primer.html)
141. Hugging Face Transformers. “Bitsandbytes quantization.” [官方文档](https://huggingface.co/docs/transformers/en/quantization/bitsandbytes)
142. DeepSpeed. “ZeRO Tutorial.” [官方文档](https://www.deepspeed.ai/tutorials/zero/)
143. Hugging Face Transformers. “KV cache strategies.” [官方文档](https://huggingface.co/docs/transformers/en/kv_cache)
144. Jacob et al. “Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference.” CVPR 2018. [论文](https://openaccess.thecvf.com/content_cvpr_2018/html/Jacob_Quantization_and_Training_CVPR_2018_paper.html)
145. NVIDIA TensorRT. “Working with Quantized Types.” [官方文档](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-with-quantized-types.html)
146. vLLM. “Quantization.” [v0.35.0 官方文档与硬件支持矩阵](https://docs.vllm.ai/en/v0.35.0/features/quantization/)

### MoE、稀疏路由与专家并行

147. Lepikhin et al. “GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding.” [论文](https://arxiv.org/abs/2006.16668)
148. Fedus, Zoph, and Shazeer. “Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity.” [论文](https://arxiv.org/abs/2101.03961)
149. Jiang et al. “Mixtral of Experts.” [论文](https://arxiv.org/abs/2401.04088)
150. DeepSeek-AI. “DeepSeek-V3 Technical Report.” [论文](https://arxiv.org/abs/2412.19437)
151. NVIDIA Megatron Core. “Mixture of Experts.” [官方开发文档](https://docs.nvidia.com/megatron/moe)
152. vLLM. “Expert Parallel Deployment.” [官方文档](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/)
153. vLLM. “Expert Parallel Deployment, Expert Parallel Load Balancer.” [官方文档](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/#expert-parallel-load-balancer-eplb)

### 生产部署、Kubernetes 与弹性扩缩容

154. Docker. “Use Compose in production.” [官方文档](https://docs.docker.com/compose/how-tos/production/)
155. vLLM. “Using Docker.” [官方部署文档](https://docs.vllm.ai/en/latest/deployment/docker/)
156. vLLM. “Production Stack.” [官方集成文档](https://docs.vllm.ai/en/latest/deployment/integrations/production-stack/)
157. vLLM Production Stack. “Load-aware routing.” [官方用例文档](https://docs.vllm.ai/projects/production-stack/en/latest/use_cases/loadaware-routing.html)
158. Kubernetes. “Horizontal Pod Autoscaling.” [官方文档](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/)
159. Kubernetes. “Configure Liveness, Readiness and Startup Probes.” [官方文档](https://kubernetes.io/docs/concepts/workloads/pods/probes/)
160. Kubernetes. “Pod Disruptions.” [官方文档](https://kubernetes.io/docs/concepts/workloads/pods/disruptions/)
161. Kubernetes. “Pod Topology Spread Constraints.” [官方文档](https://kubernetes.io/docs/concepts/scheduling-eviction/topology-spread-constraints/)
162. Kubernetes. “Deployments.” [官方文档](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/)
163. NVIDIA. “GPU Operator.” [官方文档](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/)
164. KEDA. “Prometheus Scaler.” [官方文档](https://keda.sh/docs/latest/scalers/prometheus/)
165. Kubernetes. “Device Plugins.” [官方文档](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/)
166. Kubernetes Autoscaler. “Cluster Autoscaler FAQ.” [官方仓库文档](https://github.com/kubernetes/autoscaler/blob/master/cluster-autoscaler/FAQ.md)
167. Ray. “Serving LLMs.” [Ray Serve LLM 官方文档](https://docs.ray.io/en/latest/serve/llm/index.html)
168. Ray. “Deploy Ray Serve on Kubernetes.” [KubeRay/RayService 官方文档](https://docs.ray.io/en/latest/serve/production-guide/kubernetes.html)

### 引文与版本说明

本文引用编号用于将正文概念对应到文末来源。论文用于解释技术原理和研究结果，官方文档用于描述相应项目目前公开的接口与实现方向。官方文档采用滚动更新版本，某项能力是否适用于当前容器，应以实际安装的 vLLM 版本、启动日志和模型支持矩阵为准。

模型提供商目录与 API 支持会随时间调整。第 12.7 节按 2026 年 12 月 15 日整理组织和产品家族，不把列表视为实时可用性、性能或市场份额排名。选型前应复核对应官方目录、型号 ID、许可、区域、价格和退役公告。
