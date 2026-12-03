---
title: FlashMLA：把注意力算到硬件上限的 95%
summary: 从四行 PyTorch 出发，看一个稀疏注意力算子怎样在昇腾 950 上被设计出来。先算账，再定结构，最后排流水线。
date: 2026-12-02
series: 读懂 DeepSeek 昇腾开源栈
part: 3
art: attention
---

FlashMLA 是 DeepSeek 的注意力算子库。它只做一件事：把 attention 这一步在芯片上算到最快。它同时支持 NVIDIA 的 SM100 系列 GPU 和华为昇腾 950 NPU。

这个仓库里最值得读的不是代码，而是一篇[技术文档](https://github.com/deepseek-ai/FlashMLA/blob/main/docs/20260930-ascend-prefill-deep-dive-zh.md)。作者把昇腾上这个算子的设计过程原原本本写了出来：遇到什么限制，算了什么账，为什么选这个方案不选那个。这篇文章就是带着你把它读一遍。

你需要上一篇的硬件知识：CUBE、VECTOR、UB、L0C、MTE2、FixPipe 这几个名字是什么。如果忘了，回去看一眼那张数据通路图就行。

## 这篇的概念拓扑

<div class="figure">
<div class="figure-title">概念拓扑</div>
<div class="topo-row"><span class="pill known">标准 attention</span><span class="arr">→</span><span class="pill new">MLA：KV 只存一份低维向量</span><span class="arr">→</span><span class="pill new">稀疏注意力：只看 Top-K 个</span><span class="arr">→</span><span class="pill new">算子要算的四行</span></div>
<div class="topo-row"><span class="pill known">softmax</span><span class="arr">→</span><span class="pill new">online softmax：分块算</span><span class="arr">→</span><span class="pill new">skip-scale</span></div>
<div class="topo-row"><span class="pill known">AI Core 结构（第 2 篇）</span><span class="arr">→</span><span class="pill new">四个设计决策</span><span class="arr">→</span><span class="pill new">流水线</span><span class="arr">→</span><span class="pill new">几个具体技巧</span><span class="arr">→</span><span class="pill new">结果</span></div>
<div class="legend"><span><span class="pill known">虚线</span>已经会的</span><span><span class="pill new">橙色</span>这篇讲</span></div>
</div>

## 从标准 attention 到 MLA

先写下你熟悉的版本。单个头，不考虑 mask：

```python
P = Q @ K.T * scale        # 每个 query 对每个 key 打分
S = softmax(P, dim=-1)     # 分数变成权重
O = S @ V                  # 按权重把 value 加起来
```

标准的多头注意力里，每个头有自己的 K 和 V。64 个头，KV cache 里每个 token 就要存 64 份 K 和 64 份 V。

**MLA**（Multi-head Latent Attention，多头潜变量注意力）是 DeepSeek 从 V2 开始用的变体。它的想法是：这 64 份 K 和 V 其实都是从同一个隐藏状态投影出来的，信息高度重复。那就只存一份低维的"潜变量"，各个头共用。

落到算子的接口上，MLA 是这个形状：

- Q 有 64 个头，每个头 512 维。
- KV 只有 1 个头，每个 token 一个 512 维向量。K 和 V 是同一个向量。

所以 KV cache 里每个 token 只有 512 个数。上一篇算过，FP8 存下来是 528 字节。这就是 MLA 的意义：**每个 token 只存一份，而不是每个头各存一份**。KV cache 是推理时最占内存的东西，它小了，同样的显存就能装下更长的上下文和更多的用户。

## 稀疏注意力：只看最相关的 512 个

V4.1 的上下文可以到一百万 token。标准 attention 里，每个 query 要和前面所有 token 算一遍，一百万个就是一百万次点积再加一百万项的加权和。这个成本随上下文长度线性增长，长上下文下难以承受。

**DSA**（DeepSeek Sparse Attention，稀疏注意力）的做法分两步：

1. 先用一个很便宜的小模块（叫 indexer）给所有 token 粗略打分，选出分数最高的 K 个。V4.1 里 K 是 512。
2. 正式的 attention 只在这 512 个 token 上算。

第一步虽然还是要扫一遍所有 token，但 indexer 很小，头少、维度低、可以用低精度。第二步才是贵的，而它的成本从"和上下文长度成正比"变成了固定的 512。

FlashMLA 负责的是第二步。它收到的输入除了 Q 和 KV，还有一张 `indices` 表，写着每个 query 该看哪 512 个 token。

## 算子要算的四行

把上面两节合起来，这个算子对单个 query token 要做的事，文档里写成了四行：

```python
kv  = KV.index_select(indices, dim=0)   # [topk, 512] 按表挑出 token
P   = Q @ kv.T                          # [64, topk]  64 个头打分
S   = softmax(P * sm_scale, dim=-1)     # [64, topk]
out = S @ kv                            # [64, 512]
```

数学上很简单。难点全在第一行：`index_select`。

这 512 个 token 散落在显存的各个位置，不连续。上一篇说过，硬件喜欢连续的大块搬运，讨厌零散的小块。稠密 attention 可以一次搬一大段 KV，稀疏 attention 要一个 token 一个 token 地去捡。这个"捡"的动作叫 gather，它是这个算子大部分设计难题的来源。

## 前置知识：online softmax

还有一个问题。512 个 token 的 KV 是 512 × 512 个数，片上的小存储一次放不下。只能分块处理，比如每次 64 个 token。

但 softmax 需要全局信息。分母是所有 512 个分数的指数和，只看到前 64 个时还不知道它是多少。

FlashAttention 提出的 **online softmax** 解决这个问题。思路是边算边修正：

```python
m, l, acc = -inf, 0, 0            # 当前最大值、指数和、输出累加器
for block in blocks:              # 每块 64 个 token
    P = Q @ K_block.T
    m_new = max(m, P.max())
    # 之前累加的结果是按旧的最大值 m 缩放的，统一改成按 m_new 缩放
    acc = acc * exp(m - m_new)
    l   = l   * exp(m - m_new)
    S   = exp(P - m_new)          # 减去最大值是为了数值稳定
    acc += S @ V_block
    l   += S.sum()
    m = m_new
out = acc / l                     # 最后统一除以分母
```

关键是中间那两行"改缩放"。每来一块，如果发现了更大的分数，就把之前累加的结果乘一个系数，补偿回来。这样一遍扫完，结果和一次性算 softmax 完全一样。

FlashMLA 在这上面加了一个小优化，叫 **skip-scale**。它维护两个最大值：真正的最大值，和当前用来缩放的最大值。只有当两者差距超过一个阈值（取 6）时才去改缩放。大多数块不会触发，那两行乘法就省掉了。

记住 skip-scale，它在昇腾上比在 GPU 上重要得多，原因下面会讲。

## 四个设计决策

文档最精彩的部分在这里。作者没有直接开始写代码，而是先问了四个问题，每个都靠算账来回答。

### 一、每个 AI Core 负责多少个头

Q 有 64 个头。一个 AI Core 一次处理几个头合适？16 个、32 个，还是 64 个？

上一篇说过，要先判断算子卡在算力还是搬运。作者真的写了一段 Python 来算。对每种配置，分别算出"CUBE 做完矩阵乘需要多少个周期"和"把数据搬进搬出需要多少个周期"：

| 每核处理的头数 | 矩阵乘周期 | 搬运周期 | 谁是瓶颈 |
|---|---|---|---|
| 16 | 2048 | 5883 | 搬运，CUBE 大半时间在等 |
| 32 | 4096 | 6229 | 搬运 |
| 64 | 8192 | 6921 | 两边大致平衡，算力略紧 |
| 128 | 16384 | 8305 | 算力 |

（表里是 topk 取 512 的情况。）

道理是这样的：512 个 KV token 不管给几个头用，都只需要搬一次。头越多，这一次搬运被分摊得越薄。所以头数太少时，CUBE 吃不饱。

到 64 个头，两边基本持平。再往上到 128，CUBE 的输出存储 L0C 会被结果完全占满（128 × 512 个 FP32 正好 256 KB），没有腾挪的余地。于是结论是 **64 个头**。

### 二、输出累加器放在哪

online softmax 里有一步 `acc = acc * 系数`。但上一篇的约束表里写着：L0C 上的数据不能原地乘一个数。

两条路。一条是累加器留在 CUBE 一侧，需要缩放时搬到 VECTOR 那边乘完再送回来。但送回 CUBE 的唯一方式是做一次矩阵乘（乘一个单位矩阵），白白占用最贵的算力。另一条是把累加器直接放在 VECTOR 一侧的 UB 上，CUBE 每算完一小段就把结果搬过来加上去。

作者选了第二条：**累加器放在 UB**。

这也解释了为什么 skip-scale 在这里特别有价值。每跳过一次缩放，就少一次从 L0C 经 FixPipe 搬到 UB 的操作，而 FixPipe 正是一条很窄的通道。

### 三、一个 CUBE 配一个助手够不够

每个 AI Core 有两个 VECTOR Core。如果这个算子只用一个就够，另一个可以腾出来干别的活，整体利用率更高。

作者分析后的答案是不够，理由有三条，每条对应一个硬件上限：

- **搬运请求队列。** 一个 VECTOR Core 最多同时挂 16 个 MTE2 请求。要捡的 token 太多，一个队列发不过来。
- **反量化速度。** decode 时 KV 是 FP8 或 FP4 存的，要先还原成 BF16 才能送进 CUBE。实测一个 VECTOR Core 还原的速度跟不上 CUBE 消耗的速度。
- **FixPipe 带宽。** 作者列了一个不等式：一块的矩阵乘要 `块大小 × 16` 个周期，把结果搬出来要 `1024 + 块大小 × 2` 个周期。要让搬运不拖后腿，块大小得超过 73。块一大，前两个问题又更严重。

所以结论是 **一个 CUBE 配两个 VECTOR**，两个助手分摊搬运、反量化、softmax 这些杂活。

### 四、格式转换在哪做

CUBE 要求输入是 NZ 排布，显存里的 KV 是普通的按行排布。正常情况下，可以在搬运途中顺路转掉。但那只对连续的大块有效，一个 token 一个 token 地捡时用不上。

作者试过一个取巧的办法，让搬运单元在写入时直接按 NZ 的间隔摆放。实验发现，硬件只在"源和目的地都连续"时才会合并访存请求，这种摆法导致带宽利用率很低。

最后的做法是老实走一趟中转：**先把 KV 搬到 UB，由 VECTOR Core 转成 NZ 排布，再送去 L1。**

四个问题答完，算子的骨架就定了：每核 64 个头，一个 CUBE 配两个 VECTOR，累加器在 UB，KV 经 UB 中转。

## 流水线：让 CUBE 一刻不停

骨架定了，接下来是排班。目标只有一个：CUBE 上的矩阵乘单元时时刻刻都有活干。

对每一块 KV，CUBE 要做两次矩阵乘：先算分数 `P = Q @ K.T`，再算输出 `O += S @ V`。但两者之间隔着一个 softmax，那是 VECTOR 的活，需要时间。如果 CUBE 算完 P 就停下来等 S，算力就浪费了。

办法是把第二个矩阵乘推迟一拍：

<div class="figure">
<div class="figure-title">CUBE 一侧的节拍（方括号里是块的编号）</div>
<div class="flow">
<div class="step hl"><b>P[i]</b>Q @ K[i]</div><span class="arr">→</span>
<div class="step"><b>O[i-1]</b>S[i-1] @ V[i-1]</div><span class="arr">→</span>
<div class="step hl"><b>P[i+1]</b>Q @ K[i+1]</div><span class="arr">→</span>
<div class="step"><b>O[i]</b>S[i] @ V[i]</div><span class="arr">→</span>
<div class="step hl"><b>P[i+2]</b>…</div>
</div>
<div class="figure-note">算完 P[i] 之后，CUBE 不等，转头去算上一块的输出。这段时间（约 1024 个周期）正好让 VECTOR 把 P[i] 搬出来、做 softmax、再把 S[i] 送回去。</div>
</div>

VECTOR 一侧更复杂。它要提前很多拍做准备：当 CUBE 在算第 i 块时，VECTOR 已经在读第 i+5 块的索引、发起第 i+5 块的搬运、转换第 i+3 块的格式了。整条线像工厂里的传送带，每个工位处理的是不同阶段的半成品。

排班之所以难，是因为上一篇提过的那条约束：每条硬件管线里的操作严格按发出的顺序执行。某一步等的条件没满足，它后面排着的操作全都动不了。所以操作发出的先后顺序要反复推敲。

## 几个具体技巧

骨架和流水线之外，文档还列了一些小技巧。每一个都对着一条具体的硬件限制。

**gather2：一次捡两个。** MTE2 的队列只有 16 个位置。作者发现一次搬运请求可以设置"连搬两段，两段之间隔多远"。于是让一个请求搬两个 token，间隔就是这两个 token 在显存里的地址差。请求数直接减半。块大小取 64，两个 VECTOR Core 各负责 32 个 token，每个发 16 个请求，正好把队列填满。

**KV cache 的排布跟着硬件改。** 老版本的格式里，一个块先放所有 token 的数据，再放所有 token 的 scale。这样读一个 token 要搬两次。新格式把每个 token 的数据和 scale 紧挨着放，一次搬齐。这就是那个 528 字节（512 数据加 16 scale）排布的由来。它也是 9 月 30 日那次更新和旧版本不兼容的原因之一。

**L1 的两个 bank 都用上。** L1 分成两半，各有各的读写带宽。作者把每个张量都切成两份，分放两边，让两个 bank 同时出力。

**控制代码体积。** 指令缓存很小，代码一大就会频繁换入换出。所以循环不展开，改用硬件循环指令；函数内联也要克制。

这些技巧单看都不起眼。但它们说明一件事：到了这个层面，数据格式、块大小这些看起来属于"上层"的决定，其实是被硬件的队列深度、通道宽度这些数字倒推出来的。

## 结果

| 算子 | 昇腾 950 | 占硬件上限 | NVIDIA B200 |
|---|---|---|---|
| 稀疏 prefill（9 月 30 日） | 410 TFLOPS | 95% | 1350 TFLOPS |
| 稀疏 prefill（11 月 26 日更新） | 425 TFLOPS | 98.5% | |
| 稀疏 decode（9 月 30 日） | 360 TFLOPS | 83% | 1024 TFLOPS |
| 稀疏 decode（11 月 26 日更新） | 372 TFLOPS | 86.1% | |
| 融合算子 prefill / decode | 406 / 350 TFLOPS | | 1460 / 950 TFLOPS |

decode 比 prefill 低，是因为多了反量化这一步，VECTOR 的负担更重。

融合算子把 attention 前后的小操作（给 Q 加位置编码 RoPE、给输出加共轭的 RoPE、把输出转成 FP8）都吞进一个算子，速度几乎不掉。它的 FP8 输出可以直接喂给下一步的矩阵乘，中间不再经过 BF16。

有几点要如实说明：

- 这些数字都是项目方自己测的。
- 稠密注意力（MHA）的前向和反向算子目前只有 CUDA 版，昇腾上没有。
- 仓库只支持 V4.1，旧模型和 NVIDIA 上一代的 Hopper 架构（H100、H800）都已移除。

## 这篇真正想让你带走的

具体的数字和名字会过时。值得留下的是这套工作方法，它换一块芯片、换一个算子照样适用：

<div class="takeaway">
<h3>写算子的三步</h3>
<ul>
<li><b>先算账。</b>列出计算量和搬运量，对照硬件每一条通道的上限，找出谁先到顶。</li>
<li><b>再定结构。</b>根据账面结果决定大的切分：一个核管多少、谁配合谁、中间结果放哪。</li>
<li><b>最后排流水。</b>让最贵的那个部件永远不空转，其他操作围着它提前或推后。</li>
</ul>
</div>

下一篇离开单张卡，看多张卡之间的事。

## 资料来源

- [Ascend Sparse Attention Forward 算法与优化技术简析](https://github.com/deepseek-ai/FlashMLA/blob/main/docs/20260930-ascend-prefill-deep-dive-zh.md)（本文的主体，四个设计决策、流水线和技巧都出自这里）
- [FlashMLA README](https://github.com/deepseek-ai/FlashMLA)（接口、KV cache 格式、性能数字、更新日志）
- [DeepSeek-V4.1-Flash 论文](https://arxiv.org/abs/2609.19969)（indexer 和 Top-K 的配置）
- [FlashAttention](https://github.com/Dao-AILab/flash-attention)（online softmax 的出处）

online softmax 那段代码是我为了讲清思路写的简化版，省略了多头和 skip-scale 的细节，不是仓库里的实现。
