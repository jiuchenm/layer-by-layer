---
title: 一次请求的旅程：大模型推理到底在算什么
summary: 读 DeepSeek 昇腾开源栈之前，先把 prefill、decode、KV cache 这几个词弄明白，再看三个仓库各自站在哪一层。
date: 2026-12-02
series: 读懂 DeepSeek 昇腾开源栈
part: 1
art: journey
---

2026 年 9 月 30 日，DeepSeek 开源了一批面向华为昇腾 950 芯片的基础库。11 月底，它又放出了自己线上在用的推理框架 DeepInfer。这个系列读其中三个仓库：

- [DeepInfer](https://github.com/deepseek-ai/DeepInfer)：推理框架，负责把模型跑成一个服务。
- [FlashMLA](https://github.com/deepseek-ai/FlashMLA)：注意力算子库，负责把 attention 这一步算快。
- [DeepEP-Ascend](https://github.com/deepseek-ai/DeepEP-Ascend)：通信库，负责让几十张卡一起算一个模型。

直接打开它们的 README，会撞上一堵术语墙：prefill、decode、KV cache、EP、DP、TFLOPS、CUBE Core。每个词背后都是一小块知识，缺一块，后面就读不下去。

所以这一篇先不碰昇腾，也不碰任何一行内核代码。它只回答一个问题：**用户发来一句话，到模型回完这句话，机器到底算了什么。** 这个问题想清楚了，后面四篇里的每个优化，你都能说出它在省哪一笔开销。

## 这篇的概念拓扑

每篇文章开头都会有这样一张图。虚线框是我假设你已经会的，橙色是这篇要讲的，米色是后面的文章再讲的。箭头的意思是"先懂左边，才能懂右边"。

<div class="figure">
<div class="figure-title">概念拓扑</div>
<div class="topo-row"><span class="pill known">Transformer 前向</span><span class="arr">→</span><span class="pill new">自回归生成</span><span class="arr">→</span><span class="pill new">KV cache</span><span class="arr">→</span><span class="pill new">prefill 与 decode</span><span class="arr">→</span><span class="pill new">TTFT 与 TPS</span></div>
<div class="topo-row"><span class="pill known">batch</span><span class="arr">→</span><span class="pill new">为什么 decode 要攒很多用户</span><span class="arr">→</span><span class="pill new">一张卡放不下</span><span class="arr">→</span><span class="pill later">多卡并行（第 4、5 篇）</span></div>
<div class="topo-row"><span class="pill new">全栈地图</span><span class="arr">→</span><span class="pill later">芯片与算子（第 2 篇）</span><span class="arr">→</span><span class="pill later">FlashMLA（第 3 篇）</span><span class="arr">→</span><span class="pill later">DeepEP（第 4 篇）</span><span class="arr">→</span><span class="pill later">DeepInfer（第 5 篇）</span></div>
<div class="legend"><span><span class="pill known">虚线</span>已经会的</span><span><span class="pill new">橙色</span>这篇讲</span><span><span class="pill later">米色</span>后面讲</span></div>
</div>

## 先和扩散模型比一下

如果你训练过扩散模型，可以拿它当参照物。

扩散模型的推理是固定步数的。比如采样 30 步，每一步把整张图（或整个 latent）送进网络，出来一张稍微干净一点的图。30 步走完，结果就有了。步数是你事先定好的，和图的内容无关。

语言模型的推理不是这样。它一次只吐一个 token（可以粗略理解成一个字或半个词）。吐出来的 token 要接到输入的末尾，再送进网络，才能得到下一个。这个过程叫**自回归**。

两者的差别带来两个后果：

1. 语言模型的步数等于输出长度。回答 1000 个 token，就要走 1000 步。
2. 每一步的输入都比上一步长一点。第 1000 步的输入，是全部提示词加上前面 999 个输出。

第二点是麻烦的来源。如果每一步都老老实实把整个序列重新算一遍，第 1000 步的计算量就是第 1 步的很多倍，大部分是重复劳动。

## KV cache：把算过的东西留下来

回忆一下 attention 的计算。对序列里的每个 token，每一层都会算出三个向量：query、key、value。新 token 要做的事，是拿自己的 query 去和前面所有 token 的 key 做点积，得到权重，再按权重把它们的 value 加起来。

语言模型用的是因果注意力：一个 token 只能看它前面的 token，看不到后面的。这带来一个很好的性质：

> 前面那些 token 的 key 和 value，不会因为后面多了新 token 而改变。

既然不变，就不用重算。把每一层、每个 token 的 key 和 value 存下来，新 token 来的时候直接读。这块存下来的东西就叫 **KV cache**。

有了它，每一步只需要对"新来的那一个 token"做前向计算。代价是内存：序列越长、层数越多，要存的就越多。

<div class="aside">
<p><b>一个量级感。</b>在 FlashMLA 现在的格式里，DeepSeek-V4.1 每个 token 的一份主 KV 占 528 字节（FP8 精度，第 2 篇会讲 FP8）。一百万 token 的上下文，一份就是大约 0.5 GB。模型有很多层，线上同时有很多用户，所以 KV cache 怎么压缩、放在哪里、能不能跨请求复用，是整个推理系统设计的中心问题之一。</p>
</div>

记住这句话，它在后面会反复出现：**KV cache 是用内存换计算。**

## 一次请求分成两段：prefill 和 decode

有了 KV cache，一次请求自然地分成两个阶段。

<div class="figure">
<div class="figure-title">一次请求的两个阶段</div>
<div class="flow">
<div class="step"><b>请求进来</b>提示词有 N 个 token</div><span class="arr">→</span>
<div class="step sky"><b>prefill</b>N 个 token 一次送进模型，算出它们的 KV cache，顺便得到第 1 个输出 token</div><span class="arr">→</span>
<div class="step olive"><b>decode</b>每步只算 1 个新 token，读 KV cache，再把自己的 KV 追加进去。重复到结束</div><span class="arr">→</span>
<div class="step"><b>回答完成</b></div>
</div>
</div>

**prefill**（预填充）处理的是用户发来的提示词。这些 token 是已知的，可以一次性并行算完，像训练时的一次前向。它的产物是 KV cache 和第一个输出 token。

**decode**（解码）是一个字一个字往外吐的阶段。每一步的计算量很小，但要走很多步，而且步与步之间不能并行。

这两段的"形状"差别很大，值得列出来对比：

| | prefill | decode |
|---|---|---|
| 每步处理多少 token | 很多（几千到几十万） | 每个用户 1 个（或几个） |
| 矩阵乘法的大小 | 大，芯片的算力能吃满 | 小，时间多花在读写内存和通信上 |
| 用户感受到的指标 | 首字延迟 TTFT | 出字速度 TPS |
| 更像什么 | 训练时的一次前向 | 一个高频的小循环 |

两个指标解释一下：

- **TTFT**（time to first token）：从发出请求到看见第一个字的时间。主要由 prefill 决定。
- **TPS**（tokens per second）：每秒吐多少个 token。主要由 decode 决定。它的倒数叫 TBT（两个 token 之间的间隔）。

因为形状不同，适合它们的硬件配置和并行方式也不同。所以大规模的系统会把两段拆开，放在不同的机器上跑，这叫 **prefill/decode 分离**。DeepInfer 就是这样部署的，第 5 篇会细讲。

## 为什么 decode 要把很多用户攒在一起

decode 每步只算一个 token，对一块能做几百 TFLOPS 的加速卡来说，这点活太少了。卡的大部分时间会花在启动计算、搬运数据这些固定开销上。

解决办法你很熟悉：**batch**。把 60 个用户各自的"下一个 token"拼成一个 batch 一起算，固定开销被 60 个人分摊，单位成本就下来了。

这解释了推理服务里的一对矛盾：

- batch 越大，每个 token 越便宜（吞吐高）。
- batch 越大，每一步越慢，单个用户的出字速度越低。

所以推理系统的性能不是一个数字，而是一条曲线：横轴是每个用户的速度，纵轴是整台机器的总吞吐。DeepInfer 的 README 里放的就是这种曲线图。

## 为什么推理是个系统问题

到这里，单看一张卡，事情还算简单。真正的复杂来自下面三件事。

**一、模型一张卡放不下。** DeepSeek-V4.1-Flash 的主干有 552B（5520 亿）参数。即使压到每个参数一个字节甚至半个字节，也是几百 GB 的量级，远超一张卡的显存。模型必须切开放在很多张卡上。一旦切开，卡和卡之间就要传数据，通信就成了新的瓶颈。这是 DeepEP 要解决的问题。

**二、上下文很长。** V4.1 支持一百万 token 的上下文。如果每个新 token 都要和前面一百万个 token 逐一做 attention，算力吃不消。所以它用了稀疏注意力：每个 token 只挑几百个最相关的来看。怎么把这种"挑着看"的计算在芯片上算快，是 FlashMLA 要解决的问题。

**三、同样的前缀会反复出现。** 多轮对话里，第二轮请求的开头就是第一轮的全部内容。如果第一轮的 KV cache 还留着，第二轮的 prefill 就可以跳过这一大段。这要求有一个地方能长期存放 KV cache，并且能快速找回来。这是推理框架和存储系统要解决的问题。

## 全栈地图

现在可以看整张图了。从上到下，越往下越靠近硬件。

<div class="figure">
<div class="figure-title">DeepSeek 推理栈的分层（橙色是本系列读的三个仓库）</div>
<div class="stack">
<div class="layer"><b>服务层</b><span>负载均衡、KV cache 存储、扩缩容<small>这部分和内部设施绑定，没有开源，但文档里讲了设计</small></span></div>
<div class="layer hl"><b>推理框架</b><span>DeepInfer：调度、攒 batch、采样、并行策略</span></div>
<div class="layer hl"><b>算子库</b><span>FlashMLA（注意力）<small>同一层还有 DeepGEMM（矩阵乘）、TileKernels、DeepSelect（Top-K 选择）</small></span></div>
<div class="layer hl"><b>通信库</b><span>DeepEP / DeepEP-Ascend：多卡之间收发 token</span></div>
<div class="layer"><b>编译与运行时</b><span>英伟达一侧是 CUDA；昇腾一侧是 CANN、Ascend C、毕昇编译器<small>还有 TileLang（写算子的语言）和 DeepJIT（运行时编译）</small></span></div>
<div class="layer hl2"><b>硬件</b><span>NVIDIA SM100（B200 这一代 GPU）｜华为昇腾 950 NPU</span></div>
</div>
<div class="figure-note">每一层都有两套实现，一套给英伟达，一套给昇腾，上层接口尽量保持一致。这是这批开源最值得注意的地方：换芯片时，改的是下面几层的后端，而不是重写整个系统。</div>
</div>

三个仓库各用一句话说：

- **FlashMLA** 管"一张卡内，attention 这一步怎么算到硬件的极限"。
- **DeepEP-Ascend** 管"多张卡之间，token 怎么又快又省地送来送去"。
- **DeepInfer** 管"把所有零件装起来，让成千上万个请求有序地流过这些卡"。

## 接下来怎么读

顺序是从下往上走：

1. 第 2 篇先看硬件。昇腾 950 的一个计算核长什么样，和 GPU 有什么不一样，"算子"和 "TFLOPS" 是什么意思。
2. 第 3 篇读 FlashMLA。看一个注意力算子是怎么被一步步设计出来的。
3. 第 4 篇读 DeepEP-Ascend。先讲 MoE（混合专家），再讲专家并行和通信。
4. 第 5 篇读 DeepInfer。把前面的东西装成一个完整的服务。

<div class="takeaway">
<h3>带走这几句</h3>
<ul>
<li>语言模型一次吐一个 token，步数等于输出长度。</li>
<li>KV cache 把前面 token 的 key 和 value 存下来，用内存换计算。</li>
<li>prefill 一次算很多 token，吃算力，决定首字延迟。decode 每步算一个，吃内存和通信，决定出字速度。</li>
<li>decode 靠攒很多用户成一个 batch 来摊薄成本，吞吐和单用户速度要折中。</li>
<li>模型放不下一张卡，上下文很长，前缀会重复。这三件事把推理变成了系统问题。</li>
</ul>
</div>

## 资料来源

- [DeepInfer README](https://github.com/deepseek-ai/DeepInfer) 和它的 [部署 Q&A](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md)
- [FlashMLA README](https://github.com/deepseek-ai/FlashMLA)（KV cache 每 token 528 字节的格式说明）
- [DeepSeek-V4.1-Flash 论文](https://arxiv.org/abs/2609.19969)（参数量、上下文长度）

资料截至 2026 年 12 月 2 日。
