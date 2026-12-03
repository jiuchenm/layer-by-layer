---
title: DeepInfer：把所有零件装成一个服务
summary: 算子和通信库只是零件。这一篇看推理框架怎么安排卡、安排请求、安排缓存，以及它用了哪些办法让同样的硬件多吐一些 token。
date: 2026-12-02
series: 读懂 DeepSeek 昇腾开源栈
part: 5
art: system
---

前面三篇看的都是零件：芯片长什么样，attention 怎么算快，token 怎么在卡之间传。这一篇看整机。

[DeepInfer](https://github.com/deepseek-ai/DeepInfer) 是 DeepSeek 线上在用的推理框架，2026 年 11 月底开源，Apache 2.0 许可。它最初是在 vLLM 的基础上改出来的。目前只支持一个模型，DeepSeek-V4.1-Flash，可以跑在 NVIDIA SM100 GPU 和昇腾 950 NPU 上。

仓库里有一份很长的[部署问答](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md)，把线上系统怎么搭的讲得相当细。这篇主要读它。

## 这篇的概念拓扑

<div class="figure">
<div class="figure-title">概念拓扑</div>
<div class="topo-row"><span class="pill known">prefill 与 decode（第 1 篇）</span><span class="arr">→</span><span class="pill new">三段分离部署</span><span class="arr">→</span><span class="pill new">几种并行：DP、EP、TP、CP</span><span class="arr">→</span><span class="pill new">负载均衡</span></div>
<div class="topo-row"><span class="pill known">KV cache（第 1 篇）</span><span class="arr">→</span><span class="pill new">KV cache 落盘与复用</span><span class="arr">→</span><span class="pill new">滑动窗口注意力 SWA</span><span class="arr">→</span><span class="pill new">有界重放</span></div>
<div class="topo-row"><span class="pill known">自回归（第 1 篇）</span><span class="arr">→</span><span class="pill new">推测解码</span><span class="arr">→</span><span class="pill new">DSpark：按信心决定验证多少</span></div>
<div class="topo-row"><span class="pill new">异步调度</span><span class="pill new">批次无关与确定性</span><span class="pill new">结构化输出</span></div>
<div class="legend"><span><span class="pill known">虚线</span>已经会的</span><span><span class="pill new">橙色</span>这篇讲</span></div>
</div>

## 开源了什么，没开源什么

先把边界说清楚。

开源的部分是推理引擎本身：模型的前向、采样、调度、各种并行方式，以及调用 FlashMLA、DeepGEMM、DeepEP 这些库的胶水代码。用它可以做离线推理，也就是给一批输入，跑出一批输出。

README 明确列了三样做完整服务还缺的东西：

- KV cache 的存储系统。
- 视觉编码、prefill、decode 三段分离的部署设施（引擎内需要的功能大部分已经有了）。
- 跨副本的负载均衡。

这几样和 DeepSeek 内部的基础设施绑得太紧，没有放出来。但问答文档把它们的设计讲了，所以我们仍然可以看到全貌。

## 整体形状：三段分离，加一个存储集群

第 1 篇讲过，prefill 和 decode 的负载形状不同。DeepInfer 的线上部署把它们彻底拆开，再加上处理图片的视觉编码器，一共三段，各自一组机器：

<div class="figure">
<div class="figure-title">线上部署的形状</div>
<div class="flow">
<div class="step"><b>视觉编码</b>图片变成向量。一张卡一个实例就够</div><span class="arr">→</span>
<div class="step sky"><b>prefill</b>算提示词，产出 KV cache。每组 2 到 8 张卡</div><span class="arr">→</span>
<div class="step olive"><b>decode</b>逐个吐 token。每组 64 到 128 张卡</div>
</div>
<div class="flow" style="margin-top:8px">
<div class="step hl"><b>KV cache 存储集群</b>SSD 上的分布式文件系统。prefill 往里写，下次请求命中前缀时从里读</div>
</div>
</div>

拆开的好处是两段可以分别调：首字延迟不够好就加 prefill 的机器，出字速度不够就调 decode。

注意两段的组大小差别很大。文档对此有很明确的说法：

- **prefill 用尽量小的组。** prefill 本身 batch 就大，每个专家收到的 token 足够多，不需要靠拉大组来凑。组小，负载更容易均衡，卡间通信也少。
- **decode 用尽量大的组。** decode 每步 token 少，要靠 64 张以上的卡连成一组，才能让每个专家的 batch 够大。这就是上一篇说的 Wide-EP。

硬件也跟着这个分工走：prefill 用普通的 8 卡机器，decode 用 64 到 128 卡的超节点。

## 四种并行，用了两种

"并行"这个词在文档里带着各种前缀出现。它们的区别在于**沿着哪个方向把活切开**：

| 名字 | 怎么切 | DeepInfer 用不用 |
|---|---|---|
| DP 数据并行 | 不同的请求放在不同的卡上，各算各的 | 用，attention 部分 |
| EP 专家并行 | 不同的专家放在不同的卡上 | 用，MoE 部分 |
| TP 张量并行 | 一个权重矩阵切成几片，每张卡算一片 | 不用，通信开销太高 |
| CP 上下文并行 | 一条很长的序列切成几段，每张卡算一段 | 实现了，线上暂时不用 |

所以一层网络在一组 64 张卡上是这样跑的：attention 这一半，每张卡只管自己手上的那些请求，卡之间不说话（DP）。MoE 这一半，token 被发到专家所在的卡，算完再发回来（EP）。两种并行的组大小相等。

CP 值得多说一句。它可以把一条超长的提示词分给几张卡同时算，降低最坏情况下的首字延迟。文档说测下来它比 DP 最多慢 5%，而且会让专家的负载更不均衡。又因为 V4.1 本身够快，长请求的首字延迟还能接受，所以线上没开。这是一个"做了，量了，决定先不用"的例子。

## 负载均衡：四个地方都要管

很多卡一起干活，最怕忙闲不均。DeepInfer 的线上系统有四个负载均衡器。专家那一个（EPLB）上一篇讲过，这里说另外三个里最有意思的两个。

**prefill：机器自己来拉活。** 请求先按上下文长度分成四档（小于 16K、16 到 64K、64 到 256K、大于 256K），每一档有自己的一批机器。机器不是被动地等分配，而是看着自己当前这一步还剩多少时间，在刚好来得及准备的时刻去拉下一批请求。这样上一步算完，下一批正好就绪。

每一步塞多少 token 也不是固定的。系统拟合了一个二次函数来预测"这么多 token、前面已经有这么长的前缀，算一步要多久"，然后反过来解方程：给定时间预算，最多能塞多少。

**decode：由一个全局的调度者来派活。** 请求一旦进了某张 decode 卡，就一直待到生成结束。所以派之前要看清楚。调度者同时平衡两个量：每张卡上的请求数（决定 batch 大小），和每张卡上 KV cache 的总长度（决定 attention 的成本）。短请求派给"人少但上下文长"的卡，长请求派给"上下文总量小"的卡。

文档给了一个诚实的数字：做完这些，线上能达到"完美均衡的离线测试"的大约 80%。

## KV cache 落到硬盘上

第 1 篇留了一个问题：多轮对话里，前缀会重复出现，能不能不重算？

DeepInfer 的回答是把 KV cache 存起来，而且存得很久。几个数字：

- 存储介质是 SSD，用的是 DeepSeek 自己的分布式文件系统 3FS，总容量约 100 PiB。
- 保留时间：智能体类流量 3 天，聊天类流量 7 天。
- 折算下来，每张加速卡大约对应 14.4 TB 的存储。

3 天这个数是量出来的。文档说 72 小时能覆盖一个周末，周五的对话周一接着聊还能命中。

为什么是一个独立的存储集群，而不是存在算 prefill 的那台机器的内存里？因为后者会让请求"认机器"：缓存在哪台，请求就得去哪台，这和负载均衡是冲突的。放在公共的存储里，任何一台 prefill 机器都能命中任何前缀。

这件事能成立，前提是 KV cache 足够小。MLA 让每个 token 只存一份，稀疏注意力的设计又做了进一步压缩，FP8 和 FP4 再砍一两刀。论文的标题就叫"把 KV cache 压缩推到极限"。**模型结构、数字格式、存储系统，是为了同一个目标一起设计的。**

## SWA 有界重放：少算一半的 prefill

这是 DeepInfer 功能列表里最难懂的一条，需要两个前置知识。

**前置一：滑动窗口注意力（SWA）。** V4.1 的每一层除了稀疏的全局注意力（看 Top-K 个最相关的 token），还有一个局部的注意力，固定看最近的 128 个 token。这个叫 sliding window attention。它保证了紧挨着的上下文不会被漏掉。SWA 也有自己的 KV cache，但只需要保留最近 128 个 token 的。

**前置二：模型分成前后两半。** V4.1 有 40 层，前 20 层叫编码器，后 20 层叫解码器。特别的地方在于：后 20 层的全局 KV 不是每层自己算的，而是统一从第 20 层的输出投影出来。

这个结构带来一个大好处。prefill 的目的是产出 KV cache。既然后 20 层的全局 KV 只依赖第 20 层的输出，那 prefill 时提示词只要过前 20 层就够了，后 20 层可以不跑。计算量省掉接近一半。

但有个尾巴：后 20 层的 SWA 缓存还是得逐层算。要精确地算出来，得把最后 2560 个 token（20 层乘 128）在后 20 层里跑一遍。

**有界重放**（bounded replay）的做法是近似：只把提示词最后的 128 个 token 在后 20 层里跑一遍，注意力窗口也截断在这一段之内。得到的 SWA 缓存和精确值略有出入，但足够用，而且计算量变成了一个和上下文长度无关的常数。

README 里对应的配置项是保留 140 个 token：要盖住 128 的窗口，再加上推测解码可能回退的长度。

这一条很好地说明了推理优化的一种思路：**先看清哪些计算的结果真的会被用到，再问没被用到的那部分能不能不算，或者近似地算。**

## DSpark：一次猜几个字

decode 最根本的限制是自回归：一步一个 token，步与步之间不能并行。**推测解码**（speculative decoding）是绕开它的通用办法。

想法是这样的。用一个很小、很快的"草稿模型"先猜出后面几个 token。然后把这几个 token 一次性送进大模型验证。验证是可以并行的，因为这几个 token 已经摆在那里了，就像一次小型的 prefill。大模型会告诉你：前 3 个猜对了，第 4 个不对。那就接受前 3 个，从第 4 个重新来。

这一步大模型只跑了一次，却确认了 3 个 token。猜得越准，赚得越多。猜错的部分，验证的算力就白花了。

DSpark 是 DeepSeek 自己的方案。草稿模型只有 3 个 Transformer 块，一次并行猜 5 个 token。它特别的地方在于多了一个**信心头**：对每个草稿 token，预测它被接受的概率。

有了这个概率，调度器就可以精打细算。信心高的多验证几个，信心低的少验证或不验证，把验证的算力花在最可能有回报的地方。文档称之为按信心调度的变长验证。

效果，按文档里的表格：

| 做法 | 平均每步验证几个 | 平均每步接受几个 |
|---|---|---|
| 固定验证 5 个 | 5.00 | 约 3.3 |
| 按信心变长 | 3.2 到 4.4 | 约 3.2 |

少验证了约三成，接受的数量几乎没变。在线上常用的并发水平下，吞吐提高 4% 到 7%。并发越高，收益越大。

更值得看的其实是"每步接受 3.2 个"这个数。它意味着 decode 的步数大约只有输出长度的三分之一。

## 三个不起眼但重要的功能

### 异步调度

每一步推理的顺序本来是：CPU 排好这一批 → 卡做前向 → 卡做采样 → CPU 处理结果 → CPU 排下一批。问题在于最后两步是纯 CPU 的活，这段时间卡是闲着的。

DeepInfer 把顺序改成：卡在算第 N 步的时候，CPU 就先把第 N+1 步排好并提交，然后再回头处理第 N 步的结果。CPU 的工作被卡的计算盖住了。README 把这叫做零开销批调度。

这和 FlashMLA 的流水线、DeepEP 的边传边算是同一个想法，只是发生在更高的一层。**找出谁在等谁，让等待的那一方先去做别的。** 这个系列里它已经出现三次了。

### 批次无关和确定性采样

你可能遇到过这种事：同样的输入、同样的随机种子，单独跑和放在 batch 里跑，结果有细微差别。原因是浮点加法不满足结合律，而算子在不同的 batch 大小下可能按不同的顺序累加，或者走不同的代码路径。

对一个线上服务，这意味着同一个请求的输出取决于它碰巧和谁排在了一起，这给调试和评测带来麻烦。

DeepInfer 提供一个开关，保证模型的计算结果不随 batch 的组成变化。在此基础上再关掉推测解码、固定随机种子，就能做到同样的输入一定产生同样的输出。

### 结构化输出

让模型的输出严格符合某个格式，比如一个给定的 JSON 结构、一个正则表达式。

做法分两步。先把格式要求编译成一个语法自动机，这一步在请求进引擎之前异步完成。推理时，每一步根据自动机当前的状态，算出"下一个 token 合法的有哪些"，把不合法的全部屏蔽，再采样。输出想不合规都做不到。

## 昇腾在这里的位置

这个系列是从昇腾开始的，最后回到它。

在 DeepInfer 里切换平台只是一个环境变量：构建前把 `DEEPINFER_ACCELERATOR` 设成 `nvidia` 或 `ascend`。上层的调度、并行、缓存逻辑是同一套代码。之所以能这样，是因为前面几篇看到的那些库，在两种芯片上都提供了相同的接口。

11 月 28 日的更新日志里，昇腾 950DT 一侧补上了融合注意力、Mega Gate、Mega-MHC 等一批融合算子，以及批次无关推理和确定性采样。基准测试的配置是 8 颗 NPU 做 prefill，64 颗做 decode。

文档里有一组数字可以用来感受两个平台现在的差距。按闲时价格算，每张加速卡每小时能产生的收入，昇腾 950DT 是 17.6 美元，NVIDIA SM100 是 47.5 美元，大约 1 比 2.7。这和第 3 篇里单算子的算力差距（大约 1 比 3）是对得上的。

所以更准确的说法是：昇腾 950 单芯片比不上英伟达这一代的旗舰，但 DeepSeek 把它用到了接近硬件极限的程度，并且让同一套推理系统可以在两种芯片上跑。文档还提到，单个集群目前每天处理 155 万亿个 token。

## 回头看整个系列

五篇文章，其实一直在讲同一件事的不同层面：怎么让同样的硬件多吐一些 token。

<div class="figure">
<div class="figure-title">每一层在省什么</div>
<div class="stack">
<div class="layer"><b>模型结构</b><span>MLA、稀疏注意力、MoE、前后两半的结构<small>让需要算和需要存的东西本身变少</small></span></div>
<div class="layer"><b>数字格式</b><span>FP8、FP4<small>显存、带宽、算力同时受益</small></span></div>
<div class="layer"><b>算子</b><span>FlashMLA 等<small>把单张卡的矩阵乘单元用满</small></span></div>
<div class="layer"><b>通信</b><span>DeepEP<small>把卡间传输压到带宽上限，并和计算重叠</small></span></div>
<div class="layer"><b>推理框架</b><span>DeepInfer<small>分离部署、均衡负载、复用缓存、推测解码、消除空等</small></span></div>
</div>
</div>

<div class="takeaway">
<h3>带走这几句</h3>
<ul>
<li>线上系统把视觉编码、prefill、decode 拆成三段，prefill 用小组，decode 用大组。</li>
<li>attention 用数据并行，MoE 用专家并行。张量并行不用，上下文并行做了但暂时不开。</li>
<li>KV cache 存在 SSD 集群上，保留 3 到 7 天。能这么做是因为模型把它压得很小。</li>
<li>有界重放利用模型前后两半的结构，让 prefill 少算接近一半。</li>
<li>推测解码一次猜 5 个 token，按信心决定验证几个，平均每步接受约 3 个。</li>
<li>从算子到框架，反复出现同一个手法：找出谁在空等，让它先去做别的。</li>
</ul>
</div>

## 之后可以往哪走

这个系列为了走通主线，跳过了不少东西。下面几个方向都值得单独写：

- **FlashAttention 原论文。** online softmax 和分块的完整推导。
- **量化。** FP8、FP4 的舍入方式，训练时怎么让模型适应低精度。
- **DeepGEMM 和 TileLang。** 矩阵乘算子本身怎么写，以及用一种更高层的语言写算子是什么体验。
- **vLLM。** DeepInfer 的起点，也是理解通用推理框架最好的入口。
- **V4.1 的模型论文。** 稀疏注意力的分层索引、Engram 记忆模块，这里都只提了名字。

## 资料来源

- [DeepInfer README](https://github.com/deepseek-ai/DeepInfer)（功能列表、配置项、更新日志、基准配置）
- [DeepSeek V4.1 Flash Inference Deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md)（本文的主体：部署形状、并行选择、负载均衡、KV cache 存储、重放、推测解码、异步调度）
- [DeepSeek-V4.1-Flash 论文](https://arxiv.org/abs/2609.19969)（模型前后两半的结构、SWA 窗口、DSpark 草稿模型）

每卡每小时收入、每天 token 数这些经营数字都出自项目方的文档，我没有办法独立核实。资料截至 2026 年 12 月 2 日。
