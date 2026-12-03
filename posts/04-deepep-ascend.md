---
title: DeepEP-Ascend：几百个专家怎么跨 64 张卡协作
summary: 先讲 MoE 和专家并行，再看 token 在卡与卡之间怎么收发。通信为什么会成为瓶颈，这个库又是怎么对付它的。
date: 2026-12-02
series: 读懂 DeepSeek 昇腾开源栈
part: 4
art: mesh
---

前两篇都在一张卡里面打转。这一篇把视野拉开：模型太大，一张卡放不下，必须很多张卡一起算。这时候，卡和卡之间传数据的速度，和卡本身算得多快一样重要。

DeepEP-Ascend 就是管这件事的库。它是 DeepSeek 原有的 [DeepEP](https://github.com/deepseek-ai/DeepEP)（英伟达版）在昇腾上的对应实现，对外接口保持一致。

名字里的 EP 是 Expert Parallelism，专家并行。要懂它，先得懂 MoE。

## 这篇的概念拓扑

<div class="figure">
<div class="figure-title">概念拓扑</div>
<div class="topo-row"><span class="pill known">Transformer 里的 FFN</span><span class="arr">→</span><span class="pill new">MoE：很多专家，每次只用几个</span><span class="arr">→</span><span class="pill new">专家并行 EP</span><span class="arr">→</span><span class="pill new">dispatch 与 combine</span></div>
<div class="topo-row"><span class="pill known">多卡训练、DDP</span><span class="arr">→</span><span class="pill new">all-to-all 通信</span><span class="arr">→</span><span class="pill new">通信量有多大</span><span class="arr">→</span><span class="pill new">昇腾的互联：UBMEM、URMA</span></div>
<div class="topo-row"><span class="pill new">EPBuffer 接口</span><span class="arr">→</span><span class="pill new">边传边算</span><span class="arr">→</span><span class="pill new">专家负载均衡 EPLB</span><span class="arr">→</span><span class="pill later">在 DeepInfer 里怎么用（第 5 篇）</span></div>
<div class="legend"><span><span class="pill known">虚线</span>已经会的</span><span><span class="pill new">橙色</span>这篇讲</span><span><span class="pill later">米色</span>后面讲</span></div>
</div>

## MoE：参数很多，每次只用一小部分

标准 Transformer 的每一层有两块：attention 和 FFN（前馈网络，就是两层全连接）。FFN 占了模型大部分参数。

**MoE**（Mixture of Experts，混合专家）把那一个大 FFN 换成很多个小 FFN，每个小的叫一个**专家**。前面再加一个很小的路由器（router，也叫 gate）。每个 token 进来，路由器给所有专家打分，只挑分数最高的几个去算，再把它们的输出加权合起来。

```python
scores  = router(x)                      # 给所有专家打分
topk    = scores.topk(6)                 # 只选 6 个
out     = sum(w * experts[i](x) for i, w in topk)
out    += shared_expert(x)               # 还有一个所有 token 都过的共享专家
```

DeepSeek-V4.1-Flash 每层有 384 个路由专家加 1 个共享专家，每个 token 选 6 个。

这样设计的好处，论文里一个数字说得很清楚：模型主干有 552B 参数，但每个 token 实际用到的只有 8B 到 16B。**参数量决定模型能记住多少东西，激活的参数量决定算一次要花多少钱。** MoE 把这两者拆开了。

你可以把它和扩散模型里的做法对照着想：那边的网络是稠密的，每个参数每一步都参与计算。MoE 是稀疏的，绝大多数参数在任何一个时刻都在闲着。

## 专家并行：把专家分到不同的卡上

几百 GB 的权重放不进一张卡。既然专家之间彼此独立，最自然的切法就是：**每张卡放一部分专家**。这就是专家并行（EP）。

比如 64 张卡分 384 个专家，每张卡 6 个。一张卡上的 token 经过路由器之后，会发现自己选中的 6 个专家多半不在本卡上。那就得把 token 的隐藏状态发给专家所在的卡，等那边算完，再把结果收回来。

这一去一回有专门的名字：

- **dispatch**（分发）：把 token 送到它选中的专家所在的卡。
- **combine**（汇合）：专家算完，把结果送回 token 原来的卡，并按权重加起来。

<div class="figure">
<div class="figure-title">一层 MoE 在专家并行下的流程</div>
<div class="flow">
<div class="step"><b>路由</b>每个 token 选 6 个专家</div><span class="arr">→</span>
<div class="step hl"><b>dispatch</b>token 发往专家所在的卡</div><span class="arr">→</span>
<div class="step"><b>专家计算</b>每张卡对收到的 token 做矩阵乘</div><span class="arr">→</span>
<div class="step hl"><b>combine</b>结果发回原卡，加权求和</div><span class="arr">→</span>
<div class="step"><b>下一层</b></div>
</div>
<div class="figure-note">橙色两步是 DeepEP 负责的。模型有 40 层，每层都要走一遍。</div>
</div>

每张卡都要给其他每张卡发数据，也要从其他每张卡收数据。这种通信模式叫 **all-to-all**。如果你用过 DDP 做多卡训练，那里常见的是 all-reduce（所有卡把梯度加起来）。all-to-all 更麻烦，因为每一对卡之间要传多少数据是不固定的，取决于这一步路由器的选择。

### 为什么不换一种切法

把模型切到多张卡上还有别的办法，最常见的是张量并行（TP）：把每个权重矩阵切成几片，每张卡算一片。DeepInfer 的文档明确说他们不用 TP，原因是通信开销高。

EP 有一个 TP 没有的好处，对 decode 特别重要。回忆第 1 篇：decode 的问题是矩阵乘太小，卡吃不饱。用 EP 把 64 张卡连成一组后，一个专家会收到来自全部 64 张卡的 token。每个专家的 batch 变大了，矩阵乘的效率就上来了。DeepInfer 把 decode 的 EP 开到 64 到 128，称为 Wide-EP。

## 通信量有多大

来算一笔账，感受一下为什么通信会成为瓶颈。用 DeepEP-Ascend 的基准测试配置：每张卡 16384 个 token，隐藏状态 7168 维，每个 token 选 6 个专家，用 FP8 传。

```python
16384 * 6 * 7168 = 7.0e8 字节    # 约 0.7 GB
```

一张卡做一次 dispatch 要发出大约 0.7 GB 的数据（这是我的估算，忽略了 scale 等附加数据）。每一层都要一次 dispatch 加一次 combine。

按 README 报的 EP8 下 dispatch 带宽 373 GB/s 来算，0.7 GB 大约要 1.9 毫秒。听起来很快，但它要乘以层数，再乘以二。通信慢一点，整台机器就在等。

这里也能看到 FP8 的又一个用处。dispatch 如果用 BF16 传，数据量就是两倍。**FP8 dispatch** 把要传的字节数直接砍半。

## 昇腾的互联长什么样

卡和卡之间的线路，两边的硬件也不一样。

英伟达的机器里，同一个机箱或机柜内的 GPU 用 NVLink 直连，这个范围叫 scale-up 域。跨机器走网卡，用 RDMA。RDMA 的意思是"远程直接内存访问"：一台机器可以直接读写另一台机器的内存，不经过对方的操作系统，所以很快。

昇腾一侧，README 提到了三个名字。它只点了名，没有解释，下表里的说明是我的理解，用来帮你建立对应关系：

| 名字 | 大致是什么 | 可以类比成 |
|---|---|---|
| UBMEM | scale-up 域内，卡与卡之间直接访问对方内存的机制 | NVLink 上的共享内存 |
| URMA | 华为互联总线上的远程内存访问接口 | RDMA |
| HCCL / HCOMM | 华为的多卡通信库 | NCCL |

（上一篇提醒过：这里的 UB 是互联总线，和芯片内部那个叫 UB 的缓冲区不是一回事。）

README 要求的硬件是 Ascend 950，并且每个 scale-up 域内要有 UBMEM 和 URMA。基准测试用的是一个由很多颗 950 组成的超节点。

和 FlashMLA 一样，DeepEP-Ascend 的通信逻辑也是用 Ascend C 写成的算子，跑在 AI Core 上。基准测试里它占用 32 个 AI Core、64 个 VECTOR Core。也就是说，**通信在这里不是操作系统或网卡驱动的事，而是和矩阵乘一样，是一段在加速卡上手写的程序**。这些算子在第一次使用时由 [DeepJIT](https://github.com/deepseek-ai/DeepJIT) 现场编译。

## 接口：EPBuffer

对使用者来说，这些都藏在一个叫 `EPBuffer` 的对象后面。一组卡创建一个，长期复用。

```python
buffer = EPBuffer(ep_group, num_max_tokens_per_rank=4096,
                  hidden=7168, num_topk=6, ...)

# 发起 dispatch，立刻返回，不等它完成
pending = buffer.dispatch(x, topk_idx=topk_idx, topk_weights=topk_weights,
                          num_experts=num_experts, ...)

shared_output = shared_experts(x)          # 通信在后台跑，这边先算共享专家

recv_x, _, recv_weights, handle = pending.wait()   # 需要结果时再等
expert_output = local_experts_forward(recv_x, recv_weights, handle)

pending = buffer.combine(expert_output, handle=handle, bias=shared_output, ...)
output, _ = pending.wait()
```

这段代码里有三个设计值得注意。

**一、边传边算。** `dispatch` 返回的是一个"待完成"的句柄，不会阻塞。趁数据在路上，本卡可以先去算共享专家，因为那个不需要等任何人。等到真的要用收到的 token 了，才调 `.wait()`。通信的时间就这样被计算盖住了一部分。这个思路和上一篇流水线里"CUBE 不等 softmax，先去算别的"是同一个。

**二、推迟收尾。** 接口里有个参数叫 `defer_epilogue`。epilogue 是收尾的意思，指数据收到以后还要做的整理工作。按我的理解，推迟收尾就是把这部分工作从通信那一刻挪到 `.wait()` 时再做，让通信本身尽早结束、尽早让出硬件。README 没有展开讲实现，这一点是我的推断。

**三、反向传播是对称的。** 这个库训练和推理共用一套接口。README 里有两句很漂亮的注释：dispatch 的反向是一次 combine，combine 的反向是一次 dispatch。想一下就明白：前向时 token 从 A 卡去了 B 卡，反向时梯度自然要从 B 卡回到 A 卡。`handle` 里记着这一步的路由信息，反向时拿它原路返回。

## 专家负载均衡

路由器选专家，不保证选得均匀。总有几个专家特别热门，它们所在的卡就特别忙。而一组卡里，所有卡都要等最慢的那张算完才能进下一层。一张卡过载，整组都慢。

解决办法叫 **EPLB**（expert-parallel load balancing）。做法是让每张卡除了自己的专家，再多放几个"冗余专家"的位置，用来存热门专家的副本。系统统计最近一段时间每个专家的负载，每隔一段时间重新安排一次：哪些专家值得多一份副本，副本放在哪张卡上。

DeepEP 提供了做这件事需要的通信原语，比如在卡之间搬运专家的权重。具体的策略在 DeepInfer 里。按 DeepInfer 文档的数字，decode 时每张卡放 1 个冗余专家，每 10000 步重排一次，最慢的卡的负载是平均值的 1.09 倍。也就是说，不均衡造成的损失被控制在 9% 左右。

## 性能和现状

README 给出的带宽数字如下（昇腾 950DT，CANN 9.2.0）：

| EP 规模 | dispatch (GB/s) | combine (GB/s) |
|---|---|---|
| 8 张卡 | 373–375 | 345–347 |
| 16 张卡 | 348–352 | 338–341 |
| 32 张卡 | 335–340 | 320–324 |
| 64 张卡 | 323–327 | 294–298 |
| 128 张卡 | 313–320 | 272–278 |

README 说，EP 规模在 32 以内时，dispatch 达到了物理带宽上限的 90% 到 95%。规模越大带宽越低。combine 比 dispatch 慢，因为它除了传数据还要在本地做加权求和，并且会和互联争抢显存带宽。

这个仓库比 FlashMLA 年轻得多，README 自己列了不少保留事项，读的时候要心里有数：

- 上面的数字是在一套手工配置的预发布固件（PoC HDK）上测的，不是公开发行的版本。
- 更大的 EP 规模和 combine 还在优化中。
- 除了 EP，库里还有几个实验性的接口：`PPBuffer`（流水线并行，相邻的卡之间传数据）、`BucketBuffer`（all-gather、all-reduce 这类常规集合通信）、`EngramBuffer`（一种查表式的记忆模块用的远程取数）。它们都标着"开发中"。
- 目前只验证了 950 这一代芯片。

## 和英伟达版对齐意味着什么

最后说一下这个仓库在整批开源里的位置。

它的 Python 包名就叫 `deep_ep`，和英伟达版一样。`EPBuffer` 的方法名、参数名也尽量一样，连英伟达版里表示"用多少个 SM"的参数 `num_sms` 都保留了下来，在昇腾上它的含义变成"用多少个 AI Core"。

这样做的结果是，上层的模型代码和推理框架不用知道自己跑在哪种芯片上。底下的实现完全不同，一边是 CUDA 加 NVLink，一边是 Ascend C 加 URMA，但对上面露出的是同一张脸。

要注意这不等于"CUDA 代码能自动转成昇腾代码"。每一个算子在昇腾上都是重新手写的。对齐的只是接口。

<div class="takeaway">
<h3>带走这几句</h3>
<ul>
<li>MoE 把一个大 FFN 换成很多小专家，每个 token 只用其中几个。参数多，但每次算得少。</li>
<li>专家并行把专家分到不同的卡上。token 要先 dispatch 到专家那里，算完再 combine 回来。</li>
<li>这是每层都要做的 all-to-all 通信，数据量很大，所以通信本身被写成了卡上的算子。</li>
<li>FP8 dispatch 让传输量减半。通信和计算重叠进行，把等待时间藏起来。</li>
<li>热门专家会拖慢整组卡，EPLB 靠给热门专家放副本来摊平负载。</li>
<li>昇腾版和英伟达版接口一致、实现各写各的。换芯片是换后端，不是重写上层。</li>
</ul>
</div>

## 资料来源

- [DeepEP-Ascend README](https://github.com/deepseek-ai/DeepEP-Ascend)（接口、示例代码、带宽数字、保留事项）
- [DeepInfer 部署 Q&A](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md)（为什么不用 TP、Wide-EP、EPLB 的参数和效果）
- [DeepSeek-V4.1-Flash 论文](https://arxiv.org/abs/2609.19969)（专家数量、每 token 激活的参数量）

注意基准测试用的配置（7168 维、256 个专家）和 V4.1 实际的配置（5120 维、384 个专家）不一样。MoE 那段四行代码是示意，不是仓库里的实现。
