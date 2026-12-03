---
title: 算子与芯片：昇腾 950 和 GPU 有什么不一样
summary: 什么是算子，什么叫"达到硬件上限的 95%"，昇腾的一个计算核里有哪些零件，FP8 和 FP4 又是什么。读内核代码前要有的硬件直觉。
date: 2026-12-02
series: 读懂 DeepSeek 昇腾开源栈
part: 2
art: chip
---

上一篇讲了一次请求要算什么。这一篇往下走到最底层，看这些计算是在什么样的机器上发生的。

你写 PyTorch 时，`x @ w` 是一行代码。但在芯片上，它是一段需要有人专门写、专门调的程序。DeepSeek 开源的这批库，大部分工作量都花在这种程序上。要看懂他们在忙什么，得先有四样东西：算子的概念、两种瓶颈、昇腾核的结构、低精度数字格式。

## 这篇的概念拓扑

<div class="figure">
<div class="figure-title">概念拓扑</div>
<div class="topo-row"><span class="pill known">torch 里的一个 op</span><span class="arr">→</span><span class="pill new">算子 kernel</span><span class="arr">→</span><span class="pill new">算力瓶颈与搬运瓶颈</span><span class="arr">→</span><span class="pill new">TFLOPS 与硬件上限</span></div>
<div class="topo-row"><span class="pill known">GPU、CUDA、显存</span><span class="arr">→</span><span class="pill new">昇腾 AI Core：CUBE + VECTOR</span><span class="arr">→</span><span class="pill new">片上存储与数据通路</span><span class="arr">→</span><span class="pill new">工具链对照</span></div>
<div class="topo-row"><span class="pill known">混合精度 FP16/BF16</span><span class="arr">→</span><span class="pill new">FP8 / FP4 加 scale</span><span class="arr">→</span><span class="pill new">算子融合</span><span class="arr">→</span><span class="pill later">FlashMLA 的设计（第 3 篇）</span></div>
<div class="legend"><span><span class="pill known">虚线</span>已经会的</span><span><span class="pill new">橙色</span>这篇讲</span><span><span class="pill later">米色</span>后面讲</span></div>
</div>

## 算子是什么

在 PyTorch 里调用 `torch.matmul`，Python 这一层几乎什么都没算。真正的计算发生在加速卡上：框架把一段事先编译好的程序和输入数据的地址交给卡，卡跑完，把结果写回显存。

这段在卡上跑的程序就叫**算子**，英文是 kernel。CUDA 里的 kernel 就是这个意思。

平时你不用自己写算子，因为 cuBLAS、cuDNN 这些库已经替你写好了通用版本。那 DeepSeek 为什么还要自己写？因为通用库不知道你的具体情况：

- 它不知道你的矩阵形状永远是 64 个头乘 512 维。
- 它不知道你的 KV cache 是 FP8 存的，读出来要先还原。
- 它不知道你只想算被选中的 512 个 token，而不是全部。

知道了这些，就能针对性地安排计算和搬运的顺序，把硬件用满。专门为一个模型手写的算子，比通用库快一倍并不稀奇。

## 两种瓶颈：算得慢，还是搬得慢

一个算子在芯片上做的事只有两类：**算**（乘法和加法）和**搬**（把数据从显存读进来，把结果写回去）。

可以把芯片想成一个厨房。灶台决定了每秒能炒多少菜，这是算力。传菜口决定了每秒能进出多少食材，这是带宽。

- 如果灶台一直在烧，传菜口有空闲，这个算子是**算力受限**的（compute-bound）。
- 如果灶台在等食材，这个算子是**搬运受限**的（memory-bound）。

上一篇说过，prefill 里的大矩阵乘法偏向前者，decode 里的小矩阵偏向后者。写算子的人做的第一件事就是算这笔账：我的计算量和搬运量各是多少，哪边先到顶。下一篇你会看到 FlashMLA 的作者真的把这笔账写成了一段 Python。

## TFLOPS，以及"95% 的硬件上限"是什么意思

算力的单位是 FLOPS，每秒浮点运算次数。T 是万亿（10 的 12 次方）。

芯片的理论峰值可以直接算出来。拿昇腾 950 举例，FlashMLA 的技术文档给了这几个数：

- 每个计算核每个时钟周期能做 4096 次 FMA。FMA 是"乘一次再加一次"，算 2 次浮点运算。
- 主频 1650 MHz，也就是每秒 16.5 亿个周期。
- 一颗芯片有 32 个这样的核。

```python
4096 * 2 * 1.65e9 * 32 = 4.3e14   # 约 432 TFLOPS
```

所以这颗芯片做 BF16 矩阵乘法，理论上限大约是 432 TFLOPS。FlashMLA 说它的稀疏注意力算子在 prefill 时跑到了 410 TFLOPS，是上限的 95%。意思是：从头到尾，矩阵乘法单元几乎没有闲着等数据的时候。考虑到这个算子还要做稀疏读取、softmax、格式转换，这个数字是很高的。

作为对比，同一个算子在 NVIDIA B200 上是 1350 TFLOPS。单芯片的绝对算力，昇腾 950 大约是 B200 的三分之一。这批开源做的事，是把这三分之一尽量用足。

## GPU 的样子：很多通用的小工人

先简单回顾你熟悉的一边。

GPU 里有很多个 SM（streaming multiprocessor）。每个 SM 能同时跑大量线程，线程可以做任意计算。做矩阵乘法时，线程会调用 SM 里的专用电路（tensor core）。数据放在显存（HBM）里，SM 里有一小块很快的共享内存当工作台。

GPU 的特点是**灵活**。线程想读哪里就读哪里，想怎么分工就怎么分工。CUDA 把这些都交给程序员用 C++ 来写。

## 昇腾 950 的样子：一台专用机器加两个助手

昇腾 950 是 NPU（神经网络处理器）。它的基本单元叫 **AI Core**，一颗芯片有 32 个。每个 AI Core 里面有三个部件：

- 一个 **CUBE Core**：只做一件事，矩阵乘法。它是那台专用机器，算力全在这里。
- 两个 **VECTOR Core**：做其他所有事，包括逐元素运算、softmax、格式转换，还负责发起数据搬运。它们是助手。

这是和 GPU 最大的区别。GPU 上，矩阵乘和其他计算由同一群线程穿插着做。昇腾上，它们被分在不同的部件里，各有各的存储，中间靠固定的通道连接。

<div class="figure">
<div class="figure-title">一个 AI Core 内部的数据通路（简化）</div>
<div class="flow">
<div class="step"><b>GM</b>全局内存，相当于显存</div><span class="arr">→</span>
<div class="step sky"><b>UB</b>VECTOR Core 的工作台</div><span class="arr">→</span>
<div class="step"><b>L1</b>512 KB，分两个 bank</div><span class="arr">→</span>
<div class="step"><b>L0A / L0B</b>矩阵乘的两个输入</div><span class="arr">→</span>
<div class="step hl"><b>CUBE</b>矩阵乘</div><span class="arr">→</span>
<div class="step"><b>L0C</b>结果，约 256 KB</div><span class="arr">→</span>
<div class="step sky"><b>UB</b>回到工作台</div><span class="arr">→</span>
<div class="step"><b>GM</b>写回</div>
</div>
<div class="figure-note">各段之间的搬运由专门的单元负责：GM 到 UB 是 MTE2，UB 到 L1 是 MTE3，L1 到 L0 是 MTE1，L0C 到 UB 是 FixPipe。写算子的人要亲自安排每一次搬运。</div>
</div>

名字很多，不需要背。记住结构就够了：**数据从显存出发，经过助手的工作台，一级一级送到矩阵乘单元跟前，算完再一级一级送回来。** 每一级存储都很小，每一条通道都有自己的速度上限。

这种设计带来一串在 GPU 上不存在的约束。下面这些都来自 FlashMLA 的文档，下一篇会看到它们如何决定算子的样子：

| 约束 | 后果 |
|---|---|
| 一个 VECTOR Core 同时最多有 16 个"已发出、未完成"的 MTE2 搬运请求 | 稀疏地一个个读 token 时，很容易把队列塞满 |
| FixPipe 往外搬的速度是每周期 128 字节 | 矩阵乘算得快，结果却可能搬不出来 |
| L0C 里的数据只能被搬走或继续累加，不能原地乘一个数 | 需要缩放结果时，必须先搬到 VECTOR 一侧 |
| CUBE 要求输入矩阵是一种叫 NZ 的分块排布，而不是普通的按行排布（ND） | 数据进 CUBE 之前要转一次格式 |
| 每条硬件管线里的操作按发出的顺序执行，前一个卡住，后面全等着 | 操作的发出顺序要仔细排 |
| 指令缓存很小（CUBE 32K，VECTOR 16K） | 代码不能写得太大 |

一句话概括两种芯片的编程感受：GPU 像指挥一群工人，NPU 像给一条流水线排班。流水线排好了效率很高，但排的人要对每个工位的节拍一清二楚。

<div class="aside">
<p><b>小心同名词。</b>在昇腾的语境里，UB 有两个意思。芯片内部的 UB 是 Unified Buffer，就是上面说的工作台。而第 4 篇会出现的 UBMEM、URMA 里的 UB，指的是华为的互联总线，是卡和卡之间的事。两者没有关系。</p>
</div>

## 工具链对照

软件一侧，昇腾也有一套和 CUDA 对应的东西。知道谁对应谁，读 README 时就不会迷路。

| 作用 | 英伟达 | 昇腾 |
|---|---|---|
| 底层软件平台 | CUDA | CANN |
| 写算子的语言 | CUDA C++ | Ascend C |
| 编译器 | nvcc | 毕昇（bisheng） |
| PyTorch 里的设备后端 | `torch.cuda` | `torch_npu`，设备名是 `npu` |
| 多卡通信库 | NCCL | HCCL / HCOMM |
| 这一代芯片 | SM100（B200） | Ascend 950，设备代号 dav-3510 |

FlashMLA 安装时靠一个很朴素的办法判断平台：机器上有没有 `/dev/davinci_manager` 这个设备文件。有就是昇腾，没有就当 CUDA。

## 低精度：FP8 和 FP4

你用过混合精度训练，知道把 FP32 换成 FP16 或 BF16 可以省一半显存。推理里走得更远：8 位，甚至 4 位。

位数少了，能表示的数就粗。FP8 常用的一种格式叫 e4m3：1 位符号，4 位指数，3 位尾数。它能表示的范围和精细度都很有限。直接把 BF16 的数塞进去，大的会溢出，小的会变成 0。

办法是**分组加缩放**。把一串数每 32 个分成一组，每组先除以一个公共的缩放因子（scale），让它们落在 FP8 表示得好的范围里，再存。读的时候乘回来。

```python
# 示意代码，不是仓库里的实现
# 量化：每 32 个数共用一个 scale
scale = 2 ** ceil(log2(group.abs().max() / FP8_MAX))   # scale 取 2 的整数次幂
q     = (group / scale).to(fp8)

# 反量化
x = q.to(bf16) * scale
```

scale 取 2 的整数次幂是有意的。这样它只需要存一个指数（格式名叫 e8m0，8 位指数，0 位尾数），乘回去也只是改指数，不损失精度。

现在可以看懂 FlashMLA 文档里那句话了：V4.1 的 KV cache 每个 token 占 528 字节，其中 512 字节是 512 个 FP8 数，后面 16 字节是 16 个 scale，每 32 个数一个。

FP4 更激进。每个数只有 4 位（格式 e2m1），512 个数占 256 字节，每 16 个数配一个 scale，一共 288 字节。

低精度的好处有三个，都很实际：

1. **显存减半再减半。** 同样的卡能放更多用户的 KV cache。
2. **搬运量跟着减少。** 对搬运受限的 decode，这直接就是速度。
3. **算力翻倍。** 矩阵乘单元处理更窄的数，每周期能做更多次。按 DeepGEMM-Ascend 仓库自报的数字，昇腾 950 上 BF16 矩阵乘约 431 TFLOPS，FP8 约 861，FP4 约 1701。

代价是精度损失。哪些地方能降、降到几位，是模型训练时就要一起考虑的事。比如 V4.1 的论文提到，滑动窗口那部分 KV 对量化敏感，就留在 FP8，没有降到 FP4。

## 算子融合

最后一个概念很简单，但到处都会碰到。

一层网络里除了大的矩阵乘，还有很多小操作：归一化、加位置编码、转换数据类型。如果每个小操作都是一个独立的算子，那每一个都要从显存读一遍输入，再往显存写一遍输出，还各自有启动开销。

**融合**就是把几个相邻的操作合成一个算子，中间结果留在片上，不回显存。FlashMLA 里有一个名字很长的算子叫 fused norm + RoPE + attention + RoPE + cast，就是把 attention 前后的小操作全吞进去了。DeepInfer 更新日志里的 Mega Gate、Mega MoE、Mega-MHC，名字里的 Mega 也是这个意思。

融合对 decode 尤其重要。decode 的每个算子都很小，启动和读写的固定开销占比很高，少一个算子就少一份。

<div class="takeaway">
<h3>带走这几句</h3>
<ul>
<li>算子是在加速卡上跑的那段程序。为特定模型手写，能比通用库快很多。</li>
<li>算子要么卡在算力上，要么卡在搬运上。优化之前先算清楚是哪一种。</li>
<li>昇腾 950 一颗有 32 个 AI Core，BF16 矩阵乘的理论上限约 432 TFLOPS。</li>
<li>每个 AI Core 是一个只做矩阵乘的 CUBE 加两个打杂的 VECTOR，数据在几级很小的片上存储之间按固定通道流动。</li>
<li>FP8 和 FP4 靠"分组加 scale"保住精度，换来更小的显存、更少的搬运和成倍的算力。</li>
<li>融合就是把小算子合并，让中间结果不回显存。</li>
</ul>
</div>

## 资料来源

- [FlashMLA：Ascend Sparse Attention Forward 算法与优化技术简析](https://github.com/deepseek-ai/FlashMLA/blob/main/docs/20260930-ascend-prefill-deep-dive-zh.md)（AI Core 结构、各项硬件约束、主频和带宽数字）
- [FlashMLA README](https://github.com/deepseek-ai/FlashMLA)（KV cache 的 FP8 / FP4 格式、B200 与昇腾 950 的性能数字）
- [一份第三方的代码阅读笔记](https://github.com/ForceInjection/AI-fundamentals/blob/main/09_inference_system/deepseek_ascend/deepseek-ascend-open-source.md)（数据通路的整理、DeepGEMM-Ascend 的自报数字）
- [DeepSeek-V4.1-Flash 论文](https://arxiv.org/abs/2609.19969)（哪些 KV 用 FP4、哪些留在 FP8）

理论上限 432 TFLOPS 是我按文档给的参数自己乘出来的，和官方说的"410 TFLOPS 是 95%"对得上。所有性能数字都是项目方自报，目前没有第三方复现。
