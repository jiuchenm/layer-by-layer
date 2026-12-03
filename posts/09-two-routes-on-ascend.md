---
title: 昇腾上的两条路：MindSpore 原生，和 PyTorch 加 torch_npu
summary: 把昇腾的整个软件栈摆出来，看两条训练路线各自由哪些零件组成、谁在用、最近往哪边偏。最后说说没有昇腾硬件的人可以怎么动手。
date: 2026-12-03
series: 昇腾上的训练：MindSpore 与它的邻居
part: 4
art: fork
---

第 1 篇的结论是：在昇腾上训练大模型有两条路线，而不是只有 MindSpore 一条。这一篇把两条路线完整地摆出来。

读完你应该能做到一件事：看到一个昇腾相关的项目名字，比如 MindSpeed、MindONE、torch_npu、HyperParallel，能马上说出它在哪一层、属于哪条路线。

## 这篇的概念拓扑

<div class="figure">
<div class="figure-title">概念拓扑</div>
<div class="topo-row"><span class="pill known">CANN、算子（上个系列）</span><span class="arr">→</span><span class="pill new">全栈地图</span><span class="arr">→</span><span class="pill new">路线一的零件</span><span class="pill new">路线二的零件</span></div>
<div class="topo-row"><span class="pill known">MindSpore 的设计（第 2 篇）</span><span class="arr">→</span><span class="pill new">两条路线各自的好处</span><span class="arr">→</span><span class="pill new">最近的风向</span><span class="arr">→</span><span class="pill new">"芯片自主"和"代码自主"</span></div>
<div class="topo-row"><span class="pill new">怎么动手</span></div>
<div class="legend"><span><span class="pill known">虚线</span>已经会的</span><span><span class="pill new">橙色</span>这篇讲</span></div>
</div>

## 全栈地图

<div class="figure">
<div class="figure-title">昇腾训练软件栈（从上到下，越往下越靠近芯片）</div>
<div class="stack">
<div class="layer"><b>模型套件</b><span>路线一：MindSpore Transformers、MindONE　｜　路线二：MindSpeed-LLM、MindSpeed-MM、HyperParallel<small>开箱即用的模型实现和训练脚本</small></span></div>
<div class="layer"><b>分布式训练库</b><span>路线一：MindSpore 自带的并行模块　｜　路线二：Megatron-LM 加 MindSpeed<small>第 3 篇讲的那些切法在这一层实现</small></span></div>
<div class="layer hl"><b>框架</b><span>路线一：MindSpore　｜　路线二：PyTorch 加 torch_npu 插件</span></div>
<div class="layer hl2"><b>CANN</b><span>昇腾的底层软件平台：算子库、通信库 HCCL、Ascend C、毕昇编译器<small>两条路线在这里汇合</small></span></div>
<div class="layer hl2"><b>硬件</b><span>昇腾 910B、910C、950，以及由它们组成的超节点</span></div>
</div>
</div>

最重要的一点在图的下半部分：**两条路线共用 CANN。** 不管上面是 MindSpore 还是 PyTorch，最后落到芯片上的那个矩阵乘算子、那个通信调用，是同一套东西。分叉只发生在框架那一层及以上。

## 路线一：MindSpore 原生

**MindSpore** 是框架本体，第 2 篇讲过。

**MindSpore Transformers**（旧名 MindFormers）是大语言模型套件。它提供常见模型的 MindSpore 实现和预训练脚本，支持的模型里有 Qwen3、DeepSeek-V3、GLM4.5，以及中国电信的 TeleChat 系列。2026 年 10 月的 2.1.0 版本对应 MindSpore 2.11。

**MindONE** 是多模态和生成模型套件。如果你做过扩散模型，这一个离你最近。它做的事情是把 Hugging Face 的 diffusers 和 transformers 两个库，用 MindSpore 重新实现一遍，接口尽量保持一样。Stable Diffusion 3、Flux、CogView4、各种视频生成模型都在里面。2025 年 12 月的 0.5.0 版本对齐到 diffusers 0.35，支持 70 多条生成管线。

这条路线的好处，在第 2 篇已经看到了一部分：

- 框架知道芯片的细节，可以做下沉执行这类深度的协同。
- 整个训练步骤可以作为一张图被编译优化。
- 出了问题，从框架到芯片是同一家在负责。

代价也很明显：模型代码要用 MindSpore 的接口重写。MindONE 存在的原因就是这个，有人得把 diffusers 整个重写一遍。

## 路线二：PyTorch 加 torch_npu

**torch_npu** 是这条路线的地基。它的正式名字是 Ascend Extension for PyTorch。它是一个插件，不是 PyTorch 的分支。装上之后，PyTorch 多出一种设备类型：

```python
import torch
import torch_npu

x = torch.randn(2, 2, device="npu")     # 和 device="cuda" 的用法一样
```

上个系列里 FlashMLA 和 DeepEP-Ascend 的安装要求里都有它。它跟着 PyTorch 的版本走，目前已经跟到 2.15、2.16。

**MindSpeed** 是华为做的大模型训练加速库。它的仓库介绍写得很直白：只需要加一行代码，就能在昇腾设备上运行 Megatron-LM。Megatron-LM 是英伟达开源的大模型训练库，第 3 篇讲的 TP、PP 那些切法，很多人就是从它那里学的。MindSpeed 往上还有两个套件：MindSpeed-LLM 做语言模型，MindSpeed-MM 做多模态。

注意名字。MindSpeed 以 Mind 开头，但它是 PyTorch 路线的东西。华为最大的 Pangu Ultra MoE 就是用它训练的。

**HyperParallel** 是面向超节点的训练框架，第 1 篇和第 3 篇都出现过。它的仓库里是这样用的：

```python
from hyper_parallel import fully_shard, init_device_mesh

mesh  = init_device_mesh("npu", (dp_size,), mesh_dim_names=("dp",))
model = fully_shard(model, mesh=mesh)       # 给模型加上 FSDP
```

模型本身直接用 Hugging Face transformers 库里现成的实现，读它的配置文件和权重。并行、重计算这些系统层面的东西，通过配置文件从外面"注入"进去，不改模型代码。它支持的模型列表里有 Qwen3、DeepSeek-V3、DeepSeek-V4.1、Kimi、openPangu-2.0。

这条路线的好处只有一个，但分量很重：**现有的东西都能接着用。** Hugging Face 上的模型、Megatron 的训练脚本、会写 PyTorch 的人、网上能搜到的所有教程和报错解答。

## 最近的风向

两条路线都在往前走。但 2026 年有几件事，方向是一致的。

**一、HyperParallel 删掉了 MindSpore 后端。** 这个项目原来的设计是双后端：中间有一层抽象，底下 PyTorch 和 MindSpore 各实现一套。2026 年 9 月 18 日，仓库合并了一个[改动](https://github.com/mindspore-ai/hyper-parallel/pull/846)，把这层抽象连同 MindSpore 那一套实现、示例和测试全部删除，改成直接调用 PyTorch 的接口。一次删了两万多行代码。

要知道这个项目挂在 MindSpore 的 GitHub 组织下面，名字叫 MindSpore HyperParallel，MindSpore 的官网把它的成果当作自己的新闻发。一个框架团队最受关注的新项目，选择只支持另一个框架，这个信号很强。

**二、MindSpore 官方博客里的实验环境。** 那篇讲 HyperParallel 加速 DeepSeek-V4.1 训练的博客，列出的软件栈是 CANN 9.2.0、PyTorch 2.12.0、torch-npu 2.12.0、Transformers 5.13.1。没有 MindSpore。

**三、DeepSeek 的选择。** 上个系列读的那批开源库，FlashMLA、DeepEP-Ascend、DeepInfer，全部建立在 PyTorch 和 torch_npu 上。

**四、MindSpore 自己也在靠拢。** 2.10 版本的特性里有一条是"基于 PyTorch 接口的云侧推理统一加速"。

反方向的证据也要摆出来：

- MindSpore 本体仍在按季度发版，2.11 把昇腾 950 的低精度训练做进了动态图。
- Xing4 的论文（2026 年 11 月）写的是"完全在昇腾 NPU 上用 MindSpore 训练"。
- GLM-Image 是 2026 年初的例子。
- MindSpore Transformers 和 MindONE 都在持续更新。

所以不能说 MindSpore 路线停了。比较稳妥的说法是：**在最大规模的语言模型训练这件事上，重心在向 PyTorch 路线移动。** 这是我根据公开信息做的判断，不是任何一方的官方表态。

## 为什么会这样

把两条路线的优劣放在一起看，这个风向不难理解。

| | MindSpore 原生 | PyTorch 加 torch_npu |
|---|---|---|
| 模型代码 | 要重写 | 直接用 |
| 生态 | 自己建 | Hugging Face、Megatron 现成的 |
| 和芯片的协同 | 深，比如下沉执行 | 通过插件和手写算子补 |
| 新模型出来后多久能跑 | 等人移植 | 很快 |
| 人才 | 少 | 多 |

对一个要训练几百 B 模型的团队，最稀缺的是时间。新的模型结构每几个月出一轮，每一轮都等移植，就永远慢一步。

而 MindSpore 原本独有的那些优势，正在被别的办法补上。上个系列里 DeepSeek 的做法就是一个例子：框架用 PyTorch，性能关键的地方用 Ascend C 手写融合算子。Host bound 用融合算子减少下发次数来缓解，不一定非要整图下沉。

还有一个角度。上面那张栈的图里，真正把人绑在昇腾上的是 CANN 那一层，不是框架那一层。对华为来说，开发者用 MindSpore 还是 PyTorch 都可以，只要底下跑的是昇腾。这大概也是华为自己同时维护两条路线的原因。这一段是我的理解。

## "芯片是自主的，代码不全是"

第 1 篇引用过的那篇[核查文章](https://www.airealist.ai/p/the-ai-chips-are-sovereign-the-code-isnt)，标题就是这个意思。它的论点是：国产芯片训练大模型是真的，但跑在芯片上面的软件，很大一部分是 PyTorch、Megatron、Hugging Face transformers 这些源自美国的开源项目。

这个观察和上面看到的事实是吻合的。怎么评价它，取决于你关心什么。

如果关心的是"会不会被卡脖子"，开源软件和芯片不是一回事。PyTorch 的代码已经在那里了，可以分叉、可以自己维护，不存在断供。

如果关心的是"技术话语权"，那确实有差距。框架的接口、模型的写法、训练库的结构，标准都是别人定的。

我觉得更有意思的是它反过来说明的事：**软件生态的黏性比芯片还大。** 华为能造出芯片，能写出一整套底层软件，但要让开发者换掉 PyTorch，比造芯片还难。于是最后的选择是让芯片去适配 PyTorch。

## 对学习者意味着什么

回到最初的问题：想探索这一块，该怎么学。

**不用押注某一条路线。** 这两个系列里讲的概念，prefill 和 decode、算子融合、Host bound、五种并行、MFU、低精度，在两条路线上是完全一样的。把概念学扎实，换哪边都能很快上手。

**PyTorch 的功底不会浪费。** 从目前的风向看，它在昇腾上的分量是在增加的。

**MindSpore 值得读，尤其是它的文档和博客。** 它们把很多系统层面的问题讲得比较直白，而 PyTorch 生态里同样的内容往往散落在各处的论文和代码里。

## 怎么动手

没有昇腾硬件也能做不少事。下面几条从易到难。

**一、在自己的电脑上装 CPU 版 MindSpore。** 官方提供 CPU 版本，足够用来体验第 2 篇里的内容：把那段训练代码跑起来，给 `train_step` 加上和去掉 `@ms.jit`，看第一次调用多出来的编译时间；故意在 jit 函数里写一段不被支持的 Python 语法，看它怎么报错。具体支持哪些系统和 Python 版本，以官网的安装页面为准。

**二、读 MindONE 里你熟悉的模型。** 找一个你用 diffusers 跑过的管线，打开 MindONE 里对应的实现，两边对着读。你对模型本身很熟，所以所有看不懂的地方，都正好是两个框架的差异。这是学一个新框架效率最高的办法。

**三、读 HyperParallel 的训练配置。** 仓库里每个模型都有一份 YAML 配置。对着第 3 篇的内容读，看一个真实的训练任务是怎么写 FSDP、EP、CP 这些参数的。

**四、租一张卡。** 华为云等平台提供昇腾的按量实例。有了第二条的基础，可以试着把一个小模型在 `device="npu"` 上跑通，再用同一个模型试 MindSpore。费用和可用机型我没有查，需要你自己看。

## 回头看这个系列

<div class="figure">
<div class="figure-title">四篇文章各回答了什么</div>
<div class="stack">
<div class="layer"><b>第 1 篇</b><span>那句话是真的吗<small>未证实。昇腾上训练有两条路线</small></span></div>
<div class="layer"><b>第 2 篇</b><span>MindSpore 和 PyTorch 差在哪<small>自动微分的方式，执行的方式，以及对主机瓶颈的应对</small></span></div>
<div class="layer"><b>第 3 篇</b><span>几千张卡怎么分工<small>五种切法，MFU，三个例子</small></span></div>
<div class="layer"><b>第 4 篇</b><span>整个生态长什么样<small>两条路线共用 CANN，重心在向 PyTorch 移动</small></span></div>
</div>
</div>

<div class="takeaway">
<h3>带走这几句</h3>
<ul>
<li>两条路线在框架层分叉，在 CANN 层汇合。</li>
<li>路线一的零件：MindSpore、MindSpore Transformers、MindONE。路线二的零件：torch_npu、MindSpeed、Megatron、HyperParallel。</li>
<li>名字里带 Mind 的不一定是 MindSpore 路线。MindSpeed 和现在的 HyperParallel 都跑在 PyTorch 上。</li>
<li>2026 年的几件事指向同一个方向：最大规模的训练在向 PyTorch 路线移动。MindSpore 路线仍在更新，也仍有人用。</li>
<li>概念是通用的。把概念学扎实，比选对路线重要。</li>
</ul>
</div>

## 资料来源

- [HyperParallel 仓库](https://github.com/mindspore-ai/hyper-parallel)（定位、接口示例、支持的模型）和 [#846 号改动](https://github.com/mindspore-ai/hyper-parallel/pull/846)（删除 MindSpore 后端）
- [HyperParallel 加速 DeepSeek-V4.1 多模态 1M 长序列训练](https://www.mindspore.cn/technology-blogs/zh/2026-11-17-2)（实验环境的软件栈）
- [torch_npu 仓库](https://gitcode.com/Ascend/pytorch)（插件定位、用法、版本）
- [MindSpeed 仓库](https://github.com/Ascend/MindSpeed)（"一行代码运行 Megatron-LM"）
- [MindONE 仓库](https://github.com/mindspore-lab/mindone)（版本与支持的模型）
- [MindSpore Transformers 的 PyPI 页面](https://pypi.org/project/mindformers/)（版本对应关系、支持的模型）
- [MindSpore 版本更新](https://www.mindspore.cn/version-updates/en/)
- [The AI Chips Are Sovereign. The Code Isn't.](https://www.airealist.ai/p/the-ai-chips-are-sovereign-the-code-isnt)

HyperParallel 那次改动的细节（文件数、行数、日期）来自对改动页面的摘要，我没有逐个文件核对。"风向"和"为什么会这样"两节里的判断是我自己的，已在文中标明。动手建议里的几条我都没有实际操作过。资料截至 2026 年 12 月 3 日。
