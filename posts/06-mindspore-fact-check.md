---
title: 国产模型主要在 MindSpore 上训练吗：一次事实核查
summary: 一个网站说 GLM-5 全程在昇腾和 MindSpore 上训练。顺着这句话往回查，看哪些有出处，哪些没有，以及昇腾上训练大模型实际走的是哪几条路。
date: 2026-12-03
series: 昇腾上的训练：MindSpore 与它的邻居
part: 1
art: lens
---

这个系列的起点是一句话。有个介绍 GLM-5 的网站写道：

> GLM-5 全程在华为昇腾芯片上基于 MindSpore 框架训练，实现从美国制程硬件的完全独立。

类似的说法流传很广，容易让人得出一个印象：现在国产大模型主要是在 MindSpore 上训练的。

我本来打算直接开始讲 MindSpore。但查资料的时候发现，这句话本身站不住。所以第一篇改成一次核查：把这个说法一层层往回追，看它落在什么证据上。这件事值得单独写，因为它决定了后面几篇该怎么读 MindSpore：是当成"国产模型的主流训练框架"来学，还是当成"昇腾生态里的一条路线"来学。

## 这篇的概念拓扑

<div class="figure">
<div class="figure-title">概念拓扑</div>
<div class="topo-row"><span class="pill known">训练与推理的区别</span><span class="arr">→</span><span class="pill new">"训练用了什么"和"推理适配了什么"是两件事</span><span class="arr">→</span><span class="pill new">追查 GLM-5 的说法</span></div>
<div class="topo-row"><span class="pill new">一手来源与二手来源</span><span class="arr">→</span><span class="pill new">逐个模型核对</span><span class="arr">→</span><span class="pill new">昇腾上的两条训练路线</span></div>
<div class="topo-row"><span class="pill later">MindSpore 的设计（第 2 篇）</span><span class="pill later">分布式训练与 MFU（第 3 篇）</span><span class="pill later">两条路线的全貌（第 4 篇）</span></div>
<div class="legend"><span><span class="pill known">虚线</span>已经会的</span><span><span class="pill new">橙色</span>这篇讲</span><span><span class="pill later">米色</span>后面讲</span></div>
</div>

## 先分清两件事

"模型和国产芯片的关系"至少有两种，难度差得很远。

**推理适配**：模型已经训练好了，权重是固定的。要做的是让它在某种芯片上跑起来、跑得快。只需要前向计算，涉及的算子种类有限，一台机器就能验证。上一个系列讲的 FlashMLA、DeepEP、DeepInfer 做的就是这件事。

**训练**：权重是从随机数一步步更新出来的。需要前向、反向、优化器，需要几千张卡连续稳定地跑几个星期到几个月，中间任何一张卡出错都可能让一次训练作废。对芯片、驱动、通信库、框架的要求都高出一大截。

所以"某模型适配了昇腾"和"某模型在昇腾上训练"是完全不同的两句话。新闻稿里常见的是前一句，传着传着就变成了后一句。

## 追查 GLM-5

现在回到那句话，一步步往回查。

**第一步，看说话的是谁。** glm-5.org 不是智谱的官方网站。它的页脚只有自己的版权声明，页面上没有任何引用链接。关于训练的那句话没有给出处。

**第二步，找官方的技术报告。** 智谱为 GLM-5 发过一篇论文，[GLM-5: from Vibe Coding to Agentic Engineering](https://arxiv.org/abs/2602.15763)。论文第 5 节的标题是"让 GLM-5 适配中国芯片基础设施"，内容是这些：

- 适配了七家国产芯片：华为昇腾、摩尔线程、海光、寒武纪、昆仑芯、沐曦、燧原。
- 以昇腾为例细讲。把 750B 参数的模型放进一台 Atlas 800T A3 服务器，靠的是混合精度量化（注意力部分 8 位，专家部分 4 位）。
- 写了三个融合算子，优化了 vLLM-Ascend 和 SGLang 两个推理引擎。

这一节从头到尾讲的都是推理。论文里没有任何一处说预训练用的是什么芯片、什么框架。全文没有出现 MindSpore 这个词。唯一被点名的训练框架是智谱自己的 slime，用于训练后期的强化学习阶段。

**第三步，看别人查到了什么。** 有一篇专门的[核查文章](https://www.airealist.ai/p/the-ai-chips-are-sovereign-the-code-isnt)做了同样的追溯，结论一致。它还指出两点：路透社当时的报道说的是国产芯片用于"推理"；广为流传的"10 万片昇腾 910B"这个数字，源头是一篇没有引用的博客。这两点我没有逐一去核对原始报道，这里是转述。

**结论。** "GLM-5 全程在昇腾和 MindSpore 上训练"这个说法，目前找不到一手来源支持。

要小心措辞。这不等于证明了它没有在昇腾上训练。智谱只是没说。准确的表述是：**未经证实**。

## 逐个模型核对

既然 GLM-5 的说法存疑，那就把常被提到的几个模型都查一遍。下表只记有论文或官方公告可查的内容。

| 模型 | 训练硬件 | 训练框架 | 依据 |
|---|---|---|---|
| GLM-Image（智谱与华为，2026 年 1 月） | 昇腾 Atlas 800T A2 | MindSpore | [智谱官方公告](https://www.zhipuai.cn/zh/research/158)明确写了 |
| Xing4.1-Preview，285B（中国电信，2026 年 11 月） | 8192 张昇腾 910C | 论文称 MindSpore HyperParallel | [论文](https://arxiv.org/abs/2611.22115)明确写了，单一来源 |
| Pangu Ultra MoE，718B（华为，2025 年 5 月） | 6000 张昇腾 NPU | MindSpeed 加 Megatron | [论文](https://arxiv.org/abs/2505.04519)明确写了 |
| openPangu-2.0-Pro，505B（华为，2026 年 11 月） | 昇腾 950 超节点，1024 个 rank | HyperParallel | [MindSpore 官方博客](https://www.mindspore.cn/technology-blogs/zh/2026-11-25) |
| GLM-5，约 750B（智谱，2026 年 2 月） | 未说明 | 未说明（后期用 slime） | 论文只讲了推理适配 |
| DeepSeek-V3（2024 年底） | NVIDIA GPU | 原版不是 MindSpore | MindSpore 社区后来做了一个[移植版](https://cloud.tencent.com/developer/news/2158914) |
| DeepSeek V5（未发布） | 传闻计划用昇腾 950 | 未知 | 只有"产业消息"，无官方确认 |

这张表有三个地方值得停下来看。

**一、确认用了 MindSpore 的例子是有的。** GLM-Image 是最清楚的一个。智谱的公告写明，它的自回归基座在昇腾和 MindSpore 上完成了从数据预处理到大规模训练的全流程。这是一个 9B 的自回归模型加一个 7B 的扩散解码器，规模比 GLM-5 小两个数量级。

**二、华为自己最大的模型，用的不是 MindSpore。** Pangu Ultra MoE 的论文写的是"由 MindSpeed 平台和 Megatron 框架驱动"。Megatron 是英伟达开源的大模型训练库，建立在 PyTorch 上。MindSpeed 是华为做的一个加速库，它的作用是让 Megatron 能在昇腾上跑。所以这条路线是：昇腾芯片，PyTorch 框架。

**三、名字里带 MindSpore 的，不一定跑在 MindSpore 上。** HyperParallel 的全称是 MindSpore HyperParallel，代码放在 MindSpore 的 GitHub 组织下。但它的仓库现在是一个 PyTorch 项目：启动命令是 `torchrun`，直接读取 Hugging Face 的模型定义。2026 年 9 月，它合并了一个改动，把原有的 MindSpore 后端整个删掉了。这件事第 4 篇会细讲。Xing4.1 的论文说自己用的是 MindSpore，而它依赖的这个工具后来变成了只支持 PyTorch，两者的时间先后和具体版本我没有办法确认。

## 所以实际情况是什么

把上面的东西合起来，比较准确的描述是这样的：

1. **用昇腾芯片训练大模型，是真实发生的事。** 有论文、有数字的就有好几个，规模从几千张卡到八千多张卡。
2. **"主要在 MindSpore 上训练"没有依据。** 在昇腾上训练，实际有两条路线。一条是 MindSpore 原生。另一条是 PyTorch 加上华为的适配插件 torch_npu。有公开记录的几个最大的模型里，走第二条路的不比第一条少。
3. **很多模型根本没说。** 包括这次的主角 GLM-5。没说就是不知道。

<div class="figure">
<div class="figure-title">昇腾上训练大模型的两条路线</div>
<div class="duo">
<div class="a"><h4>路线一：MindSpore 原生</h4>模型用 MindSpore 的接口写。框架、编译器、芯片由同一家设计，可以做深度的协同优化。例子：GLM-Image。</div>
<div class="b"><h4>路线二：PyTorch 加 torch_npu</h4>模型还是用 PyTorch 写，通过插件调用昇腾。现有的 PyTorch 代码和生态可以沿用。例子：Pangu Ultra MoE，以及现在的 HyperParallel。</div>
</div>
<div class="figure-note">两条路线在最底层是汇合的：它们都通过华为的 CANN 软件栈调用芯片。</div>
</div>

## 那 MindSpore 还值得学吗

值得，但理由要换一个。

不是因为"国产模型都用它"。而是下面这三点：

- **它有真实的大规模使用。** 上面的例子说明它不是摆设。
- **它的设计和 PyTorch 不一样。** 自动微分的方式不同，执行的方式不同。对着一个不一样的设计去看，你会更清楚 PyTorch 为什么是现在这个样子。只学过一种框架的人，很难分清哪些是"深度学习框架都这样"，哪些只是"PyTorch 恰好这样"。
- **它要解决的问题是通用的。** 怎么让主机不拖累加速卡，怎么把小算子合并，怎么把一个模型切到几千张卡上。这些问题不管走哪条路线都得面对，MindSpore 的文档和博客恰好把它们讲得比较细。

接下来三篇按这个思路走：

- 第 2 篇讲 MindSpore 本身，拿 PyTorch 对照着看。
- 第 3 篇讲训练一个几百 B 的模型要怎么切，以及 MFU 这个指标。这一篇的内容两条路线通用。
- 第 4 篇回到两条路线，把整个生态摆出来，再说说可以怎么动手。

<div class="takeaway">
<h3>带走这几句</h3>
<ul>
<li>"适配了某芯片"通常指推理，"在某芯片上训练"是难得多的另一件事。</li>
<li>GLM-5 的论文只讲了推理适配，没有说训练用的芯片和框架。"全程 MindSpore 训练"目前未经证实。</li>
<li>确认用 MindSpore 训练的有 GLM-Image。华为自己的 Pangu Ultra MoE 用的是 PyTorch 系的 Megatron。</li>
<li>昇腾上有两条训练路线：MindSpore 原生，和 PyTorch 加 torch_npu。</li>
<li>读到一个惊人的技术说法时，先找一手来源：论文、官方公告、代码仓库。</li>
</ul>
</div>

## 资料来源

- [GLM-5 技术报告](https://arxiv.org/abs/2602.15763)（第 5 节：国产芯片适配）
- [智谱：联合华为开源国产芯片训练的多模态模型](https://www.zhipuai.cn/zh/research/158)（GLM-Image）
- [TeleChat to Xing4](https://arxiv.org/abs/2611.22115)（Xing4.1-Preview 的训练设施）
- [Pangu Ultra MoE](https://arxiv.org/abs/2505.04519)（训练框架那一句）
- [HyperParallel 仓库](https://github.com/mindspore-ai/hyper-parallel) 及其 [#846 号改动](https://github.com/mindspore-ai/hyper-parallel/pull/846)
- [The AI Chips Are Sovereign. The Code Isn't.](https://www.airealist.ai/p/the-ai-chips-are-sovereign-the-code-isnt)（第三方核查，路透社报道和"10 万片"出处是转述自这里）
- 起因页面：[glm-5.org](https://glm-5.org/zh/)

说明几点。论文我读的是工具生成的摘要，不是逐字通读，可能有遗漏。表里的参数量和卡数都是各方自报。DeepSeek-V3 原版用 NVIDIA GPU 训练是我的既有了解，这次没有重新核对它的论文。资料截至 2026 年 12 月 3 日。
