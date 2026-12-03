---
title: MindSpore 是什么：拿 PyTorch 对照着看
summary: 同一个训练步骤，两个框架写出来差在哪。从这点差别出发，讲清自动微分的两种做法、动态图和静态图、以及为什么昇腾特别在意"主机拖后腿"。
date: 2026-12-03
series: 昇腾上的训练：MindSpore 与它的邻居
part: 2
art: graph
---

MindSpore（中文名昇思）是华为在 2020 年开源的深度学习框架。它和 PyTorch 做的是同一类事，很多概念可以一一对应。

所以这篇不从头介绍它，而是拿你熟悉的 PyTorch 当参照。先看同一段训练代码在两边怎么写，再顺着每一处不同往下挖，看背后是什么设计决定。

## 这篇的概念拓扑

<div class="figure">
<div class="figure-title">概念拓扑</div>
<div class="topo-row"><span class="pill known">PyTorch 训练循环</span><span class="arr">→</span><span class="pill new">框架要做的四件事</span><span class="arr">→</span><span class="pill new">同一段代码的两种写法</span></div>
<div class="topo-row"><span class="pill known">loss.backward()</span><span class="arr">→</span><span class="pill new">自动微分：录像带，还是函数变换</span></div>
<div class="topo-row"><span class="pill new">动态图 PyNative</span><span class="arr">→</span><span class="pill new">静态图与 jit</span><span class="arr">→</span><span class="pill new">MindIR 和编译优化</span><span class="arr">→</span><span class="pill new">图算融合</span></div>
<div class="topo-row"><span class="pill known">算子、CUBE 与 VECTOR（上个系列）</span><span class="arr">→</span><span class="pill new">主机瓶颈 Host bound</span><span class="arr">→</span><span class="pill new">下沉执行</span><span class="arr">→</span><span class="pill new">动态图怎么追上来</span></div>
<div class="legend"><span><span class="pill known">虚线</span>已经会的</span><span><span class="pill new">橙色</span>这篇讲</span></div>
</div>

## 一个框架要做的四件事

不管叫什么名字，一个深度学习框架都在做这四件事：

1. **提供张量和算子。** 让你能写 `x @ w`，并把它变成加速卡上的计算。
2. **自动求导。** 你只写前向，它帮你算出每个参数的梯度。
3. **决定怎么执行。** 是你写一行它算一行，还是先看完整段代码再统一安排。
4. **把计算分到多张卡上。**

PyTorch 和 MindSpore 在第 1 件事上差别最小，在第 2、第 3 件事上的思路明显不同。第 4 件事留给下一篇。

## 同一段代码，两种写法

一个最简单的训练步骤。先看 PyTorch：

```python
import torch
from torch import nn

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(784, 10)
    def forward(self, x):
        return self.fc(x)

net = Net()
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.AdamW(net.parameters(), lr=1e-3)

def train_step(x, y):
    loss = loss_fn(net(x), y)
    opt.zero_grad()
    loss.backward()        # 梯度被写到每个参数的 .grad 里
    opt.step()
    return loss
```

再看 MindSpore：

```python
import mindspore as ms
from mindspore import nn

class Net(nn.Cell):                      # Module 叫 Cell
    def __init__(self):
        super().__init__()
        self.fc = nn.Dense(784, 10)      # Linear 叫 Dense
    def construct(self, x):              # forward 叫 construct
        return self.fc(x)

net = Net()
loss_fn = nn.CrossEntropyLoss()
opt = nn.AdamW(net.trainable_params(), learning_rate=1e-3)

def forward_fn(x, y):
    return loss_fn(net(x), y)

# 由"算 loss 的函数"得到"算 loss 和梯度的函数"
grad_fn = ms.value_and_grad(forward_fn, None, opt.parameters)

def train_step(x, y):
    loss, grads = grad_fn(x, y)          # 梯度作为返回值拿到
    opt(grads)                           # 交给优化器
    return loss
```

改名的部分（Cell、Dense、construct）不重要，看两眼就习惯了。真正的差别在训练步骤里：

- PyTorch 有 `zero_grad()` 和 `backward()`，梯度藏在参数对象上。
- MindSpore 没有这两个调用。它先造出一个新函数 `grad_fn`，调用它，梯度作为返回值出来。

这个差别不是写法偏好，它来自两种不同的自动微分方式。

## 自动微分：录像带，还是函数变换

**PyTorch 的做法像录像带。** 前向计算时，每做一步运算，PyTorch 就在背后记一笔：这个张量是由哪个运算、从哪些输入得来的。前向跑完，这条记录就是一张完整的计算图。调用 `loss.backward()`，就是把录像带倒着放一遍，一路把梯度累加到每个参数的 `.grad` 上。

这解释了你熟悉的几个习惯：

- 要 `zero_grad()`，因为梯度是累加上去的，不清零就会和上一步的混在一起。
- 推理时要 `torch.no_grad()`，因为不关的话它还在录，白占内存。

**MindSpore 的做法是函数变换。** 它把求导看成一个作用在函数上的操作：给我一个算 loss 的函数，我还你一个算梯度的函数。`ms.value_and_grad` 就是这个操作。

按官方文档的说法，MindSpore 的前向计算不记录任何东西，只有调用 `grad` 时才根据前向的结构去构建反向。所以：

- 不需要 `zero_grad()`，梯度是返回值，不存在哪里，也就没有残留。
- 不需要 `no_grad()`，文档的原话是可以理解为"前向计算均在 `torch.no_grad` 情况下进行"。
- 张量分成两种：普通的 `Tensor` 只参与计算；需要被训练的要声明成 `Parameter`。

如果你用过 JAX，会觉得这一套很眼熟，它们是同一个流派。PyTorch 后来也加了 `torch.func.grad`，走的也是这个方向。

函数式的写法有一个实际的好处：**"求梯度的函数"本身是一个普通函数，可以被整个拿去编译和优化。** 这就引出了下一节。

## 动态图和静态图

框架要做的第三件事，是决定怎么执行你写的代码。有两种方式。

**动态图**：Python 解释器执行到哪一行，框架就把那一行对应的算子发给加速卡算，算完拿回结果，再执行下一行。PyTorch 默认就是这样。MindSpore 里这个模式叫 **PyNative**，现在也是它的默认模式。

**静态图**：先不算。把整个函数的代码读一遍，转成一张计算图，对这张图做各种优化，然后再把优化过的图交给加速卡执行。MindSpore 里叫 **Graph 模式**。

| | 动态图 | 静态图 |
|---|---|---|
| 什么时候知道全貌 | 不知道，走一步看一步 | 执行前就知道 |
| 调试 | 容易，随时打印、随时断点 | 难，报错常常指向编译后的图 |
| Python 语法 | 随便用 | 有限制，要符合能被编译的子集 |
| 优化空间 | 小 | 大：能合并算子、消除重复计算、提前安排内存 |
| 第一次调用 | 立刻开始 | 要先编译，有等待 |

MindSpore 早期主推静态图，后来把默认改成了动态图。现在的用法是两者混合：整体按动态图写，对想加速的函数加一个装饰器。

```python
@ms.jit                       # 这个函数会被编译成静态图执行
def train_step(x, y):
    loss, grads = grad_fn(x, y)
    opt(grads)
    return loss
```

`jit` 是 just-in-time 的缩写，第一次调用时编译，之后复用编译结果。PyTorch 里对应的东西是 `torch.compile`。

### 编译时发生了什么

`@ms.jit` 默认的工作方式是读源代码。它拿到函数的 Python 语法树，把它翻译成 MindSpore 自己的中间表示，叫 **MindIR**。之后的优化都在 MindIR 上做。

官方文档举了两个很小的例子，能看出编译器在干什么：

- 你写了 `x + 0`，编译器发现加 0 没有意义，直接返回 `x`。这叫代数化简。
- 同一个子表达式算了两次，编译器只留一次，结果共用。这叫公共子表达式消除。

真实的收益来自更大的优化，其中最重要的是**图算融合**：编译器在图上找出相邻的、可以合并的小算子，把它们合成一个，并自动生成这个新算子的代码。上个系列讲过融合的好处，中间结果不用回显存。区别是那边的融合算子是人手写的，这里是编译器自动找的。

`jit` 有一个优化级别的参数。O0 只做基本处理，编译快。O1 加上图算融合，文档给的数字是比 O0 平均快 15%。

因为反向也是一个函数，它和前向一起被编译进同一张图。整个训练步骤，前向、反向、优化器更新，可以作为一个整体来优化。这是函数式自动微分带来的那个好处。

## 为什么昇腾特别在意这件事：主机瓶颈

到这里你可能会问：PyTorch 一直是动态图，大家也用得好好的，静态图有那么重要吗？

对昇腾来说，比对 GPU 更重要。原因是一个叫 **Host bound**（主机瓶颈）的问题。

训练时有两个角色。主机（Host）是 CPU，跑着 Python 和框架。设备（Device）是加速卡。动态图模式下，每个算子都要经历这样一趟：

<div class="figure">
<div class="figure-title">动态图下，一个算子的旅程</div>
<div class="flow">
<div class="step"><b>推导形状</b>主机算出输出张量的形状</div><span class="arr">→</span>
<div class="step"><b>准备</b>主机算好参数、申请显存</div><span class="arr">→</span>
<div class="step"><b>下发</b>主机把任务交给设备</div><span class="arr">→</span>
<div class="step hl"><b>执行</b>设备真正做计算</div>
</div>
<div class="figure-note">前三步在 CPU 上，只有最后一步在加速卡上。一个大模型的一次迭代有成千上万个算子。</div>
</div>

如果前三步加起来比第四步还慢，加速卡就会算完一个算子后闲着，等主机把下一个送来。MindSpore 的文档把这种空闲叫"气泡"。卡越快，算子越小，气泡越多。

这个问题在上个系列里已经见过两次。decode 阶段算子很小，固定开销占比高，是同一回事。DeepInfer 的异步调度，让 CPU 排下一批的时间被卡的计算盖住，解决的也是同一回事。

MindSpore 对付它有两套办法，分别对应两种图模式。

### 静态图的办法：整个沉下去

既然来回交互是问题，那就少交互。**下沉执行**的意思是：把编译好的整张图一次性交给设备，设备自己从头跑到尾，中间不找主机。

昇腾的芯片设计配合了这一点。除了做计算的 AI Core，芯片上还有负责控制和任务分发的部件，所以它能自己把一张图跑完。下沉分三层，一层比一层彻底：

- **图下沉**：一次迭代里的所有算子打包下发，每次迭代只交互一次。
- **数据下沉**：训练数据通过专门的通道直接送到设备上的队列里，设备自己取。
- **循环下沉**：连"要不要进入下一次迭代"的判断也放到设备上。跑完很多次迭代才向主机报告一次。

这是 MindSpore 和昇腾一起设计带来的东西，也是"全栈自己做"的典型好处。文档里写明，GPU 后端不支持图下沉。

### 动态图的办法：一边走一边想办法

但静态图难写难调，大模型的研发者更愿意用动态图。所以近两年 MindSpore 的很多工作，是让动态图也拿到静态图的好处。

**多级流水。** 把上面那趟旅程的前三步拆开，交给不同的线程，像流水线一样同时进行：一个线程在给第 5 个算子推导形状时，另一个在给第 4 个算子申请内存，第三个在下发第 3 个算子。主机的多个核都用上了，下发速度就上去了。智谱在 GLM-Image 的公告里提到用了这个机制。

**无图融合。** 这是 2.9 版本（2026 年 5 月）的特性，想法很巧。动态图没有完整的图，按理说没法做融合。它的做法是：算子下发时先不急着执行，放进一个缓存池里攒着。攒到遇上一个不能融合的算子，或者有人要用中间结果的值了，再把池子里攒的这一串现场融合成一个算子，一起执行。用户的代码一行不用改。文档给的收益是平均 5% 到 15%。

两种图模式的界线因此变模糊了。动态图里藏着一个小的即时编译器，在你看不见的地方攒出一段段局部的图来。

## 近两年的版本在忙什么

把最近几个版本的主题排在一起，能看出它的工作重心。

| 版本 | 时间 | 主题 |
|---|---|---|
| 2.6 | 2025 年 | DeepSeek 开箱即用；重新设计 `jit` 接口；允许用户自己控制并行时的通信 |
| 2.9 | 2026 年 5 月 | 无图融合；CPU 绑核，减少主机对大规模训练的干扰 |
| 2.10 | 2026 年 7 月 | 面向超节点的并行；图算融合升级；基于 PyTorch 接口的推理加速 |
| 2.11 | 2026 年 10 月 | 支持昇腾 950 的 MXFP8 低精度训练 |

三条线很清楚：让动态图更快，适配新一代芯片和超节点，以及向 PyTorch 生态靠拢。最后一条是第 4 篇的话题。

<div class="takeaway">
<h3>带走这几句</h3>
<ul>
<li>MindSpore 和 PyTorch 的表面差别是改名：Cell、Dense、construct。深层差别在自动微分和执行方式。</li>
<li>PyTorch 在前向时录下计算过程，再倒放求梯度。MindSpore 把求导当成对函数的变换，梯度是返回值，所以没有 zero_grad 和 no_grad。</li>
<li>动态图走一步算一步，好调试。静态图先编译再执行，能做全局优化。MindSpore 默认动态图，用 <code>@ms.jit</code> 局部切换。</li>
<li>主机准备算子的速度跟不上加速卡，卡就会空等。这是 Host bound。</li>
<li>静态图靠"下沉"解决它：整张图交给设备自己跑。动态图靠多级流水和无图融合。</li>
</ul>
</div>

## 资料来源

- [MindSpore 设计概览](https://www.mindspore.cn/docs/zh-CN/r2.7.0/features/overview.html)（架构分层、函数式微分、动静统一、下沉）
- [mindspore.jit 多级编译优化](https://www.mindspore.cn/docs/zh-CN/r2.7.1/features/compile/compilation_guide.html)（图捕获方式、O0 与 O1、图算融合、两个小例子）
- [与 PyTorch 典型区别](https://www.mindspore.cn/docs/zh-CN/r2.2/migration_guide/typical_api_comparision.html)（Cell、Parameter、不需要 no_grad 和 zero_grad）
- [下沉模式](https://www.mindspore.cn/docs/zh-CN/r2.5.0/model_train/train_process/optimize/sink_mode.html) 与 [多级流水](https://www.mindspore.cn/docs/zh-CN/r2.9.0/features/runtime/multilevel_pipeline.html)
- [MindSpore 2.9 发布说明](https://www.mindspore.cn/version-updates/en/2_9_en)（无图融合、绑核）与 [2.11 发布说明](https://www.mindspore.cn/version-updates/zh/2_11)

两段训练代码是按官方文档的标准写法整理的，我没有在本机实际运行。"录像带"是我用的比喻，不是官方术语。版本表里 2.6 的具体月份我没有查到，只写了年份。
