---
title: "aco（三）：LLM 提议，编排器执行"
subtitle: 一个会调工具的 agent：内存让给视频时，它的对话就停在数据库里
date: 2026-10-27
tags: [agents, tool-calling, scheduling, local-llm, mcp]
categories: [aco]
draft: true
---

> [!note] 系列：构建 aco，一个本地视频 agent
> 1. [把 LLM 从关键路径上拿下来](../aco-1-llm-off-the-critical-path-zh/)
> 2. [人在回路里，用手机审](../aco-2-human-in-the-loop-zh/)
> 3. **LLM 提议，编排器执行**（本篇）
> 4. [一部片子是一套工作流，不是一段提示词](../aco-4-a-film-is-a-workflow-zh/)
> 5. [从视频工具到通用 agent](../aco-5-general-agent-zh/)
> 6. [长故事，和不跑偏的脸](../aco-6-long-stories-steady-faces-zh/)
> 7. [删除就是删除，停止就是停止](../aco-7-delete-stop-services-zh/)
> 8. [第二个本地运行时，以及先问再卸载的调度器](../aco-8-second-runtime-mlx-zh/)
>
> English: [aco, part 3: The LLM proposes, the orchestrator executes](../aco-3-llm-proposes-orchestrator-executes/)

第二篇结束时，规划器对每条消息产出一个受约束的 JSON 方案。"照 #2 再来四张，年纪大一点"这种没问题；我真正想要的就做不到了——*"看看现在空闲多少，出一张定妆，等它出来，看一眼，再用最好的那张出视频。"* 这需要一个循环：动作、等待、看结果、再决定。

陷阱很明显：普通的 agent 循环是一个线程，工具运行期间一直把对话（和模型）挂在内存里。而在我的机器上，正在运行的工具是一个视频，它需要的正是 LLM 占着的内存。所以这次迭代的目标是：做一个真正的 agent，**等的时候自己让开**。循环、暂存和策略层的思路是我的，大部分实现和测试是 AI 助手写的。

[TOC]

## 1. 我想要的形状 {#shape}

我大致是这么跟助手说的：LLM 发 tool call，编排器执行，调度器根据资源决定*什么时候*把结果交回去。把结果交回 LLM 本身就是一个要占内存的作业，所以它和渲染走同一个队列。

围绕这个设计之前，先验证前提：在 LM Studio 上，27B 的原生 tool calling 可用——它会自己先调 `get_status` 再调 `queue_round`；一次工具往返之后前缀缓存仍然命中，新增 1,235 token，首 token 0.64 秒（实测）。

## 2. 一次运行是一段对话，不是一个线程 {#runs}

一次 agent **运行**逐步存进 SQLite：每条带 tool call 的 assistant 消息、每个工具结果，都在下一步开始*之前*落库。运行的状态说明它在等什么：

```mermaid
stateDiagram-v2
  [*] --> running: 我的消息
  running --> waiting_event: wait_for_round / 制片
  running --> waiting_resources: LLM 闸门拒绝
  running --> waiting_user: 审批 / ask_user
  waiting_event --> running: 这轮完成（按策略）
  waiting_resources --> running: 渲染结束
  waiting_user --> running: 按钮 / 回答
  running --> done: 最终回复
  running --> failed: LLM 出错
  running --> cancelled: /cancel
```
*每一种等待都是数据库里的一行。daemon 随时重启，运行都能从最后一步接着走。*

所以视频在渲染时，没有线程挂着对话，内存里也没有 LLM。渲染结束，一个事件唤醒这次运行，LLM 加载（用这次运行自己的前缀预热，见第二篇），对话就像什么都没发生一样接着走。

工具分几类：

- **只读**（`get_status`、`list_rounds`、`get_pack` …）立即执行；
- **动作**（`queue_round`、`tweak`、`redo_round` …）带幂等键 = 运行 + 步骤 + call ID，恢复后的运行绝不会把同一件事做两次；
- **长等待**（`wait_for_round`）把运行暂存；
- **需要审批**的（选中锁定、晋升工作流、未实测的视频档位）让运行进入 `waiting_user`，控制台和 Telegram 都出按钮——除非我在当句话里明确授权。

## 3. 资源管理器，替代固定阈值 {#resources}

第一篇的内存门控是一个固定阈值。agent 和渲染一起抢资源时，我想要更接近 [vhotseat](https://github.com/wandermyz/vhotseat) 的做法——让本地 LLM 和 ComfyUI 轮流用同一块 GPU：加载前把关，正在运行的工作绝不打断，批量提交减少交接。

```mermaid
flowchart TB
  subgraph RG[渲染闸门：每次提交前]
    r1[估计峰值 + 耗时<br/>按 模板 × 档位 学习] --> r2[独占模型？<br/>等 LLM 答完再卸载]
    r2 --> r3[换模型族？<br/>先释放上一族]
    r3 --> r4{队列空闲 · 可用 ≥ 峰值 + 余量<br/>· 压力未到严重}
    r4 -- 否 --> r5["/free → 卸载 LLM → 最多等 10 分钟"]
    r4 -- 是 --> r6[标记 render_active → 提交]
  end
  subgraph LG[LLM 闸门：每次本地加载或调用前]
    l1{本进程有独占渲染？} --> l2{ComfyUI 里有独占任务在排或在跑<br/>来自任何进程？}
    l2 --> l3{内存压力严重？}
    l3 -- 全否 --> ok[放行]
  end
```
*两道闸门，都在任何东西加载或提交之前检查，都不会打断已经在跑的工作。*

值得一说的几点：

- **估计是学出来的。** 峰值内存、耗时、加载耗时，按（模板，档位）从历史运行里取平均，没有历史时退回模型注册表。FreeVideo 会根据空闲内存自适应决定常驻多少层，所以对它闸门用注册表值——它观察到的峰值取决于当时还有什么在跑。
- **LLM 闸门直接问 ComfyUI。** 如果 ComfyUI 里有视频在排或在跑——哪怕是我在画布上手动提交的——LLM 就不加载。这让第一篇里"不是我们的就别碰"在实践中站得住。
- **一个队列，有优先级。** 我的交互消息 > agent 续跑 > 后台试跑；等待时间会抬高优先级，防止饿死；同一模型族的作业连着跑（四张图连出，中间不插 LLM 调用），因为排序时算了切换代价。
- 控制台加了**队列页**：现在在跑什么、ETA 计划、agent 运行、内存曲线。

## 4. 策略层：运行时不许改变任务的含义 {#policy}

我最坚持的是**策略层**。渲染结果回来时，总得有*什么东西*决定下一步。我不希望那是临时写的代码，也不希望默认交给 LLM。

| 结果 | 下一步（来自 `policies.yaml`） |
|---|---|
| 成功，且这轮属于一条流水线 | `auto_next`：直接排下一步，不唤醒 LLM |
| 内存不足 | `retry`：同参数、**同种子**，次数写在策略里 |
| 丢失 / 其他失败 | `resume_llm` |
| 策略没写到的情况 | `resume_llm`：交回 LLM |

原则：**自动重试、降档、回滚都必须写在策略文件里。** 运行时绝不能悄悄改变任务的含义——换个低档、换个种子、换个"差不多"的模型都不行。没写的一律交回 LLM，它能看到结果再决定。

同一个文件里还有**执行策略**：每个工具的权限（允许 / 需审批 / 禁止）、参数上限（比如每轮最多几个候选）、工作目录、网络访问。每次工具调用执行前都要过一遍。

## 5. 执行端，以及碰不到任何东西的在线大脑 {#executors}

还有两块让核心变得可扩展：

- **Executor 接口。** `estimate`、`submit`、`poll`、`collect`、`cancel`（只取消自己的）、`release`、`resident`、`health`。ComfyUI 的所有细节都搬进 `ComfyExecutor`，行为不变，测试全过。FFmpeg 在第四篇成了第二个执行端。LLM 本身也建模成一个工作负载：加载、卸载、正在回答、常驻。
- **在线回退，带隐私开关。** 我加了 Anthropic API 后端（原生工具、原始内容回放以保住缓存、服务端拒答时回退）和 OpenRouter / OpenAI 兼容后端。本地模型跑不了时（视频占着内存，或 LM Studio 出错），配置好的回退链可以在线接着跑这次运行。`allow_online` 默认关，关着就没有任何内容离开本机。

我还想让 Claude Code 和 Codex 能*驱动* aco，但不能借此拿到我机器的 shell。所以 aco 带了一个小 **MCP 服务**，只暴露 aco 自己的工具（出图轮、审阅、状态、项目、记忆 …），每次调用都转发给 daemon，同样的策略照样生效。这些 agent 在一个空目录里运行：Claude Code 关掉自带工具，Codex 用只读沙箱。它们能指挥，但依然碰不到 ComfyUI。

## 6. 回头看 {#lookback}

这是 aco 的核心，也是让"内存吃紧的机器上跑本地 agent"对我真正成立的一次迭代。LLM 是大脑，但身体不归它管；等待是一行数据库记录，所以不花钱；资源先放行再用，从不抢占；结果回来之后怎么办，有一个写下来的地方说了算。

我给这个阶段定的闸门很具体：一句话需求要跑完"查状态 → 出一轮图 → 等待 → 决定 → 出视频"；视频期间 agent 的续跑被暂存、结束后自动接上；全程内存压力不到严重档、没有重复提交；中途重启 daemon，运行仍能走完。

下一篇：[第四篇](../aco-4-a-film-is-a-workflow-zh/)——我想从一个故事做到一部成片，并且决定：片子必须是数据，而不是一段长提示词。
