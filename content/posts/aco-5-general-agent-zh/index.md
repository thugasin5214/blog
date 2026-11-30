---
title: "aco（五）：从视频工具到通用 agent"
subtitle: 我为什么推翻了自己"别重写 OpenClaw"的规则，以及 shell、MCP、视觉和在线大脑怎么都放在同一个编排器后面
date: 2026-11-07
tags: [agents, mcp, permissions, local-llm]
categories: [aco]
draft: true
---

> [!note] 系列：构建 aco，一个本地视频 agent
> 1. [把 LLM 从关键路径上拿下来](../aco-1-llm-off-the-critical-path-zh/)
> 2. [人在回路里，用手机审](../aco-2-human-in-the-loop-zh/)
> 3. [LLM 提议，编排器执行](../aco-3-llm-proposes-orchestrator-executes-zh/)
> 4. [一部片子是一套工作流，不是一段提示词](../aco-4-a-film-is-a-workflow-zh/)
> 5. **从视频工具到通用 agent**（本篇）
> 6. [长故事，和不跑偏的脸](../aco-6-long-stories-steady-faces-zh/)
> 7. [删除就是删除，停止就是停止](../aco-7-delete-stop-services-zh/)
> 8. [第二个本地运行时，以及先问再卸载的调度器](../aco-8-second-runtime-mlx-zh/)
>
> English: [aco, part 5: From video tool to general agent](../aco-5-general-agent/)

第一篇里我写过：把搜索、skill、MCP 做进 aco 等于重写 OpenClaw，这些能力不如把 OpenClaw 当子 agent 来调。十天的真实使用改变了我的想法。这篇讲为什么，以及让这次反转变得安全的那一条规则：**LLM 是大脑；每个工具都由编排器执行并记录。**

[TOC]

## 1. 改变范围的两个时刻 {#moments}

**第一个**是关于我在哪里下指令。之前我都在 AI 编程助手的终端里工作，由它替我驱动 aco。我想去掉这个中间层。我当时写的大意是：*让 aco 能接收我在 Telegram 上发的消息，比如布置任务，收到就放进队列；内存允许的话启动 LLM，进入对话 agent 模式来编排任务；回复之后可以等着或者退出 LLM，编排器继续等待。这样我们就有了一个能对话的 agent，就像远程有你一样。*

这些大部分已经有了（第三篇）。缺的是一个通用 agent 在两次生成*之间*要做的所有事。

**第二个**让它变得具体。我发给 aco 一个社交网站上短视频的链接，让它复刻运镜和动作。它打不开链接——它只有生成工具，别的什么都没有。我的反应在日志里几乎是原话：*你（终端里的助手）也没有专门支持那个网站。aco 后面的 agent 应该自己有能力调用读取工具或其他 tool，自己决定用什么 tool、什么 skill 来完成任务。它是一个完整的 agent，像你，像 OpenClaw 一样。*

## 2. 为什么这次反转很便宜 {#why}

我最初对范围的担心（第一篇 §2），说到底是*副作用在哪里发生*。当 shell 归 agent 所有时，有 shell 的 agent 才危险。而那时的 aco 里，每个副作用都已经经过同一个执行者，带持久化、审批、策略和资源闸门。一个通用工具，不过是这条路再多执行一种工具：

```mermaid
flowchart LR
  B[LLM 大脑<br/>本地 27B · 或在线] -->|只发 tool call| R[Agent 运行时]
  R --> PO{策略 + 审批<br/>+ 资源闸门}
  PO --> GT[生成工具<br/>ComfyUI · FreeVideo · FFmpeg]
  PO --> TB[工具箱<br/>web_fetch · run_command · 文件<br/>skill · 记忆 · send_file]
  PO --> MH[MCP hub<br/>stdio + HTTP]
  PO --> DL[委托<br/>Claude Code · Codex · FreeVideo agent]
  R --> DB[(每次调用和结果<br/>逐字存档)]
```
*大脑自己从不执行任何东西。每个工具，不管通用与否，都走同一个运行时、同一套策略、同一份记录。*

所以 aco 没有接子 agent，而是有了：

- **工具箱**：`web_fetch`、`run_command`（逐条审批，危险操作直接拒绝）、在工作目录里读写文件、skill（包括我自己 skill 目录里 Claude Code 格式的）、agent 自己的记忆、`add_media`、`send_file`。慢工具在后台队列里跑，结果像渲染结果一样等 LLM 加载后再交回。
- **MCP hub**：支持 stdio 和 Streamable HTTP；只读工具直接跑，其余要审批。第一个配上的是一个网页搜索服务。
- **`look`，因为本地 27B 能看图。** 图片缩到 1024&nbsp;px，视频做成六帧的小样表，紧跟在工具结果后面交给模型。有了它，定妆规则就能要求 agent 先*自己检查候选*，再拿给我看。

## 3. 不在本地的大脑和手 {#online}

同一周又来了两个需求：

- **在线大脑。** `/model` 把一个会话的大脑在本地模型、OpenAI、OpenRouter、Claude API、Claude Code 和 Codex 之间切换（需要 `allow_online`；关着就退回本地）。`delegate_agent` 经批准后把一个子任务交给 Claude Code 或 Codex，等着的运行会拿到报告。
- **把整个任务交给 FreeVideo 自己的 agent。** ComfyUI 的 FreeVideo 扩展有自己的视频 agent（Claude Code + FreeVideo 的 MCP）。我要求 aco 支持直接发过去，并且自动完成配置。`/fv` 和 `delegate_freevideo` 每次都要批准，它们从 FreeVideo 的本地 connect 接口拿 MCP 配置，**只写进那一次运行的 `--mcp-config`**，我全局的 Claude Code 配置从不动。

## 4. 有审批，但不折腾 {#permissions}

工具箱里有了 shell，审批就成了主要的摩擦。我要了类似 Claude Code 的权限模式：

- 审批卡片上的 **"始终允许"** 会存一条规则：`cmd:<程序>`、`mcp:<服务.工具>`、`delegate:<agent>`、`round:<模板>`。
- **`/permissions bypass`** 跳过审批。
- **任何模式下都有硬拒绝**：直接访问 ComfyUI 端口、读取 FreeVideo token、杀进程。还有**安装自定义节点、下载模型，每次都要问**，bypass 也一样——这是我明确的决定，因为它们改变的是这台机器之后的每一次运行。

## 5. "为啥需要一个工具？" {#own-tool}

几天后，我对 agent 的思路有了最清楚的一次表达。我想在 Telegram 对话里切换 LM Studio 的模型，助手提议为此做一个专门的工具。我反对：

> 为啥需要一个工具？LLM 应该可以自己通过 bash 来执行，只是要给权限。我希望的是，LLM 是大脑，发出 tool call，编排器来执行，不要过多限制，但是要把要执行的记录下来。如果没有开启 permission auto approve，要等待 approve，编排器负责 forward 给用户要用户 approve，然后根据当前资源情况决定什么时候执行。LLM 在发 tool call 的时候，最好有个 estimate 的资源占用量，这样编排器可以实时决策。

这就成了设计：

- `lms load` / `lms unload` 是**普通的、经审批的命令**，不再被拒绝。
- `run_command` 接受模型给出的可选估计 **`memory_gib` 和 `exclusive`**。编排器只在空闲内存够时才启动已批准的命令；独占命令会等视频跑完、卸载 LLM，并在命令运行期间挡住渲染和 LLM 重载。
- 底下只有一条 `LLMControl` 路径（来自对话、控制台、`va llm use` 或 agent）：检查内存，等正在进行的回答写完，卸载上一个模型。切换只有一种方式。

一句话的原则：**给大脑通用的能力，把"何时"和"要不要"的判断留在确定性代码里，并把一切写下来。**

## 6. 一次诚实的对比 {#compare}

我让助手把 aco 和 Claude Code、OpenClaw 做一次直白的对比——"只看使用感受，不算内部资源适配和调度"。简短的结论：对话、工具、skill、MCP、视觉、权限这些方面，aco 已经是一个通用 agent；回答还是慢一些，因为大脑是一个会为视频让出内存的本地 27B。它有而它们没有的，是第三篇里的那些：不花钱的等待、懂得一台 128&nbsp;GB 机器要和 54&nbsp;GiB 视频模型共处的闸门、每个副作用的记录。

我也意识到，到这时 aco 其实已经不只是视频 agent 了。它是一个**本地多模型宿主**：一个大脑、很多模型、一个调度器决定谁拿内存。视频只是上面最吃资源的那类负载。

## 7. 要紧的收尾工作 {#housekeeping}

同一段时间里，项目从一条长分支变成了经过审阅的 PR，也变成了我愿意公开的样子：

- 删除产物（连同文件，在 ComfyUI 输出目录里只删 aco 自己的原件）、删除会话和整个项目、LLM 加载选项的设置窗口——都来自我每天的使用（第七篇会看到，删除还没做完）。
- **代码注释和文档改成英文**，面向用户的文字通过 i18n 保持双语。
- **计划、设计说明和实测记录移出仓库**，放进本机一个被忽略的目录，公开仓库只放代码和通用文档。

下一篇：[第六篇](../aco-6-long-stories-steady-faces-zh/)——我给了 aco 一整本小说，它拍了一分钟的片子、改了故事，主角的脸还跑偏了。
