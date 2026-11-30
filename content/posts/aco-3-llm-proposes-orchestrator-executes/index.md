---
title: "aco, part 3: The LLM proposes, the orchestrator executes"
---


By the end of part 2 the planner produced one constrained JSON plan per message. That's fine for "four more like #2 but older". It can't do the thing I actually wanted: *"check what's free, make a casting image, wait for it, look at it, then make a video from the best one."* That needs a loop: act, wait, see the result, decide.

The trap was obvious. A normal agent loop is a thread that keeps the conversation (and the model) alive while tools run. On my machine, the tool that runs is a video that needs the LLM's memory. So this iteration was about making a real agent that **gets out of the way while it waits**. The idea of the loop, the parking and the policy layer are mine; the AI assistant wrote most of the implementation and tests.

[TOC]

## 1. The shape I wanted {#shape}

I put it to the assistant in roughly these terms: the LLM issues tool calls, the orchestrator executes them, and the scheduler decides *when* to hand the results back, depending on resources. Handing results back to the LLM is itself a job that needs memory, so it goes through the same queue as a render.

Before designing around that, I checked the premise. On LM Studio, the 27B's native tool calling worked: it called `get_status` before `queue_round` without being told to. The prefix cache still hit after a tool round trip, with 1,235 new tokens and a first token in 0.64&nbsp;s (measured).

## 2. A run is a conversation, not a thread {#runs}

An agent **run** is stored, step by step, in SQLite: every assistant message with its tool calls, every tool result, written *before* the next step starts. A run's state says what it's waiting for:

```mermaid
stateDiagram-v2
  [*] --> running: my message
  running --> waiting_event: wait_for_round / production
  running --> waiting_resources: LLM gate says no
  running --> waiting_user: approval / ask_user
  waiting_event --> running: round finished (per policy)
  waiting_resources --> running: render finished
  waiting_user --> running: button / answer
  running --> done: final reply
  running --> failed: LLM error
  running --> cancelled: /cancel
```
*Every wait is a row in a database. The daemon can restart at any moment and the run continues from its last step.*

So while a video renders, there is no thread holding a conversation open, and no LLM in memory. When the render finishes, an event wakes the run, the LLM is loaded (prewarmed with the run's own prefix, see part 2), and the conversation continues as if nothing happened.

Tools come in classes:

- **Read-only** (`get_status`, `list_rounds`, `get_pack` …) run at once.
- **Actions** (`queue_round`, `tweak`, `redo_round` …) carry an idempotency key made of run + step + call ID, so a recovered run never does the same thing twice.
- **Long waits** (`wait_for_round`) park the run.
- **Approval** tools (pick-and-lock, promote a workflow, an unmeasured video tier) put the run in `waiting_user` with buttons in the console and in Telegram, unless I authorised it in that same message.

## 3. A resource manager instead of a fixed threshold {#resources}

Part 1's memory gate was a fixed threshold. With an agent and renders competing, I wanted something closer to how [vhotseat](https://github.com/wandermyz/vhotseat) shares one GPU between a local LLM and ComfyUI. Admit work before it loads; never interrupt work that's already running; batch submissions to cut hand-overs.

```mermaid
flowchart TB
  subgraph RG[Render gate: before every submission]
    r1[estimate peak + time<br/>learned per template × tier] --> r2[exclusive model?<br/>wait for LLM answer, then unload]
    r2 --> r3[model family change?<br/>release the previous one]
    r3 --> r4{queue idle · free ≥ peak + margin<br/>· pressure not critical}
    r4 -- no --> r5["/free → unload LLM → wait ≤ 10 min"]
    r4 -- yes --> r6[mark render_active → submit]
  end
  subgraph LG[LLM gate: before every local load or call]
    l1{exclusive render in this process?} --> l2{exclusive job queued or running<br/>in ComfyUI, from any process?}
    l2 --> l3{memory pressure critical?}
    l3 -- all no --> ok[admit]
  end
```
*Two gates, both checked before anything loads or submits. Neither ever interrupts work that is already running.*

Things worth calling out:

- **Estimates are learned.** Peak memory, run time and load time are averaged per (template, tier) from past runs, with the model registry as the fallback. FreeVideo adapts how much of the model it keeps resident to free memory. For it the gate uses the registry value, because its observed peak depends on what else was running.
- **The LLM gate asks ComfyUI directly.** If a video is queued or running in ComfyUI, even one I submitted by hand from the canvas, the LLM doesn't load. That's what makes the "never touch what isn't ours" rule from part 1 workable in practice.
- **One queue, with priorities.** My interactive messages come before agent continuations, which come before background trials. Waiting time ages a job's priority so nothing starves. Same-family jobs run back to back (four images in a row, no LLM call in between), because switching costs are counted in the ordering.
- **A queue tab in the console** shows what's running now, the ETA plan, agent runs and a memory chart.

## 4. A policy layer: the runtime may not change what a task means {#policy}

The part I insisted on most was a **policy layer**. When a render result arrives, *something* has to decide what happens next. I didn't want that something to be ad-hoc code, or the LLM by default.

| Result | Next step (from `policies.yaml`) |
|---|---|
| Success, and the round is part of a pipeline | `auto_next`: queue the next step, the LLM is not woken |
| Out of memory | `retry`: same parameters and **same seed**, N times as written in the policy |
| Lost / other failure | `resume_llm` |
| Anything the policy doesn't cover | `resume_llm`: give it back to the LLM |

The principle: **automatic retries, downgrades and rollbacks must be written in the policy file.** The runtime must never quietly change the meaning of a task: a lower tier, a different seed, a "close enough" model. Whatever isn't written goes back to the LLM, which can see the result and decide.

The same file holds the **execution policy**: per-tool permission (allowed / needs approval / forbidden), parameter limits (such as the maximum candidates per round), working directories and network access. Every tool call is checked against it before it runs.

## 5. Executors, and online brains that still can't touch anything {#executors}

Two more pieces made the core extensible:

- **The Executor interface.** `estimate`, `submit`, `poll`, `collect`, `cancel` (only our own tasks), `release`, `resident`, `health`. All the ComfyUI specifics moved into `ComfyExecutor`, with no behaviour change and all tests passing. FFmpeg became the second executor in part 4. The LLM itself is modelled as a workload with load, unload, in-flight and resident.
- **Online fallback, behind a privacy switch.** I added backends for the Anthropic API (native tools, raw-content replay so caching works, falling back when the server refuses) and for OpenRouter / OpenAI-compatible APIs. If the local model can't run (a video holds the memory, or LM Studio errors), a configured fallback chain can continue the run online. With `allow_online` off, which is the default, nothing leaves the machine.

And I wanted Claude Code and Codex to be able to *drive* aco, without getting shell access to my machine through it. So aco ships a small **MCP server** that exposes only aco's own tools (round, review, status, project, memory …) and forwards each call to the daemon, where the same policies apply. Those agents run in an empty working directory: Claude Code with its built-in tools switched off, Codex in a read-only sandbox. They can direct; they still can't touch ComfyUI.

