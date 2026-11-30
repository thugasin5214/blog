---
title: "aco, part 1: Taking the LLM off the critical path"
---

> [!note] Series: building aco, a local video agent
> 1. **Taking the LLM off the critical path** (this post)
> 2. [A human in the loop, from my phone](../aco-2-human-in-the-loop/)
> 3. [The LLM proposes, the orchestrator executes](../aco-3-llm-proposes-orchestrator-executes/)
> 4. [A film is a workflow, not a prompt](../aco-4-a-film-is-a-workflow/)
> 5. [From video tool to general agent](../aco-5-general-agent/)
> 6. [Long stories and faces that stay the same](../aco-6-long-stories-steady-faces/)
> 7. [Delete means delete, stop means stop](../aco-7-delete-stop-services/)
> 8. [A second local runtime, and a scheduler that asks before it unloads](../aco-8-second-runtime-mlx/)
>
> 中文版：[aco（一）：把 LLM 从关键路径上拿下来](../aco-1-llm-off-the-critical-path-zh/)

This series is a working log of my on going project **aco**, a local agent that orchestrate ai video / image generation end2end. Each post covers one iteration: what I ran into, how I thought about it, which architectural choice I made, and what I would keep. The code is public at [thugasin5214/aco_lw](https://github.com/thugasin5214/aco_lw).

> [!note] Made with an AI assistant
> I built aco together with an AI coding assistant (Claude Code). Most of the code was written in that collaboration, and so were many of the test loops. The problems, the architecture, the decisions along the way and the reading of the results are mine, and so are the mistakes. When I quote what I said, I'm quoting what I typed into that conversation.

[TOC]

## 1. Where I started {#start}

On my machine it I run:

- **ComfyUI**, with FreeVideo driving **MiniMax H3** for video, and FLUX.2 Klein and Z-Image for pictures.
- **LM Studio**, serving a 4-bit Qwen3.8-27B as my everyday local LLM.
- Virtual machines for some specific sandbox tasks, and the rest of a normal desktop.

What I wanted sounded simple. I tell an agent in plain words what I want: a casting photo, a short clip, later a whole story. It works out the steps, make the plan, tool calls, drives ComfyUI, and comes back to me with candidates I can pick from, ideally on my phone. Everything stays on this machine.

My first attempt was the obvious one. I gave OpenClaw the local 27B as its brain and a small bridge script to ComfyUI, and let it "take over". It worked, once. A single agent run took **85.2&nbsp;s** (measured), exited cleanly, and wrote a correct report. It could query ComfyUI's queue, and it released memory with `/free` only when the queue was idle.

On paper that was a success. Looking at it more closely, it had only proved the easiest part: read some facts, write a report. Everything that actually worried me was still untested.

## 2. What worried me {#concerns}

I wrote the worries down before writing any code. Five of them shaped everything that followed.

1. **The LLM sat on every step of the critical path.** Every action cost a round of agent reasoning, about 85&nbsp;s each time, and the output was not deterministic. Letting a 27B model edit ComfyUI node graphs directly invites wrong node IDs, mismatched types and out-of-range values. A video takes minutes. A video that fails because the model typed `"steps": 80` takes minutes for nothing.
2. **Memory was a shared resource that nobody was managing.** The LLM takes ~20&nbsp;GB. I didn't know what video generation would peak at. If both were resident with the VM, macOS would start swapping, and then everything would slow down or ComfyUI would crash.
3. **Safety lived in the prompt.** "Don't kill apps, don't change configs, don't download models" was only a request. An agent with shell access can break any of those rules.
4. **Nothing was recorded.** If a generation failed halfway, or ComfyUI restarted, nothing remembered what had been submitted. That meant duplicate submissions, or results that were silently lost.
5. **Scope.** Telegram, memory, search, skills, MCP and vision checks, all at once: that was rebuilding OpenClaw, not a "lightweight" agent.

## 3. The decision: a deterministic orchestrator owns every side effect {#decision}

My conclusion was to split the system in two:

- **A deterministic orchestrator** does everything that has a side effect: submitting, polling, releasing memory, retrying, recording.
- **The LLM is an optional planner, still the real brain but out side orchestrator.** It translates what I say into a constrained plan. Without the LLM the system still works, from a command line or a task file.

```mermaid
flowchart LR
  me([Me]) -->|plain words| P[LLM planner<br/>optional, loaded on demand]
  me -->|CLI / task file| O
  P -->|constrained JSON plan| V{schema +<br/>/object_info check}
  V -->|valid| O[Orchestrator<br/>the only side-effect path]
  V -->|invalid| P
  O --> G[Memory gate]
  G --> C[(ComfyUI :8188)]
  O --> DB[(SQLite + manifest.json<br/>per task)]
```
*The first architecture. The LLM can only produce data; everything that touches ComfyUI goes through one path in code.*

A few rules came with it. They are still in the project's hard rules a month later:

- **The LLM never touches ComfyUI or a shell directly.** It proposes; the orchestrator executes. Limits are enforced in the tool layer, not in the prompt.
- **Templates and tiers instead of free-form graphs.** Each ComfyUI workflow I already trusted (exported API JSON) became a template, with a `slots.yaml` that maps named parameters to node fields, with types and ranges. Production tasks can only pick a tier (an image at 1280×720, a video starting at 640×384×3&nbsp;s and stepping up). A new model means a new template folder and one measured record; the orchestrator code doesn't change. That mattered, because I knew the video model would change.
- **Memory is a first-class resource.** Before every submission, check what's free against the model's measured peak.
- **Every task is reproducible.** Parameters, seed, template version, timings and peak memory go into a `manifest.json` next to the output.
- **Never touch what isn't ours.** Don't cancel or release tasks or models this system didn't submit. Refuse `/free` while the queue isn't empty. Don't change ComfyUI's startup parameters or the global LM Studio config.
- **Every number is labelled measured or estimated.** The original trial notes contained guesses ("BF16 takes 54&nbsp;GB", "cold start takes a minute or two") that were already being repeated as facts.

## 4. Phase 0: measure before building {#baseline}

The biggest unknown, video peak memory, decides whether the LLM and the video model can share the machine. So I moved it to the very first step, before any orchestrator code. I asked for a small sampler: `vm_stat`, the memory pressure level, and the RSS of ComfyUI and LM Studio, every 0.5&nbsp;s. Then I measured. All numbers below are measured, from one to three runs each.

| What | Measured |
|---|---|
| LLM load (27B, 4-bit) | 15.4&nbsp;s (3 runs, identical) |
| LLM unload | 0.3&nbsp;s |
| LLM resident size | 19.3–19.9&nbsp;GiB |
| `lms load --ttl` idle unload | works (ttl 20&nbsp;s → unloaded at 45&nbsp;s) |
| Image, FLUX.2 Klein 1280×720, cold / warm | 23.0&nbsp;s / 11.4&nbsp;s |
| ComfyUI `/free` | RSS 7.8 → 0.8&nbsp;GiB, system available +7.6&nbsp;GiB |
| Video, H3 640×384, 3&nbsp;s, peak | 53.4–54.2&nbsp;GiB |
| Video with the 27B still loaded | min available 16.2&nbsp;GiB, pressure "warning", +3.7&nbsp;GiB swap |
| Video with the 27B unloaded | min available 36.9&nbsp;GiB, pressure normal, no swap |

Three things in this table changed the design:

- **Loading the LLM is cheap.** I had expected a minute or two. It takes 15&nbsp;s, so the 85&nbsp;s in the OpenClaw trial was agent reasoning, not loading. That made "wake the LLM on demand, unload it when idle" the obvious default. I didn't need to keep it resident.
- **Video doesn't shrink for the LLM.** FreeVideo takes ~54&nbsp;GiB whether or not the 27B is there. With both loaded, the machine goes into memory pressure and swaps. So by default the LLM is unloaded before a video is submitted (cost: 15&nbsp;s to reload), and kept loaded for images.
- **Process RSS lies on Apple Silicon.** During video, ComfyUI's RSS showed 2–4&nbsp;GiB because Metal allocations aren't counted. The gate has to read system-wide available memory and the kernel's pressure level, with model peaks taken from what FreeVideo itself reports. The first threshold was 54&nbsp;GiB peak + 8&nbsp;GiB margin ≈ 62&nbsp;GiB free.

## 5. Phase 1: an orchestrator, an image loop and a dashboard {#phase1}

With those numbers in hand, phase 1 was plain engineering. The interesting parts were the ones that protect against the worries in §2:

- **One state machine, validated in one place.** `draft → validated → waiting_memory → submitted → running → review → done / rejected / failed / timeout`. Every transition is checked and logged.
- **Write the job ID before you submit.** The orchestrator records the ComfyUI `prompt_id` first, then submits. On restart, it reconciles each submitted or running task against `/history` and `/queue`. It never resubmits automatically.
- **Release carefully.** `/free` only when our task is done *and* the queue is idle, and the queue is checked a second time right before the call. There's a race where I could have queued something by hand in between.
- **A read-only web dashboard** on port 8790: memory and pressure, the queue, whether the LLM is loaded, a DAG of tasks (casting image → image-to-video), a pipeline view per task with timings, and a gallery.

The gate for phase 1 (G1) was concrete. Generate an image, `kill -9` the process while it's running, restart. The image took 21&nbsp;s. After the restart, the orchestrator only reconciled: ComfyUI's history showed **exactly one submission** (measured).

## 6. Looking back {#lookback}

A month later, almost everything in aco has changed except these decisions. The LLM became a full tool-calling agent (part 3), and later a general agent with shell, MCP and online models (part 5). That only worked *because* there was already one path for side effects, one place that knew about memory, and one record per task. Each new ability was just one more tool that the orchestrator executes.

The one thing I got wrong was scope. I said "don't rebuild OpenClaw" and planned to call it as a sub-agent for search and skills. Five weeks later I built those abilities into aco anyway, and they turned out cheap because of this foundation. Part 5 tells that story.

Next: [part 2, a human in the loop](../aco-2-human-in-the-loop/). Aesthetic decisions are mine, and I wanted to make them from my phone.
