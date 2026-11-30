---
title: "aco, part 5: From video tool to general agent"
---


In part 1 I wrote that building search, skills and MCP into aco would mean rebuilding OpenClaw, and that I'd call OpenClaw as a sub-agent for those instead. Ten days of real use changed my mind. This post is about why, and about the one rule that made the reversal safe: **the LLM is the brain; the orchestrator executes every tool and records it.**

[TOC]

## 1. Two moments that changed the scope {#moments}

**The first** was about where I give instructions. Up to then I worked in the AI coding assistant's terminal, and it drove aco for me. I wanted to drop that middle layer. What I wrote was roughly: *let aco take my Telegram messages, put them in a queue, start the LLM if memory allows, go into agent mode to plan and reply, then wait or unload while the orchestrator keeps waiting. Then we have an agent I can talk to, like having you remotely.*

Most of that already existed (part 3). What was missing was everything a general agent does *between* generations.

**The second** made it concrete. I sent aco a link to a short video on a social site and asked it to recreate the camera work and motion. It couldn't open the link. It had generation tools and nothing else. My reaction is in the log almost word for word: *the assistant in my terminal doesn't have special support for that site either. aco's agent should be able to call a reader tool or anything else on its own, and decide for itself which tool or skill to use. It's a complete agent, like you, like OpenClaw.*

## 2. Why the reversal was cheap {#why}

My original fear about scope (part 1, §2) was really about *where side effects happen*. An agent with a shell is dangerous when the shell is the agent's. In aco, by then, every effect already went through one executor with persistence, approvals, policies and resource gates. A general tool is just one more tool that path executes:

```mermaid
flowchart LR
  B[LLM brain<br/>local 27B · or online] -->|tool calls only| R[Agent runtime]
  R --> PO{policy + approval<br/>+ resource gate}
  PO --> GT[generation tools<br/>ComfyUI · FreeVideo · FFmpeg]
  PO --> TB[toolbox<br/>web_fetch · run_command · files<br/>skills · memory · send_file]
  PO --> MH[MCP hub<br/>stdio + HTTP]
  PO --> DL[delegate<br/>Claude Code · Codex · FreeVideo agent]
  R --> DB[(every call and result<br/>stored verbatim)]
```
*The brain never executes anything itself. Every tool, generic or not, goes through the same runtime, policy and record.*

So instead of a sub-agent, aco got:

- **A toolbox:** `web_fetch`, `run_command` (approved per command, dangerous ones refused), reading and writing files in a work directory, skills (including Claude Code–format skills from my own skill folder), the agent's own memory, `add_media` and `send_file`. Slow tools run in a background queue. Their results wait until the LLM is loaded, like render results.
- **An MCP hub:** stdio and Streamable HTTP servers. Read-only tools run directly and the rest need approval. The first one configured was a web search server.
- **`look`, because the local 27B can see.** Images are shrunk to 1024&nbsp;px and videos become a six-frame contact sheet, and they go to the model right after the tool results. With that, the casting rules could ask the agent to *check its own candidates* before showing them to me.

## 3. Brains and hands that aren't local {#online}

Two requests followed in the same week:

- **Online brains.** `/model` switches a session's brain between the local model, OpenAI, OpenRouter, the Claude API, Claude Code and Codex. It needs `allow_online`; if that's off, aco falls back to local. `delegate_agent` hands one sub-task to Claude Code or Codex after approval, and the waiting run gets the report back.
- **Handing a whole job to FreeVideo's own agent.** ComfyUI's FreeVideo extension has its own video agent (Claude Code plus FreeVideo's MCP). I asked aco to support sending a task there, with the setup automated. `/fv` and `delegate_freevideo`, approved every time, fetch the MCP config from FreeVideo's local connect endpoint and write it **only into that run's `--mcp-config`**. My global Claude Code config is never touched.

## 4. Approval without the friction {#permissions}

With a shell in the toolbox, approvals became the main friction. I asked for something like Claude Code's permission modes:

- **"Always allow"** on an approval card stores a rule: `cmd:<program>`, `mcp:<server.tool>`, `delegate:<agent>`, `round:<template>`.
- **`/permissions bypass`** skips approvals.
- **Hard refusals hold in every mode:** direct access to ComfyUI's port, reading the FreeVideo token, killing processes. And **installing custom nodes or downloading models always asks**, even under bypass. That was my explicit decision, because those change the machine for every future run.

## 5. "Why does that need its own tool?" {#own-tool}

The clearest statement of my approach to agents came a few days later. I wanted to switch the LM Studio model from a Telegram chat, and the assistant proposed a dedicated tool for it. I pushed back:

> Why a tool? The LLM can run it with a shell command, it only needs permission. The LLM is the brain and issues tool calls; the orchestrator executes them. Don't over-restrict it, but record everything it runs. If auto-approve isn't on, wait for approval: the orchestrator forwards it to me. Then it decides *when* to run it based on current resources. Ideally the LLM estimates the resource use when it issues the call, so the orchestrator can decide in real time.

That became the design:

- `lms load` / `lms unload` are **ordinary approved commands**, no longer refused.
- `run_command` takes optional **`memory_gib` and `exclusive`** estimates from the model. The orchestrator starts an approved command only when that much memory is free. For an exclusive command it waits for video and unloads the LLM, and it blocks renders and LLM reloads while the command runs.
- Under all of it there's a single `LLMControl` path (from chat, the console, `va llm use`, or the agent). It checks memory, waits for in-flight answers and unloads the previous model, so there is only one way to switch.

The principle in one line: **give the brain general abilities, keep the judgment about *when* and *whether* in deterministic code, and write everything down.**

## 6. An honest comparison {#compare}

I asked for a plain comparison of aco against Claude Code and OpenClaw "in how it feels to use, not counting the resource scheduling". The short version: in conversation, tools, skills, MCP, vision and permissions, aco had become a general agent, and it was still slower to answer because the brain is a local 27B that gets unloaded for video. What it has that they don't is everything in part 3: waits that cost nothing, gates that understand a 128&nbsp;GB machine shared with a 54&nbsp;GiB video model, and a record of every effect.

I also realised that, at that point, aco wasn't really a video agent any more. It's a **local multi-model host**: one brain, many models, one scheduler deciding who gets the memory. Video is just the most demanding workload on it.

