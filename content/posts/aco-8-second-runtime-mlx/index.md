---
title: "aco, part 8: A second local runtime, and a scheduler that asks before it unloads"
---

aco's brain has always been one local model in LM Studio. This week I wanted to compare a second local model on the same agent benchmark, and it turned into a small infrastructure change: aco now has a second local runtime (an MLX server), and its scheduler got better at sharing memory between the LLM and everything else. All numbers below are measured on my machine unless marked as estimates.

[TOC]

## 1. The model that wouldn't answer twice {#markup}

The first run of the new model ended after one turn, eight times in a row. The model was fine. It emits tool calls in its own native markup, roughly `<|message_model|>…<|content_invoke_tool_json|>{"name": …, "args": …}<|end_message|>`, and LM Studio returned that as plain text. aco saw a reply with no tool calls and took it as the final answer.

The fix is a small parser in the OpenAI-compatible backend. When tools were offered and the reply text still contains the native markup, aco strips it, keeps any thinking parts as reasoning, and uses the parsed calls if none came through the normal field. The eight runs were marked as harness errors and left out of every comparison. A benchmark that counts its own bugs as model failures teaches you the wrong thing.

## 2. A prompt cache that wasn't there {#cache}

With tool calls working, the runs were slow in a strange way: generation was fast (about 40 tok/s), but 76 % of the wall time went to waiting for the first token. An agent turn resends a long, mostly identical conversation, so prefix caching matters a lot here. Part 1 measured 0.3–0.5 s instead of ~48 s for 17k tokens with my usual model.

So I tested it directly: the same 8k-token prompt three times. Each call took 11.5 s (about 700 tok/s of prefill). For this architecture, LM Studio reread the whole prompt every time.

What I tried next:

| Runtime | Supports the model? | Repeated 8k prefix |
|---|---|---|
| LM Studio | yes | 11.5 s every time |
| mlx-lm 0.32.2 | no (only a draft PR upstream) | — |
| mlx-vlm 0.8.1, default settings | yes, with a built-in tool parser | no reuse (its prefix cache is off by default) |
| mlx-vlm 0.8.1, `APC_ENABLED=1` | yes | 13.8 s first, **0.3 s** after |

With the automatic prefix cache on, agent turns mostly start answering in 1–5 s. That was enough reason to integrate it.

## 3. Adding a runtime without adding a new kind of thing {#runtime}

The rule from part 3 still holds: the orchestrator is the only part with side effects, and the LLM is a resource it schedules. So the MLX server isn't a new subsystem. It's a second implementation of the four things aco already asks of a local LLM: list models, load, unload, and "is it loaded".

- **Naming.** MLX-format folders appear as `mlx:<publisher>/<model>` next to LM Studio's models. By default aco reads LM Studio's model folder, so nothing is downloaded twice. Switching is the usual `va llm use …`.
- **One model, one process.** Loading starts mlx-vlm's OpenAI-compatible server with that model in its own process group. Unloading stops it.
- **Only what it started.** Same rule as the services panel in part 7: aco stops the server only if it's the one in its own pid file, never a server I started by hand.
- **Isolated install.** The runtime lives in its own virtual environment under `data/`. My global Python's mlx install was already broken by a dependency conflict, which was a good reminder not to share one.

The LLM's schedule also had to cover this runtime, and there were gaps:

- **Idle TTL.** LM Studio unloads idle models by itself, and the MLX server doesn't. aco's heartbeat now applies the same rule (5 minutes idle, 20 while a session is active).
- **Memory planning.** I had estimated this model at about 20 GiB. The measured peak was **40.7 GB at ~51k tokens of context**, and **62.7 GB at ~147k**, once a long benchmark run grew without a limit. aco now records the highest measured peak per model and plans with it. The weights-based guess is only a fallback.
- **Bounded caches.** The prefix cache gets a memory budget (8 GB by default) and its SSD tier lives under `data/` with a size cap (10 GB). The default location had quietly grown to 20 GB in my home directory.
- **Context limit.** aco's configured context length is passed to the server as its KV limit, so the 147k case can't happen again.

## 4. Asking the server whether it's busy {#offload}

The memory numbers led to the more interesting change. A 40–60 GB LLM and a 55 GiB video render don't fit together on one machine (part 1). For video, aco always unloaded the LLM. For other memory-hungry work, like a big image model or a heavy command, it either waited or unloaded based on its own bookkeeping: "am *I* waiting for an answer?"

That question was wrong. The benchmark talks to the inference server directly, and so do CLI tools. The daemon couldn't see those requests, so it could unload a model in the middle of someone else's answer.

Now the scheduler asks the server itself:

- **MLX:** the server's metrics endpoint reports requests in flight, the queue depth and the time of the last request.
- **LM Studio:** the model's status in `lms ps`. If that field can't be read, aco falls back to its own bookkeeping, which can wait too long but never unloads too early.

The rule, with two settings:

| Setting | Default | Meaning |
|---|---|---|
| `llm_offload_when_needed` | on | When a render or command needs memory the LLM holds, unload the LLM server if it is idle |
| `llm_offload_min_idle_s` | 30 s | "Idle" means no request in flight, from any process, and nothing in the last 30 s |

With the setting off, only video and exclusive work unload the LLM, and they still wait for in-flight inference to finish. That protection isn't configurable: earlier this month the machine froze and rebooted under memory pressure.

While writing this, a benchmark run was using the MLX server. The daemon saw "1 request in flight" and left it alone.

