---
title: "aco, part 2: A human in the loop, from my phone"
---


Part 1 ended with an orchestrator that could make an image reliably. That alone isn't very useful. Generations take seconds for images and minutes for video, and whether a face is "right" is something only I can decide. This iteration was about where I stand in the loop. 

[TOC]

## 1. The problem: I'm not at my desk, and taste is not automatable {#problem}

The rhythm I wanted is the one every photographer knows. Shoot a few, pick one, say what's wrong, shoot again. The waiting happens without me, the choosing happens with me, and I want to do the choosing from wherever I am.

Two design questions followed from that:

- **What is the unit I review?** One image at a time is too slow, and a free-form gallery has no structure.
- **What runs while I'm deciding?** In the first architecture the LLM was the expensive part (~20&nbsp;GiB, warm-up). Waiting for me must not cost anything.

## 2. Rounds, packs, and two review surfaces {#rounds}

My answer to the first question was the **round**: one request produces N candidates (same parameters, different seeds), and the round is what I review. A round can be approved (pick one), tweaked (fixed seed plus a parameter change, which makes a new round), or rejected with a note (which also makes a new round). The task DAG groups by round, so the history of a character reads like a contact sheet with arrows.

What I picked had to stay put, so I added **baseline packs**: versioned, locked assets (a character's reference image, a style reference, motion parameters). A later task refers to `@pack:name`. Locking makes a new version. Versions are never rewritten. If I change my mind, the old asset comes back as a newer version.

For the second surface I deliberately split the work:

- **Telegram** is for notifications and quick picks: candidates sent *as files* (Telegram compresses photos), inline buttons for pick 1…N / tweak / reject, and commands such as `/status`, `/pause` and `/cancel` that run directly without waking the LLM. A whitelist of chat IDs.
- **The local review page** is for real comparison: candidates side by side next to the locked pack, keyboard shortcuts (1–9 pick, F tweak, R reject), and usable on a phone over the local network. Telegram can't show four images side by side or step through a video frame by frame. Its bot upload limit is ~50&nbsp;MB. And anything sent through it leaves the machine.

Both surfaces call the same orchestrator functions. There is no "Telegram logic".

One small rule made it feel natural. **If a round is waiting for review, whatever I type is a note on that round.** "Too young, longer hair" with no button press becomes a rejection with a note, linked in the DAG. Starting a new line of work takes an explicit "new request:".

And the rule that answers the second question: **no LLM inference while a round waits for me.** The LLM is loaded with a TTL and unloads itself when idle. Waiting costs nothing.

## 3. Sessions and project memory, and who may write it {#memory}

The planner was stateless at first. Each call rebuilt a small context from the database: project, pack, the last three prompts. So "the previous one" or "like before" were often lost. And the preferences I'd built up in a project ("35&nbsp;mm, cinematic, polished CG close to real") had nowhere to live.

I proposed the structure: **a project has several sessions, and project memory is shared across them.** Four layers go into every call:

| Layer | Lifetime | Who writes |
|---|---|---|
| Project memory (characters, style conclusions, preferences, taboos, decisions, each with its source) | Permanent, versioned, can be rolled back | **The LLM proposes, I approve** |
| Session summary | The session | Automatic, when the session gets long |
| Recent messages, verbatim | The session | Automatic |
| Live state (packs, rounds waiting for review) | Read fresh each call | The system |

The important line is "the LLM proposes, I approve". A summary or "lesson learned" written by a model can be wrong, and once it's in memory it gets treated as fact in every future session. That's memory pollution. So after each approve or reject, the LLM may propose up to three memories, and they appear with **Remember / Ignore** buttons. Only the ones I accept go in.

## 4. Designing every prompt around the prefix cache {#cache}

This is the part of the iteration I'm proudest of, because a measurement changed how every prompt in the system is assembled.

I had asked why planning was slow. Measured on LM Studio with the 27B:

- A 17.4k-token context computed cold: **~48&nbsp;s**.
- The same prefix with only the ending changed: **0.3–0.5&nbsp;s**.
- Change one character near the start: the whole thing is recomputed.
- The engine keeps several caches at once; switching back to an old prefix still hits.

So the order of the context is a performance decision. The rules I set:

1. **Stable prefix order.** System rules → template descriptions (static) → project memory (rarely changes) → session summary (changes only when compacted) → session messages (append-only) → **last** the live state and the new message. Timestamps, counters and memory figures must never appear in the prefix.
2. **Append-only history.** Messages are replayed exactly as they were, never rewritten. Compaction is the only point that rewrites the prefix, so it's rare and followed by a warm-up.
3. **Prewarm.** After the LLM is reloaded (for example after a video), the orchestrator sends the current session prefix once with `max_tokens=1` in the background, so my next message doesn't wait 48&nbsp;s.
4. **Keep it observable.** Every call records prompt tokens and time to first token, and the chat bubble shows whether the cache probably hit.

Later, when the agent made tool calls (part 3), the same rules extended naturally: replay the agent's reasoning and tool results verbatim within a run, and compact finished runs. Measured: **74–92% reuse within a run, 40–55% for the next run**. The ordering also maps one-to-one onto cache breakpoints if the brain is an online model. So when I added Claude as a backend, nothing about prompt assembly changed.

I also tested switching thinking off. On this model `reasoning_effort` and `enable_thinking` had no effect. `/no_think` took one plan from 14.4&nbsp;s to 9.3&nbsp;s. I kept it optional and off: understanding mattered more to me than five seconds.

## 5. Smaller decisions that came from using it {#small}

- **Decisions can be reopened.** An approved round can go back to review. The old decision stays in the history, and a pack restores the previous asset as a new version.
- **Two levels of manual control.** A parameter form on any task (fields from the template's slots, with ranges) that makes a new round. And a full round trip with ComfyUI: export the exact workflow a task ran, edit it in the ComfyUI canvas, import it back with a diff and a graph check (including dangling links), trial-run it at the lowest tier, then promote it to a user template. Only the tiers that were actually tried get marked as measured.
- **Unmeasured video tiers don't fail.** If the planner picks HD video that was never measured, it queues the closest measured tier and offers a "try HD anyway" button.
- **Bilingual.** The console and every server-side message go through one dictionary (English and Chinese). The planner answers in the language I wrote in.

