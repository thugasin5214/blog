---
title: "aco, part 7: Delete means delete, stop means stop"
---

After a month, aco did a lot. This last iteration wasn't about new abilities. It was about whether I could **trust** it. When I delete something, is it gone? When I stop an agent, does it stay stopped? Can I start and stop the programs it depends on without opening four terminals? None of this is glamorous, and all of it decides whether I use a tool every day.

[TOC]

## 1. "We've fixed delete several times. Why can't I delete?" {#delete}

That's what I wrote, and I was annoyed. The console said "deleted", but the review page still showed old items, deleted project chats were still there, productions couldn't be deleted at all, and outputs lingered.

Every earlier fix had been local: one button, one view, one table. The real problem was structural. The data for one piece of work was spread over rounds, tasks, artifacts, productions, messages, agent runs, sessions, memories and uploads, and each view had its own idea of what belonged to what. We found three concrete leaks:

- Productions and projects had **no real delete**. Only their outputs could be removed.
- "Approved" log messages were written with **no session**, so after I deleted a chat they reappeared as a "history session".
- **24 review tasks with no project** couldn't be reached by any clean-up (measured).

The fix was a principle rather than another patch: **delete by ownership.** Each entity has one delete function that knows everything it owns:

- A **production** deletes its whole family (a series and all its episodes): task files, tasks, rounds, artifacts and the work folder. It refuses while one of its tasks is submitted or running, pauses itself and cancels its FreeVideo film first. Work that finishes after the deletion is dropped, not written back.
- A **project** deletes messages, agent runs, sessions, memories, packs, uploads and its productions.
- Approvals are logged into the current session. "No project" became a real bucket that can be cleared.
- **The agent is told.** A run waiting on a production that gets deleted is resumed with `{deleted: true}` instead of waiting forever.

## 2. Stop means stop {#stop}

The next day: *I want to stop the agent and it won't stop. We need to be able to clear the waiting queue.*

This one was a real race, and we confirmed it on the live system. A run cancelled at 12:25 was **running again at 12:28**. The cancel happened while the LLM was still answering. When the answer came back, the runtime advanced the run as usual and revived it.

- **Terminal states are terminal.** After every LLM call and every tool call, the runtime checks whether the run was cancelled, and if so drops the result. Advancing or finishing a cancelled run is a no-op.
- Cancelling a run also drops the queued tasks it was waiting for.
- **⏹ Clear queue** (console, API, and Telegram `/cancel all [now]`) cancels live runs, cancels queued renders, fails queued skill jobs and pauses active productions. With "now" it also stops the running task.

There's one honest limit. LM Studio can't abort a request that's already being computed, so a cancelled run's last answer is still computed, then thrown away.

## 3. Stopping halfway {#halfway}

A smaller request with a big effect on daily use: *when I generate four photos and the first one is already wrong, let me stop and delete.* Rounds now have **⏹ Stop** and **⏹🗑 Stop & delete**. The drafts left in the round fail, and the running task is interrupted through the worker. With delete, the round is closed with a cancel decision (so waiting agents and productions are told), and its files are deleted. If the worker is still letting go of a task, the delete is queued and finished on the worker's next loop.

## 4. One panel for local services {#services}

aco depends on programs it doesn't own: ComfyUI with FreeVideo, LM Studio, and sometimes others. Starting them meant remembering commands and folders. I asked for a manual console in aco, one place to start ComfyUI and other local services. It became the **Services** tab:

- Each service shows whether it's up (from a health URL or a port) and the end of its log.
- **Start / stop / restart** buttons, a form to add or edit a service, or edit the YAML directly. The definitions live in a local, untracked `data/services.yaml`; the public repo only has a generic example.
- The aco row can **restart aco itself**. It refuses while an agent is working or a render is running.

The safety rules are the interesting part, and they're the same rules as part 1:

- **aco only stops what it started itself**, identified by pid *and* process start time so a reused pid is never mistaken for ours, or by running the stop command I configured. A ComfyUI I started in a terminal shows as "started elsewhere" with no stop button.
- `protect: renders`: ComfyUI can't be stopped while an aco render is running.
- **Only from this machine.** The API checks the Host and Origin headers and requires a custom header, so another web page or device can't drive it. **The agent has no tool for it.** It's my panel, not the agent's.

## 5. Keeping the private parts private {#private}

The repository is public, so the last change of the month moved the progress and architecture pages out of it. The console still shows them, read from an ignored local folder. All my progress notes, decisions and machine-specific details now live in my own local notes, which every working session updates. The repo holds code and generic docs only.
