---
title: "aco, part 6: Long stories and faces that stay the same"

---


This was the densest iteration: about two days, a dozen PRs, all driven by trying aco on the things I actually wanted to make. It produced four lessons. Two are about the video model, and two are about how an agent should behave on long jobs.

[TOC]

## 1. Are we controlling it too tightly? {#control}

It started with a question I asked myself. I'd asked aco's agent to make a video from a casting photo, and the character in the video drifted away from the photo. I wondered whether aco's fine-grained control (templates, slots, tiers) was the problem. Would it be better to just hand the prompt to ComfyUI's own agent?

Looking at the run answered it. The control wasn't the problem. **The agent hadn't used what it had.** There were LoRAs installed that could pin that character, and the agent didn't know they existed. A general agent can only make good choices about assets it can see.

So:

- **A LoRA catalog in the agent's prompt.** aco lists installed LoRAs, reads each one's base model from the file, and adds my notes from a local `loras.yaml` (trigger words, recommended weights, what it's for). A `character-consistency` skill explains when to use which.
- **Templates for character LoRAs on FLUX.2 Klein** (text-to-image and edit).
- **H3 video LoRAs through FreeVideo's own LoRA node**, so no new custom nodes: `h3-lora-ref` (character reference + up to three LoRAs) and `h3-lora-flf` (first frame + optional last frame). I found a public collection of H3 LoRAs. Its catalog said 136; listing the files gave 420 files and 141.7&nbsp;GB (measured). With my approval for each, we downloaded ten, mostly camera moves (crash zoom, dolly zoom, bullet time) and motion styles.

## 2. Where H3 decides a face {#face}

I tested with a fictional adult character, AI-generated and not a real person. The casting image looked right; the video face didn't. Measuring instead of guessing found the cause:

| Finding | Measured |
|---|---|
| FreeVideo's two-pass path at 576×1024 renders a **288×512 base** first, then upscales 2× | the face is decided in that tiny base, and comes out as someone else |
| A **native 480×864 single pass** with one character sheet as reference | keeps the face: 854&nbsp;s, peak 55.6&nbsp;GiB |
| **Two reference images** (full body + face close-up) | crashed in Apple's MPSGraph (SIGSEGV) while encoding the references, 3 / 3 runs |
| First + last frame in one pass | the keyframes turned into noise; they need two passes (upscale factor 1.2) |

So a `native-portrait` tier became the default for close-ups, two-reference setups are avoided on this Mac, and keyframe templates force the two-pass path. A full-body shot still loses some facial detail. A face-repair pass (crop, redraw from the casting photo, paste back) is still on my list.

## 3. From one-minute films to faithful episodes {#episodes}

The next complaint was mine too. I gave aco a novel and got back a short, summarised film. I wanted every detail, as a longer series. Three changes:

- **A faithful mode.** Adaptation keeps every scene, beat and line, never merges or renames characters, and turns interior monologue into something visible on screen. The storyboard is written **scene by scene**, with an engine option `chunk_by`: one LLM call per upstream item, with the lists concatenated. A 5-minute episode with 35–50 shots fits inside the LLM's reply size. A time budget is split across scenes by weight.
- **A direction stage before the storyboard.** I asked whether the agent could design the camera work for the whole script. We distilled a `film-direction` skill from the MIT-licensed DirectorSKILL (its 20 "director lenses", condensed). It designs one camera language per film or series. I can name a style myself in chat or settings; otherwise it proposes two or three options and asks me to pick. The storyboard must follow it.
- **One generation is 5 or 10 seconds.** That's a hard limit of the video model. So `max_clip_seconds` caps every shot, with one rewrite if a shot is too long, and a longer moment becomes consecutive continuation shots that are joined in the edit.

Then I asked the obvious question: *why should I feed it a chapter at a time? I'll send the whole novel and let the agent split it and plan.* That became `novel-series`:

```mermaid
flowchart LR
  N[whole novel] --> C[split chapters<br/>in code]
  C --> S[chapter notes<br/>one LLM call per chapter]
  S --> P[episode plan<br/>approved once]
  P --> O[bible · casting · cast cards · direction<br/>decided once for the series]
  O --> E1[episode 1<br/>adapt → storyboard → shoot → edit]
  E1 -->|handoff when shot| E2[episode 2]
  E2 -->|handoff| En[episode n]
```
*The book never goes into the LLM at once. Characters and style are decided once. Each episode is its own production, created only when the previous one has finished shooting.*

Chapter splitting is code (Chinese and English chapter headings, falling back to length). Each episode gets "previously on" summaries. How much I review per episode (`episode_review`: final / storyboard / all) and whether it starts shooting by itself (`auto_shoot`) are settings.

## 4. "I said don't change the text" {#faithful}

I had said explicitly not to change the story, and the screenplay still changed it. When we traced it, the model wasn't disobeying. **It had never seen the original.** The agent passed the file's *path* as the story text. Ingest also truncated long sources silently. So the adaptation was working from a fragment, or from a summary the agent wrote itself.

The fixes go deeper than a prompt line:

- A text-file source is read **in full** (only inside aco's data folder, in UTF-8, GB18030 or Big5). A story "text" that is just a path is read as that file. The length cap is a setting, and any truncation is reported.
- **In faithful mode, a failed source stops the production** instead of carrying on with less.
- The agent's rules say: never summarise, rewrite or merge the text before handing it over.

## 5. Long jobs: no output caps, no re-queuing, no polling {#long-jobs}

Running whole novels on a local thinking model exposed failures that never showed up on short tasks.

**Retries kept failing.** The LLM's output was being cut at an 8,192-token cap. A thinking model writes thousands of tokens before it answers, so the cut response was invalid and got retried, again and again. Worse, the agent re-ran the stage with a different key each time, and **17 adaptations queued up**. Now:

- LLM replies have **no output cap by default**, and every call records its finish reason and the length of its text and thinking.
- **A running skill stage can't be queued again**, whatever key is passed. The refusal says how long it has been running. A long adaptation takes 10–20 minutes.

**The agent kept polling.** I kept seeing *"you made this exact call 3 times in a row"*. The repeat guard was doing its job, but why was the agent calling `get_production_plan` over and over? Because it had no other way to wait for a stage. My proposal was to treat it like everything else in part 3: there should be a queue of tool requests, the LLM worker takes from it only when it's idle, and the result goes back to the agent when it's ready. The implementation:

- **Agents never poll.** `run_stage` waits until the stage stops running; `create_production` and `review_stage` wait until the production needs me or is done; there are explicit `wait_for_stage` / `wait_for_production` tools. The run parks as `waiting_event`, exactly like a render.
- The stage listener resumes the agent *after* the engine has started the next stages, so the agent sees a current plan. Restart recovery resolves these waits too.

I also removed the agent's 40-step limit (0 = unlimited is now the default). The repeat guard is still there to stop a run that loops on one call.

