---
title: "aco, part 4: A film is a workflow, not a prompt"
---

With an agent loop that can wait cheaply (part 3), the next step was the one I'd been aiming at all along. Give it a piece of fiction, and get back a film: screenplay, casting, storyboard, keyframes, shots, edit, final cut. A review gate between stages, so nothing moves on until I've approved it.

I could have written that as a long system prompt and let the agent improvise. I told the assistant I wanted the opposite. **The focus is infrastructure and extensibility, and the novel is just one workflow running on it.** This post is about that infrastructure, and about the first test film that showed me where it was weak.

[TOC]

## 1. What I borrowed, and what I didn't {#arcreel}

Before designing anything I asked for a close read of ArcReel, an open-source novel-to-video project. It's AGPL-3.0, so the rule was **ideas only, no code**. The ideas I took:

- **An authoritative plan on the server.** The agent asks "what's the plan, what's next, what am I allowed to do now" and gets an answer computed by code. It doesn't keep its own state machine or judge progress from files or chat memory.
- **Artifact freshness.** Every artifact is current, stale or missing. Changing something upstream only makes its dependants stale.
- **The main agent only orchestrates.** The long source text doesn't sit in the main agent's context. Skills read it themselves from a path.
- **The LLM only writes the visual layer, under a strict schema.** A schema violation is kept as a draft with a list of what's wrong, not thrown away and regenerated blindly.

Where aco differs: it's local-first with memory scheduling (ArcReel is mostly online APIs), and **the workflow is data** (YAML), not a fixed set of modes in code.

## 2. Five generic parts {#parts}

```mermaid
flowchart LR
  Y[workflows/*.yaml<br/>stage DAG] --> PE[Plan engine<br/>deterministic]
  A[(Artifact store<br/>versions · lineage · stale)] --> PE
  PE -->|next_action, permissions| AG[Agent / console / Telegram<br/>same plan]
  PE --> SK[SkillExecutor<br/>SKILL.md → JSON + schema]
  PE --> RN[Render stages<br/>fan-out per character / shot]
  PE --> FF[FFmpegExecutor<br/>executes a timeline]
  SK --> A
  RN --> A
  FF --> A
```
*None of these parts knows what a novel is. "Novel to film" is one YAML file and a handful of skills.*

1. **Workflow specs.** A stage declares its `kind` (skill / render / tool), its inputs and outputs (with a schema), `fan_out` (one item per character, scene or shot), its `gate` (review or auto), and which skill or template and tier it uses. An ad or a music video would be a new YAML plus a few skills. No new code.
2. **An artifact store with lineage.** Screenplay, bible, character sheets, storyboard, keyframes, shots, timeline and final cut are typed and versioned. Each one records a fingerprint of the inputs it was made from. **Change one character, and only the keyframes and shots that used that character go stale.** Old versions stay, so I can roll back.
3. **A deterministic plan engine.** It computes each stage's state (completed / ready / active / review / blocked / stale), the next action, what's allowed, and an ETA for the whole film. The agent's tools (`get_production_plan`, `run_stage`, `review_stage`), the console and Telegram all read the same plan.
4. **A SkillExecutor.** It loads skills in the Claude Code `SKILL.md` format (front matter, instructions, references, optional scripts) from built-ins and `data/skills/`. Its output is always JSON validated against the stage's schema. Which LLM runs a stage is configurable; the default is the local 27B, falling back as in part 3.
5. **An FFmpegExecutor.** The edit stage is a skill that writes a **timeline** (an EDL in JSON). FFmpeg only executes that timeline: trims, transitions, concatenation, subtitles. **The LLM never writes an FFmpeg command line.** It's a CPU resource class, so it can run next to a render.

Scheduling extended the resource manager from part 3 with resource classes (`llm-local`, `llm-online`, `render-image`, `render-video`, `cpu`). Batching follows model families: all keyframes (FLUX) first, then all shots (H3), instead of switching back and forth. And reviews don't block rendering. While I review shot 1, shots 2 to 8 keep rendering. If I reject one, the queued work that depends on it is withdrawn.

## 3. The first test film lost its faces {#failure}

The first real run went end to end, and it showed me exactly where the weak point was. Neither the keyframes nor the video kept the approved casting faces, and in two-person shots the characters' features blended into each other.

We traced three root causes:

- The video stage only got **a first frame and one sentence**.
- The H3 prompts didn't follow MiniMax's official format.
- FLUX editing used **a single reference image**, so "this character in this location" was impossible.

My decisions, in this order:

1. **Install MiniMax's official `h3-prompt-writing` skill** and write video prompts in its format: English sections, dialogue in `<d>…</d>` with speaker IDs, timed cuts.
2. **Use FreeVideo's own consistency features through the orchestrator.** Characters and locations become FreeVideo **cast cards** (up to six labelled images plus a voice), and shots become a FreeVideo **multi-shot film**: plan → start → takes per shot → I pick in aco's review → continuations start from the last frame of the chosen take → finish. FreeVideo has a local agent API. Its token is read only inside the process and is never printed or written anywhere else.
3. **Let the agent explore ComfyUI, but under our scheduler.** aco runs an existing ComfyUI MCP server (artokun/comfyui-mcp) as a client and registers its tools by category. Reading models, nodes and workflows runs directly, and building or validating a graph is allowed. Executing a graph becomes *our* task, so it's tracked, pausable and behind the gates. Installing anything needs my approval.
4. **A FLUX.2 template with two references** (character + location), using a second core `ReferenceLatent` node, so no new custom nodes.

## 4. Inputs that aren't just text {#inputs}

The same week I widened the input. A production takes **a set of sources**: text, images (each with a name, a role, and whether to use it as-is or redraw it in the film's style), web pages and YouTube links. A deterministic `ingest` tool stage turns them into one source pack, with timeouts and size limits, never running a page's scripts. A failed source is reported, not fatal. Measured: one Wikipedia page plus YouTube metadata, subtitles, thumbnail and two frames in 4.9&nbsp;s.

The bible can point a character at one of my photos. A data-defined `alternatives` branch then either **uses my photo as the approved casting image** (no render), or redraws it in style with FLUX. Any rendered item can also be replaced by hand with "use my image", and everything downstream goes stale as usual.

## 5. What real runs fixed {#fixes}

Most of the commits that week came from actually shooting things, and each of them made the pipeline less fragile:

- **Pause per production.** Queued renders and LLM jobs are held, the running task can optionally be stopped at once, and interrupted items re-run on resume.
- **A restart must not fail queued tasks.** Tasks that were never submitted stay queued.
- **A real bug:** the orchestrator passed the task ID instead of the job ID to `collect`, so FFmpeg outputs were never collected. Now a "success" with zero outputs fails visibly, and FFmpeg jobs record their exit code so a restart can reconcile them.
- **The final cut keeps each clip's own audio**, because H3 voices the dialogue: per-clip trims, silence for silent clips, crossfades.
- **Never stall on a rejection.** A plain reject re-renders that item, and reject notes survive a restart.
- **Manual starts everywhere:** re-run one item or a whole stage, and the approved version stays valid until a new one is approved.


