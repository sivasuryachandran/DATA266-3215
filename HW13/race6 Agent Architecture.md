[1 · Architecture](#architecture) [2 · Experiments](#experiments)

DATA 266 · Gemma 4 Developer Agent · GROUP_PROGRAMMING_07_a

# race6: three engineers race on every bug

Every team gets the same model and the same 12 hours. race6 changes how the work is organized. Three copies of the best public engineer work on each bug at the same time, each in its own copy of the code, and the first real fix is submitted.

**15 and 16 / 42**race6, two runs on unseen-repo test tasks

**11 / 42**Budget-Fit, same tasks and harness (also 11 with 40 tool calls)

**377–384 s**race6 time per task, vs 347 s for Budget-Fit

## The rules everyone plays by

ModelGemma 4 31B, 4-bit (`gemma-4-31b-it-qat-w4a16-ct`), 32,768-token context. Same for every team.

Hardware4× NVIDIA L4 GPUs, served with vLLM 0.19.1.

TasksAbout 120 hidden bug reports from private repos. Half make the public score, half the private (final) score.

Clock12 hours for the whole run, about 6 minutes per task. Going over means no score.

What we submitA zip of YAML settings and prompts. No code, no fine-tuning. The host's harness runs it.

## How one task flows through race6

One task, one moment. All three teams run the same four steps, each on its own copy of the repo. Here team A publishes a real change first, takes the lock, puts its fix into `/workspace` and submits, which ends the task. B finishes later and is locked out. C published before it had changed anything, so its solver is sent back to work. All seven roles call the same Gemma server; three solvers sharing it run at about 35 tokens/s each, against 39.5 for one alone.

## What each part does

| Part | Job | Settings |
| --- | --- | --- |
| race | Starts the three teams together (an ADK `ParallelAgent`). | Shared limits below |
| Dispatcher ×3 | A manager. Calls prep, solver, publish in order and submits only after APPLIED. Never reads or edits code. | Thinking off, up to 1,536 output tokens, temperature 0.2 |
| prep | Runs one fixed shell command. The first team to arrive copies the repo to `/tmp/wt_a`, `wt_b`, `wt_c` and empties `/workspace` (git sparse-checkout). The others wait until it says READY. | Thinking off; tool `run_command` |
| solver | The engineer. Budget-Fit's engineer prompt, pointed at its own copy. Reads with `grep`/`sed`, edits with an exact-text replace script, runs only the relevant test, replies READY. | Thinking up to 4,096 tokens, up to 6,144 output tokens per step, temperature 0.2, top-p 0.95; tools `run_command`, `get_status` |
| publish | Runs one fixed command. Diffs the copy against the starting point, ignoring tests, `conftest.py` and scratch "repro" files. No change: EMPTY. Lock already taken: LOCKED. Otherwise restores `/workspace`, applies the diff: APPLIED. | Thinking off; tool `run_command` |
| submit_patch | Hands the fix to the harness. The harness ends the task right away. | Called only after APPLIED |

Shared by all three teams on each task:

8 minutes140 tool calls260 model calls240 s per shell command

## Why each choice matters in this competition

| Choice | Why |
| --- | --- |
| Three engineers at once | The model is inconsistent: identical setups disagree on about 9% of tasks. Three tries turn that randomness into extra fixes. The GPUs have room, so each engineer slows only about 12%. |
| First real fix ends the task | Nobody waits for the slower teams, so three engineers cost only about 10% more time than one. That keeps 120 tasks inside the 12-hour limit. |
| Private copy per engineer | Three engineers editing one folder would overwrite each other. Our earlier parallel build (v6_par) failed partly this way. |
| Empty `/workspace` while they work | An engineer that ignores its instructions finds no files to damage. |
| Strict publish check | Only a real source change can win. race3 let empty or test-only changes win and scored 0.12, our worst. |
| One lock | Exactly one fix is ever applied. Two winners would leave mixed-up code. |
| Managers with thinking off | Their job is four fixed calls. Without thinking they are fast and followed the steps every time in tests. |
| Engineers keep full memory | Budget-Fit squashes its notes when the conversation gets long, dropping about 9,000 tokens and about 40 s per task. Each race6 engineer runs as a separate helper with its own history and never hits that. |
| Plain shell commands only | Helper scripts ("skills") may not run on the scorer; a public skill-only agent scored 0.00. Plain commands work everywhere. |
| Budget-Fit's engineer, unchanged | It is the best public baseline (0.18 and 0.20 for us). Every prompt rewrite we tried scored lower, 0.13 to 0.15. |
| Model untouched | Every team has the same model. Fine-tuning and adapters showed no gain and slow it down, which is risky against the 12-hour limit. |

## Budget-Fit vs race6

|  | Budget-Fit (public baseline) | race6 (ours) |
| --- | --- | --- |
| Engineers per bug | 1 | 3, at the same time |
| Where it edits | `/workspace` directly | Its own copy in `/tmp`; only the winner reaches `/workspace` |
| Long conversations | Notes get squashed | Full history kept |
| Out of time | Submits the half-done edit | Submits nothing (half-done edits almost never pass) |
| Time per task | 347 s | 377–384 s |
| Solved, 42 unseen tasks | 11 (11 with 40 calls) | 15, 16 |

## Evidence so far

**Test set (Berth):** 42 tasks from real repos released after the model's training data, graded with the same harness the host uses (swegemma 0.2.11). race6 ran twice on the real model, one task at a time on 4× L4 (Danish's account): **15 and 16 solved**, with 14 solved in both runs. Budget-Fit, run the same way, solved 11, and 11 again with 40 tool calls; six Budget-Fit-style runs in all solved 10 to 13, 11.3 on average.

**Ceiling:** 22 of the 42 tasks were never solved by any of 8 runs. race6 solves 14 to 16 of the other 20. What it still misses are mostly wrong fixes, which is the model's limit rather than the structure's.

**Public leaderboard so far (58 tasks):** Budget-Fit 0.20 and 0.18, bf_atool 0.18, bf_pin_lean 0.13, race3 0.12. Our best is 0.20, rank 739 of 6,836 on Nov 26. race6 has not been scored yet.

## Known risks

1. **12-hour limit.** race6 is 9–11% slower than Budget-Fit (377–384 s against 347 s per task). If Budget-Fit's real run takes 9.5 hours, race6 takes about 10.5; at 10.5 hours, about 11.5. Over 12 hours gives no score for that submission.
2. **Scorer machine.** Each task runs in a Docker container with 4 GB of memory, possibly with `/tmp` held in memory. race6 keeps three copies of the repo there. Fine for normal repos; a very large repo could run short.
3. **Test-set wins do not always carry over.** bf_pin_lean beat Budget-Fit on Berth (13 vs 10) and then scored 0.13. race6's case is stronger, a +4 gain twice in a row, but it is not proof.
4. **Noise.** One leaderboard run moves by about ±1.5 tasks. 0.24 needs 14 of 58; 0.22 needs 13.

## Submission plan

Kaggle allows **one pending submission per team** and one per day. Scoring currently takes 25–40 hours.

race6 goes in automatically as soon as the team's current pending submission (sent Nov 25, 9:18 PM PST) finishes.

**Please don't submit anything else.** Any other submission takes race6's place in line, and we only have room for two or three race6 submissions before Dec 2.

Estimated odds: one race6 submission about 40% for 0.24 and 55% for 0.22 or better; two submissions about 55% and 68%. These come from a noise model, not a guarantee.

[Next: every experiment that led to race6 →](#experiments)

DATA 266 · Gemma 4 Developer Agent · Nov 3 to Nov 26

# How we got to race6: every experiment, in order

We built 37 versions of the agent and tested them on three kinds of tasks. Most ideas failed. Each failure ruled something out, and the last steps were the first to clearly beat the public baseline.

**37**agent versions built

**\~20**real-model GPU test runs

**11**scored leaderboard submissions by us

**+4.2**race6 vs the Budget-Fit average on unseen-repo tasks

## How we measured

Public sample · 62 tasks

Tasks from fastapi and rich that we checked are gradable. Fast to run, but these are famous public repos. The hidden tasks come from private repos, so scores here ran about 2.5× the leaderboard's.

Berth · 42 tasks

Real bugs from 11 open-source libraries released after the model's training data, graded with the host's harness. Our main test set from Nov 13 on.

Leaderboard · 58 tasks

The real hidden tasks. One run moves by about ±1.5 tasks, and each submission takes one to two days to score.

For every GPU run we changed one thing and wrote the pass rule before seeing the result.

## Leaderboard scores of our submissions

our prompt rewrites unmodified public Budget-Fit new structure on top of Budget-Fit

Each dot is one leaderboard run on the 58 public hidden tasks. Our own prompt rewrites never beat the plain public baseline; that result is why we rebuilt on top of Budget-Fit. Teammates' separate 12B and sample-agent submissions (0.00 to 0.10) are not shown.

## Unseen-repo tests (Berth, 42 tasks)

All runs on Kaggle's 4× L4 with the real model. 22 of the 42 tasks were never solved by any run, so about 20 is the practical ceiling. Two earlier Berth runs on a rented A6000 (v2_fix 10, v3_loc 8) are left out because that machine mis-graded some correct fixes.

## The experiments, phase by phase

1. Phase 1Nov 3–9

   ### Get a working pipeline and a first score

   Small-model smoke tests

   E4B on 3 tasks: 0 of 3 solved, but the whole pipeline ran end to end. One patch deleted an entire docs file, so we added prompt rules against deleting files.

   fixed

   31b_ours

   Our first real agent: Budget-Fit's limits (28 tool calls, 8 minutes) with our own detailed prompt.

   LB 0.15

   repo-locate skill

   A search script to find the right file. 23-task A/B: 6 vs 5 solved, too small to tell. The model rarely used it.

   unclear

   Data for fine-tuning

   Ran 81 tasks twice to collect successful runs: only 25 usable ones. Far too little to train on.

   dropped

   Task audit and timing

   Found tasks that can never pass in the test sandbox and kept 62 "validated" ones. Timing pilot: 335 s per task, about 11 hours for 120 tasks.

   kept

   **Learned:** time is tight from day one. Anything that makes the agent slower risks the 12-hour limit.
2. Phase 2Nov 10–12

   ### Tune prompts and settings on the public sample (62 tasks)

   v2

   Locate skill, a fix for scratch files, and a "submit once" rule. 26 vs 23 of 62.

   LB 0.15

   v3 / v3a

   Strict step deadlines in the prompt ("edit by call 8"). 24 of 62; the deadlines were ignored.

   dropped

   cap2k

   Replies capped at 2,048 tokens. Timeouts fell from 15 to 5, but solves only went 26 to 27.

   LB 0.12, 0.10

   v4

   cap2k plus a thinking limit and anti-hesitation rules. 28 of 62; the rules were not followed.

   dropped

   Temperature 1.0

   Google's recommended setting. 25 of 62, slower and wordier.

   dropped

   twophase

   A coder, then a fresh finisher that submits. 27 of 62 and too slow (11.6 hours projected).

   dropped

   Fine-tuning (LoRA)

   Checked every public attempt: all tied or lost, and adapters slow the model 10–20%.

   dropped

   cap2k_ref

   Read the newer library copies installed on the machine: 2 of 10 never-solved tasks. Useless for the real test, because the rules page says hidden tasks come from private repos.

   dropped

   **Learned:** Gemma follows settings, not behaviour instructions. And the hidden tasks are private repos, so the public sample overstated our skill (about 42% locally vs 16% on the leaderboard). We switched to Berth.
3. Phase 3Nov 12–20

   ### Unseen repos and bigger ideas

   v2_fix

   One rule against broken edit calls (41% of edit calls arrived with an argument missing).

   LB 0.13

   v3_loc

   A forced file-finder step first. Berth 8 vs 10. The model already finds the right file; it fails at the fix itself.

   dropped

   v5_spec

   A script that shows related code and constraints before submitting.

   LB 0.13

   Five offline ideas

   Runtime tracer, behaviour checks, git history, patch fusion, standards notes. Each was tested against old runs first and failed its own pass rule, so none was built.

   dropped

   v6_par

   Our first 3-parallel-attempt agent: 7 of 42. The attempts shared one tool budget and starved each other, and their copies leaked into the patch.

   dropped

   v7_draft

   Short structured thinking per step. 28 of 62; the format was mostly ignored.

   dropped

   Budget-Fit control

   The unmodified public agent on the leaderboard scored 0.20. Our six own versions averaged 0.13, so our rewrites were costing tasks.

   LB 0.20

   **Decision:** stop rewriting the prompt. Rebuild on Budget-Fit and add one change at a time, each tested on Berth.
4. Phase 4Nov 20–23

   ### Rebuild on Budget-Fit, one change at a time

   bf_pin

   Repeat the issue text in every step, so it survives when the conversation gets squashed. Berth 12 vs 10.

   close

   bf_pin_lean

   bf_pin plus small-output rules. Berth 13 vs 10, passed our rule, then scored 0.13: a Berth win that did not carry over.

   LB 0.13

   bf_pin_notes

   Plus "write a note before editing". 11 of 42; the notes were almost never written.

   dropped

   bf40

   40 tool calls instead of 28, one task at a time like the scorer. 11 vs 11: the clock cuts off the extra calls.

   dropped

   Budget-Fit, second draw

   Another leaderboard run of the unmodified baseline.

   LB 0.18

   bf10_36

   10 minutes and 36 calls per task. Cancelled before submitting: the team that reached 0.24 had already tested this and it failed.

   dropped

   bf_shell

   Shell commands only, no buggy edit tool. 14-task check: 5 of 14, same as Budget-Fit, 11% faster.

   not submitted

   bf_atool

   The engineer runs as a separate helper, so its history is never squashed. 14-task check: 8 vs 5.

   LB 0.18

   **Learned:** changes the model has to choose to follow do nothing. Structural changes it cannot ignore, like a separate helper with a clean history, are what help.
5. Phase 5Nov 24–26

   ### Parallel attempts, done right

   race3

   Three bf_atool-style engineers in private copies; the first published fix wins. Two bugs: a change with no real edit could win, and an engineer could submit an empty patch.

   LB 0.12

   race4, race5

   Fixes checked without the GPU. race4 relied on helper scripts that do not run in the test sandbox; race5 relied on the model typing a path prefix every time, which it does only 67% of the time.

   rejected

   TPU test bed

   An off-GPU harness check: all 42 correct fixes pass, all 42 fake fixes fail. The real model was never run there.

   kept

   race6

   Step-following managers, fixed copy and publish commands, an empty `/workspace`, a strict publish check and a lock. Berth 15 of 42, then 16 of 42 in a second run.

   queued

   **Result:** race6 averages 15.5 of 42 against 11.3 for the six Budget-Fit-style runs, in two runs out of two. It is the first version with a gain clearly above run-to-run noise.

## What we learned

1. **Gemma 31B follows settings, not behaviour instructions.** Deadlines, notes, short-thinking and hesitation rules were ignored in v3, v4, v7_draft, bf_pin_lean and bf_pin_notes.
2. **Speed knobs change time, not fixes.** Output caps, thinking limits, temperature and extra tool calls moved timeouts around but never added real solves.
3. **Test on repos the model has not seen.** Public-repo scores were about 2.5× the leaderboard's.
4. **Start from the best public baseline.** Our rewrites averaged 0.13 against Budget-Fit's 0.18 to 0.20.
5. **Structure beats instructions.** A separate helper with a clean history and three parallel attempts are the only changes that clearly helped.
6. **One run cannot see small gains.** A 42-task run varies by about ±2 tasks, so we asked for +3 or more and wrote the rule before each run.

[← Back to the race6 architecture](#architecture)

Engineer prompt and sampling from the "Budget-Fit Single Agent" bundle by Wilmer E. Henao (verracodeguacas), Apache 2.0. Build: `variants/race6`, submitted through notebook `gemma4-submit-31b-race6` v2. Full log: `STATUS.md`.