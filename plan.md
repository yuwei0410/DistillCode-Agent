# DistillCode-Agent plan

## Goal

Show, with numbers that hold up, that a small open model gets better at repairing
code after training on a large model's successful repair runs, using free GPUs.

The claim to prove: **on bugs it has never seen, the distilled model fixes more
than the same model before training.** If the result is negative, publish that.

Not goals: a general coding assistant, a leaderboard score, or repairing real
GitHub issues (see "Why planted bugs").

## How it works

1. Plant a bug in a real library and record which tests it breaks.
2. A large "teacher" model repairs it with four tools in a sealed container.
3. A separate grader decides whether the repair really worked.
4. Successful runs become training data for a small "student" model.
5. Untrained student, trained student and teacher are compared on held-out bugs.

## Decisions

| Decision | Why |
|:--|:--|
| Planted bugs, not GitHub issues | Each real issue needs the library as it was just before its fix. `requests` has only 48 commits since 2020 that change both code and tests. One pinned version gives hundreds of tasks. |
| Hundreds of tasks, 50-100 held out | With 10 test tasks, going from 2 solved to 5 can easily be luck (p = 0.35). With 100, going from 20 to 40 is not (p = 0.003). |
| Grade in a new container | "Tests passed" can be faked by running an unrelated test or skipping them all. Only changed source files are carried over, and the original tests are run. |
| Openly licensed teacher | Some providers' terms restrict using their output to train other models. Check the licence before harvesting. |
| Short plain-text tool replies, 8,000 characters at most | Tool output is most of what the model reads, and training memory on a free GPU limits run length. |
| One way to edit: replace exact text | Small models often get diff line numbers wrong. |
| LangGraph for the agent loop | Kept from the first plan. The tools do not depend on it. |

### Why planted bugs

They are cheap, exact and plentiful, but simpler than real bugs. The write-up must
say so, and results must not be presented as real-issue performance.

## Milestones

Each one ends in a check. Do not start the next until it passes.

### 1. Foundation: done

Sandbox, tools, task format and grader, all tested.

### 2. Agent loop and pilot

- LangGraph loop: model, tool call, reply, repeat, up to a limit on calls and tokens.
- Any OpenAI-compatible model, chosen by settings rather than code.
- Log every run in full: messages, tool calls, tokens, grade.
- Write 20 tasks by hand. Run two teacher candidates and two student candidates.

**Check:** pick the teacher and student from measured fix rate, malformed-call rate,
tokens and cost per run. The student must return proper tool calls when served
locally, and must fail often enough to leave room to improve.

Candidates to verify at that point, because models change quickly:
- Teacher: an openly licensed model such as DeepSeek. Gemini 2.5 Flash, from the
  first plan, was reportedly retired on 1 December 2026.
- Student: Qwen3.5 4B or 9B (9B may not fit a free 16 GB T4). Users report that
  Qwen 2.5 Coder 7B, from the first plan, returns tool calls as plain text in Ollama.

### 3. Bug generator

- Change the library's code automatically: flipped conditions, off-by-one errors,
  wrong variables, missing lines. `build_task` drops bugs no test notices.
- Aim for about 400 tasks. Drop near-duplicates.
- Split by function: no function has bugs in both the training and test sets.
- Add a second library, used only for testing, to see whether the skill carries over.

**Check:** read 20 random tasks by hand; each must be fair and fixable. The untrained
student's score on the test set is measured now, before any training.

### 4. Harvest

- Run the teacher on the training tasks, several tries each if the budget allows.
- Keep only runs the grader accepts, and prefer the shortest for each task.
- Do not cut steps out of a run: later replies depend on earlier ones.

**Check:** at least 200 accepted runs, and most of them fit the training length limit.

### 5. Train

- QLoRA with Unsloth on Kaggle or Colab. Learn only from the model's own turns,
  not from tool replies.
- Use the same chat format for training and for serving.
- Hold back some training tasks to choose settings. Never use the test set for that.

**Check:** the exported model makes valid tool calls when served locally.

### 6. Evaluate and publish

- Untrained student, trained student and teacher on the same test tasks, with the
  same limits and the same compression for both students.
- Main number: share of bugs fixed, compared task by task, with a confidence interval.
- Also report: malformed-call rate (`invalid_call`), tokens and cost per task.
- Publish code, tasks, results, example runs and limitations.

| Model | Bugs fixed | Malformed calls | Tokens per task | Cost per 100 tasks |
|:--|--:|--:|--:|--:|
| Untrained student | | | | |
| Trained student | | | | |
| Teacher | | | | |

## Risks

| Risk | Response |
|:--|:--|
| Teacher costs more than expected | The pilot measures cost per run before the harvest starts. |
| Planted bugs are too easy | If the untrained student already fixes most, plant harder ones: two places at once, or logic errors. |
| Runs are too long to train on | Lower the tool reply limit, or use a smaller student. |
| The model learns `requests`, not repair | Split by function, and test on a second library. |
| Building tasks is slow | One full `requests` test run takes about 80 seconds. Run several containers at once. |
