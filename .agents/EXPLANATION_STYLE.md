# Style guide for explanations and diagrams

This guide adds to `.agents/EXERCISE_STYLE.md` and `.agents/CONTRACT.md`. It sets how a notebook must explain a difficult concept.

## 1. The problem that this guide fixes

Many sections give a formula, a quote from a paper, and a claim, and then move on. The learner must accept the claim. A learner who reads such a section can repeat the formula, but cannot say why the design works, or draw it.

The fix: each important concept must have a **picture** and a **reason**, before the formula and before the exercise.

## 2. What each important concept needs

Find the concepts that a learner finds difficult: a new data layout, a new algorithm, a reason for a design, a cost argument, a non-obvious equivalence. For each one, the section must have:

1. **The problem first.** One short paragraph: what goes wrong without this idea. Use numbers if the notebook has them.
2. **A diagram.** A text diagram in a fenced code block (` ``` `, no language). It shows the shapes, the data flow, the layout in memory, the steps of the algorithm, or a comparison of two designs. See section 3.
3. **The intuition in plain words.** Why the idea works, in two to five sentences. Say what stays the same and what changes.
4. **A worked example with small numbers** where the concept is a computation: 2 to 4 tokens, a 2x2 or 3x3 matrix, a sequence of 5 items. The learner can follow it by hand. Give each intermediate value.
5. **What the idea does NOT do.** A short list or table of what it does not change or does not fix. This prevents the most common misunderstanding.

Then the existing 📐 Notation, the formula, the exercise, the 🧭 Why, and the 🔬 Test the claim follow.

Not each concept needs all five parts. A short, easy idea needs only 1 and 3. A hard idea needs all five. Use judgment: the goal is that a learner can explain the idea to another person.

## 3. Diagrams

The notebooks are Markdown in Jupyter. Use text diagrams in fenced code blocks, with box-drawing characters (`─ │ ┌ ┐ └ ┘ ├ ┤ ┬ ┴ ┼ ► ◄ ▲ ▼`) or plain ASCII. They render in each viewer and in git.

Good kinds of diagrams:

* **Data flow:** the order of operations, with the shape after each step.
  ```
  x (B, T, d) ──► W_q ──► (B, T, h·d_k) ──view──► (B, T, h, d_k) ──transpose──► (B, h, T, d_k)
  ```
* **Layout in memory:** which index goes where. Show a small case (for example 2 heads of 3 numbers).
  ```
  last dim of x:  [ q0 q1 q2 | q3 q4 q5 ]
                    head 0     head 1
  ```
* **Side-by-side comparison:** the old design and the new design, with the same layout.
* **A step-by-step trace** of an algorithm on a small input: one row for each step, with the state after it.
* **A grid** for masks and attention patterns: `■` for allowed, `·` for blocked, with the row and column labels.
  ```
            key 0 1 2 3
  query 0     ■ · · ·
  query 1     ■ ■ · ·
  ```
* **A timeline** for pipelines, schedules, and overlap: one row for each device or stream, time going right.
* **A tree** for search, speculative decoding, and prefix caches.

Rules for diagrams:

* Label each axis, each box, and each arrow. Give the shapes in the same symbols as the 📐 Notation table.
* Use the same names as the code and the text.
* Keep each line at 100 characters or less, so it fits a notebook without a scroll bar.
* Make sure that the diagram is correct: check the shapes and the indices against the code of the notebook. A wrong diagram is worse than none.
* Put one or two sentences after the diagram that say what to look at.

A plot from a code cell is also a diagram, but this task does not add code (section 5). If a plot that already exists shows the concept, refer to it from the text.

## 4. Worked examples

* Use numbers that the learner can compute in the head: 0, 1, 2, 0.5, small integers.
* Show each step, and the value after each step.
* At the end, say what the example shows: "Thus row 2 gets the weight 0 for key 3."
* If the notebook later computes the same thing in code, say so, so that the learner can compare.

## 5. What you must NOT change

This task changes **text only**:

* Do NOT add, remove, or edit code cells (`%% code`, `%% code gpu`, `%% code linux`), exercise regions, or check cells. Not even a comment or a blank line in a code cell.
* You can add and edit `%% md` cells and `%% hint` cells. You can add new `%% md` cells between existing cells.
* Do not change the facts, the numbers, or the paper references that are already in the text. A number that you add must come from an output of the notebook (read `solutions/NN_*.ipynb`), from a paper that you verified, or from a computation that you show.
* Keep the Simplified Technical English rules of `CONTRACT.md`: sentences of 25 words or less, active voice, no should/may/might/could/would, no semicolons in prose, no contractions, no e.g./i.e./etc.
* `<details><summary>🧮 Deep dive: ...</summary>` blocks are for long derivations. A diagram that the learner must see goes outside them.

## 6. How to make the notebooks after the edit

The code does not change, so the notebooks do not run again:

```bash
.venv/bin/python scripts/keep_outputs.py NN
```

It builds `notebooks/NN_*.ipynb` and `solutions/NN_*.ipynb`, then copies the outputs of each code cell from the committed solution notebook. It stops if a code cell changed. If it stops, you changed code by mistake: undo the change in the code cell.

Then run `scripts/lint.sh` (it must pass).
