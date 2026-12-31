# Style guide for explanations, figures, and the teaching voice

This guide sets how the notebooks explain ideas. It replaces the "Writing style" rule of `.agents/CONTRACT.md` for the markdown and hint cells of the notebooks. (The README and the docstrings of `scripts/` keep the plain technical style.)

## 1. The problem

Many sections give a formula, a quote from a paper, and a claim, and then move on. The learner has to accept it. A first fix added ASCII diagrams and short, strict sentences ("The query of a head says what this head looks for. The keys say what each token offers."). The user read it and asked: "can an actual person understand what you say? It feels so mechanical and gibberish."

Two things were wrong:
1. **The voice.** One-fact sentences in a row, with no connecting thought, read like a parts list. A person learns from an argument: this is the problem, here is the idea, here is why it works, here is what it costs.
2. **No real pictures.** Matrix operations are complicated by nature. A reader understands `Q @ Kᵀ` from a picture of the blocks, their shapes, and which row meets which column, not from a sentence.

## 2. The teaching voice

Write like a good teacher explaining to one smart student at a whiteboard.

* **Carry an argument.** Each paragraph moves the reader from one idea to the next: "so", "but", "this is why", "the catch is". If you delete a sentence and nothing breaks, delete it.
* **Make it concrete first, then general.** Start with a small example (6 tokens, 2 heads, a 2x2 matrix), then say what it means in general.
* **Use analogies when they are honest.** Questions and labels for queries and keys, clock hands for RoPE. Say where the analogy stops working.
* **Say what kind of claim it is.** A proof ("this follows from"), a measurement ("the cell below measures"), a design bet ("GQA bets that"), or a paper's report ("Ainslie et al. report"). Never present a bet or a quote as a law.
* **Say what it costs and what it does not do.** Every design gives something up. The reader needs to know what.
* Use "you" for the reader and "we" for the notebook. Vary the sentence length. Contractions are fine ("doesn't", "it's"). Use "should", "might", and "would" when they are the right words.
* Keep the precision: the symbols of the 📐 Notation table, the exact shapes, the exact numbers. Friendly is not vague.
* Keep paragraphs short (2 to 5 sentences). Use lists for parallel items, not for an argument.

**Before (mechanical):**
> The query of a head says what this head looks for. Different heads look for different things. The keys say what each token offers to be found. The queries are where the heads differ. The keys and the values describe the tokens. Thus a model can share keys and values between heads.

**After (a person explaining):**
> Think about what one attention head does. Each token asks a question (its **query**), and every earlier token holds up a label (its **key**). The head compares the question with each label, and the tokens whose labels match best hand over their content (their **value**).
>
> GQA bets that heads don't need private labels. A key is a vector of 128 numbers, which is a fairly rich description of a token. One head's query can pick out the "noun-ness" part of that description, while another picks out the "position" part. So the heads keep their own queries and share keys and values in groups.
>
> The bet isn't free: a shared key has to serve every head in its group, so it can't specialise for any one of them. The experiment below measures what that costs.

## 3. Figures

Each important concept gets a real figure, drawn with matplotlib and saved as a PNG. ASCII diagrams are fine for tiny things (a 1-line data flow, a mask of 4x4 dots), but a matrix operation, a memory layout, a data flow with shapes, an algorithm trace, or a comparison of designs needs a figure.

### How it works

* `figures/draw.py` has helpers: `matrix(ax, xy, rows, cols, values=..., color=..., label=..., shape=...)` draws a matrix as a grid of cells with its shape below; `symbol` draws `@`, `=`, `+`, `⊙`; `arrow`, `box`, `text`, `brace`; and the role colors `QUERY` (blue), `KEY` (orange), `VALUE` (green), `OUTPUT` (purple), `WEIGHT` (brown), `MASKED` (gray), `HIGHLIGHT` (red), and `HEAD_COLORS`. Use the same color for the same role in every figure.
* `figures/fig_NN.py` draws all the figures of notebook NN. Each figure is one function that ends with `save(fig, "NN", "name")`, which writes `figures/NN/name.png`. The `__main__` block calls them all. See `figures/fig_06.py` for many examples: matrices with values (`grouped_matmul`), memory layouts (`repeat_kv_layout`, `rope_layout`), who-reads-whom diagrams (`gqa_sharing`), traces (`sinkhorn_trace`), data flows with shapes (`mhc_flow`, `block_overview`), and plots of a function or a measurement (`swiglu_gate`, `qk_norm_logits`).
* In the markdown of `src/NN_name.nb`, show a figure with `![a short description](figures/NN/name.png)` on its own line. The build embeds the PNG in the notebook as a cell attachment, so it shows in Jupyter, VS Code, and GitHub, with no code cell.
* Run the script from the repository root: `.venv/bin/python figures/fig_NN.py`. Run `scripts/lint.sh` too: `figures/` is formatted with black and checked with ruff.

### What makes a good figure

* **One idea per figure.** The title says the idea in one line ("Same keys, different questions: each head reads the part of the key its query points at").
* **Small, real numbers.** Draw a 4x6 matrix with its values, not an abstract block. When the notebook prints a result, plot that result (copy the numbers from `solutions/NN_*.ipynb`, and say in the code where they come from).
* **Shapes on every matrix**, in the symbols of the 📐 Notation table.
* **Compare.** The right way next to the wrong way, the old design next to the new one, before next to after.
* **Check it.** Compute the numbers that the figure shows (the figure script can compute them). Compare the indices and shapes with the code of the notebook. Then LOOK at the PNG (read the image file) and fix overlapping labels, cut-off text, and clutter. A wrong or cluttered figure is worse than none.
* After the figure, one or two sentences tell the reader what to look at.

## 4. What each important concept needs

For each concept that a learner finds hard (a new layout, an algorithm, a design reason, a cost argument, an equivalence):

1. **The problem first**, in a sentence or two: what goes wrong without this idea.
2. **A figure** (section 3).
3. **The intuition** in the teaching voice (section 2): why the idea works.
4. **A worked example with small numbers** when the concept is a computation. The learner can follow it by hand. A figure can be the worked example.
5. **What it costs, and what it does not do.**

Then the existing 📐 Notation, formula, exercise, 🧭 Why, and 🔬 Test follow. An easy idea needs only 1 and 3. Do not pad.

## 5. What you must NOT change

* No code cell (`%% code`, `%% code gpu`, `%% code linux`) changes: not a comment, not a blank line, not their order. No exercise region or check cell changes. You add and edit `%% md` and `%% hint` cells, and you write `figures/fig_NN.py`.
* Do not change the facts, the numbers, or the paper references. A number that you add must come from an output of the notebook, from a paper that you verified, or from a computation that you show.
* Hints still do not give the solution code (`.agents/EXERCISE_STYLE.md` section 3).

## 6. How to build after the edit

The code does not change, so the notebooks do not run again:

```bash
.venv/bin/python figures/fig_NN.py
.venv/bin/python scripts/keep_outputs.py NN
scripts/lint.sh
```

`keep_outputs.py` builds `notebooks/` and `solutions/`, embeds the figures, and copies the outputs of each code cell from the committed solution notebook. It stops if a code cell changed. If it stops, undo the change to the code cell.
