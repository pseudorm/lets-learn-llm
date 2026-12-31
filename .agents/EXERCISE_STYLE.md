# Style guide for exercises and code

This guide sets how the exercises, the hints, and the code in `src/*.nb` and `llmlab/` must look. `.agents/CONTRACT.md` still applies (file ownership, CPU budget, writing style, facts).

## 1. The problem that this guide fixes

The old exercises gave the solution in the `# TODO` lines, line by line. The learner only copied the comments into code. The hints also gave code, but not the reason for the code. Many names were one or two letters (`ro`, `lg`, `m_`, `par`, `_l`), so the logic was hard to read.

## 2. The exercise cell

The `# TODO` lines are a **specification**, not a recipe:

* Say WHAT the code must do: the goal, the inputs, the outputs, the shapes, the edge cases, and the limits (for example "no Python loop over positions", "one matrix multiplication").
* You can give a math formula from the 📐 Notation table. Do not give the PyTorch expression for it.
* Do NOT give the solution code, a function call with its arguments, or the order of the lines. No `x.view(...).transpose(...)` in a TODO.
* You can name the helper functions and attributes that exist (`self.W_q`, `rl.sample_groups`) and their contract. The learner cannot guess an API. Give the API facts once, in the markdown cell or the docstring. Do not give them as steps.
* Usually 1 to 4 `# TODO` lines. Wrap them at 88 characters with an indent for the continuation lines.

The docstring of the exercise function gives the contract: the arguments with their shapes, and what the function returns. The docstring must not explain how to compute the result.

The markdown cell before the exercise ("✍️ Exercise N") also gives the specification. It can list the steps of an algorithm from a paper (for example DeepSeekMath Algorithm 1), because the algorithm is the content. It must not be a call-by-call script.

**Before:**
```python
# TODO 1: project x with W_q, W_k, W_v, and split each result into heads
# TODO 2: out, attn = scaled_dot_product_attention(Q, K, V, mask)
# TODO 4: merge the heads: (B, h, T, d_k) -> (B, T, d) with .transpose(1, 2).contiguous().view(B, T, D)
```

**After:**
```python
# TODO: compute self-attention of x with h heads. Return a (B, T, d) tensor, and
#       keep the (B, h, T, T) attention weights in self.last_attn.
```

## 3. The hints

The hints are for a learner who is stuck. Each hint explains **why**, and then points to the **what**. Order the hints from the most general to the most specific:

1. **The idea.** Which property must the code have, and why? For example: "Your attention function multiplies only the last two dimensions. If the heads are a dimension before `T`, then one call does all heads, because attention treats each head as one more batch item."
2. **The approach.** Which operation does the job, and why that operation and not another? You can name an API here (`masked_fill`, `transpose`), with the reason.
3. **The trap (optional).** A common mistake, why it is wrong, and how a learner can see it. For example: "If you merge `(B, h, T, d_k)` with `view(B, T, d)` before the transpose, the values of different positions mix. The check passes the shape test and fails the value test."

Rules:

* 2 or 3 hints for each exercise. One hint is enough for a 1-line exercise.
* A hint can contain a short code fragment (one expression) only to show an API, never a full line of the solution.
* Each hint has at least one sentence with "because", "so that", "if ... then", or a similar reason.
* The hints are markdown, so the writing rules of `CONTRACT.md` apply (Simplified Technical English).

## 3b. A full worked example (notebook 01, Exercise 3b)

**Before** (the TODOs are the solution, and the hints give the code):

```
    def forward(self, x, mask=None):
        B, T, D = x.shape
        # >>> EXERCISE 3b: the forward pass
        # TODO 1: project x with W_q, W_k, W_v, and split each result into heads
        # TODO 2: out, attn = scaled_dot_product_attention(Q, K, V, mask)
        # TODO 3: store the weights in self.last_attn
        # TODO 4: merge the heads: (B, h, T, d_k) -> (B, T, d) with .transpose(1, 2).contiguous().view(B, T, D)
        # TODO 5: apply W_o and return the result
        # ---
        Q, K, V = (self.split_heads(f(x)) for f in (self.W_q, self.W_k, self.W_v))
        out, self.last_attn = scaled_dot_product_attention(Q, K, V, mask)
        return self.W_o(out.transpose(1, 2).contiguous().view(B, T, D))
        # <<<

%% hint
Why `.contiguous()`? After `transpose`, ...
```

**After:**

```
    def forward(self, x, mask=None):
        """x: (B, T, d). Returns (B, T, d). Keeps the weights (B, h, T, T) in self.last_attn."""
        B, T, d_model = x.shape
        # >>> EXERCISE 3b: the forward pass
        # TODO: compute MHA(x) from the formula above, with all h heads in ONE call to
        #       scaled_dot_product_attention. Keep the attention weights in self.last_attn.
        # ---
        Q = self.split_heads(self.W_q(x))  # (B, h, T, d_k)
        K = self.split_heads(self.W_k(x))
        V = self.split_heads(self.W_v(x))
        heads, self.last_attn = scaled_dot_product_attention(Q, K, V, mask)
        concat = heads.transpose(1, 2).reshape(B, T, d_model)  # undo split_heads
        return self.W_o(concat)
        # <<<

%% hint
One linear layer of size `d → d` makes the queries of all heads at once, because head $j$ is only columns $j\,d_k \dots (j+1)\,d_k - 1$ of its output. Thus project first, then split. Your attention function treats all dimensions before the last two as batch dimensions, so a `(B, h, T, d_k)` input runs all heads in parallel.

%% hint
"Concat" must undo `split_heads` exactly, in the reverse order: first move the head dimension back next to $d_k$, then merge the two. If you merge before you move, the reshape puts values of different positions in one row. The shape is correct, but the check against `nn.MultiheadAttention` fails.

%% hint
After `transpose`, the memory layout of the tensor is not the same as its shape. `.view` needs a contiguous layout and raises an error. `.reshape` copies the data when it must, so it always works.
```

## 4. The code (solutions, experiments, check cells, llmlab)

All code must be easy to read for a learner who sees the topic for the first time.

**Names:**

* Use a single-letter or a math name only if the symbol is in the 📐 Notation table of the notebook or in `NOTATION.md` (`Q`, `K`, `V`, `B`, `T`, `d_k`, `W_o`, `logits`). Write the shape in a comment where it helps: `# (B, h, T, d_k)`.
* All other names are full words: `rollouts` not `ro`, `logits` not `lg`, `parents` not `par`, `token_logprobs` not `tlp`, `num_layers` not `L` (unless `L` is in the Notation table).
* Never use `l`, `O`, or `I` as a name (ruff E741). Use `layer_index`, `running_sum`, `output`.
* Names in check cells keep the `_` prefix (it keeps them out of the namespace of the learner), but after the prefix, use a full word: `_logits`, `_mask`, not `_l`, `_m`.
* No trailing underscores as a way to make a second name (`m_`, `pos_`).

**Structure:**

* One idea per line. Do not put three projections into a generator expression over `(self.W_q, self.W_k, self.W_v)`. Write three lines.
* No `;` to join statements. Black splits them, and the result is often hard to read. Write the lines in the order that the reader must think about them.
* No clever one-liners. If an expression needs more than about 2 operations to understand, give the parts names.
* Comments explain WHY, or give the shape. Do not repeat the code in words.
* Use the same names for the same thing in the solution, the check cell, the hints, and the markdown.
* Short helper functions are better than a long cell with inline logic.

**Format and lint:**

* `black` (line length 88) formats all code. `scripts/format_sources.py` formats the code cells of `src/*.nb`.
* `ruff` checks `llmlab/`, `scripts/`, and `solutions/*.ipynb`. The configuration is in `pyproject.toml`. Each error must be fixed, not ignored. Use `# noqa: <code>` only with a reason in the same comment.
* `scripts/lint.sh` does all checks. `scripts/lint.sh --fix` formats and applies the safe fixes.

## 5. What you must NOT change

* The facts, the numbers in the markdown, the paper references, and the meaning of the text.
* The numerical behavior of an experiment or a check. Keep the order of the calls to the random number generator, the seeds, the sizes, and the number of steps. A rename never changes a result. If a restructure changes a printed number, the text must still be true. Read the new outputs.
* The public API of `llmlab`: the module names, the public function and class names, the parameter names, and the return values. Other notebooks import them. You can rename local variables and private helpers (names that start with `_`) in the modules that you own.
* The names of exercise functions and classes that a later cell, a later notebook, or `llmlab` uses.
* The `# >>> EXERCISE`, `# ---`, and `# <<<` markers and the exercise ids.
* The 🖥️ `gpu` and 🐧 `linux` cells cannot run on this computer. In these cells, change only the names, the format, and the comments, and read each change twice. ruff finds names that are not defined (F821).
