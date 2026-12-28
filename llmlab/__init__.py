"""Reference implementations for the learn-llm-notebooks series.

Each module holds the solution code of one notebook, so that later notebooks
can import it. You can start any notebook without the earlier ones.
"""

# tqdm warns at import time when ipywidgets is missing. A notebook can import
# transformers before llmlab.env.setup(), so the filter must exist this early.
import warnings as _warnings

_warnings.filterwarnings("ignore", message="IProgress not found")
