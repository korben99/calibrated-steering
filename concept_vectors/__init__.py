"""calibrated-steering — extract, validate and apply concept directions.

A toolkit for isolating a concept in a language model's activations from **minimal
prompt pairs**, checking that you isolated what you think you did, and applying it at
inference without breaking the model.

Most of the value is in the controls, not the extraction: a difference of means takes ten
lines, but it produces a vector that *looks* correct in a great many cases where it isn't.
"""

from .tap import ResidualTap
from .prompts import chat_prompt, compose
from .extract import direction, extract_all, norms, save, separability
from .probe import max_clean, run as probe_run, verdict as probe_verdict

__all__ = ["ResidualTap", "chat_prompt", "compose", "direction", "extract_all", "norms",
           "save", "separability", "probe_run", "probe_verdict", "max_clean"]
__version__ = "0.2.0"
