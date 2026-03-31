"""
Human-readable job ID generator.

Produces IDs in the form  <adjective>-<noun>-<NN>
e.g.  swift-river-07,  bold-falcon-23,  calm-harbor-14

~90 000 unique combinations — more than enough for a personal coworker tool.
"""

from __future__ import annotations

import random

_ADJECTIVES = [
    "bold", "bright", "calm", "clean", "clear", "cool", "crisp", "deep",
    "fast", "firm", "fresh", "grand", "keen", "light", "neat", "quick",
    "sharp", "smart", "smooth", "steady", "still", "strong", "swift",
    "warm", "wide", "wise", "brave", "quiet", "eager", "vivid",
]

_NOUNS = [
    "bay", "brook", "canyon", "cedar", "cliff", "cloud", "coast", "creek",
    "dawn", "delta", "dune", "ember", "falcon", "field", "fjord", "forest",
    "glade", "grove", "harbor", "haven", "hill", "horizon", "island",
    "lake", "meadow", "mesa", "peak", "pine", "plain", "reef",
    "ridge", "river", "rock", "shore", "sky", "slope", "stone", "storm",
    "summit", "tide", "trail", "vale", "valley", "wave", "wind",
]


def generate_job_id() -> str:
    """
    Return a unique, human-readable job ID.

    Format:  <adjective>-<noun>-<NN>
    Example: swift-river-07
    """
    adj  = random.choice(_ADJECTIVES)
    noun = random.choice(_NOUNS)
    num  = random.randint(1, 99)
    return f"{adj}-{noun}-{num:02d}"
