"""Audition script shared by every engine (no third-party imports, so any venv can import it).

TEXT      : the exact audition paragraph (what ASR is compared against).
SENTENCES : TEXT split into sentences, as the engines receive it.
SAY       : TTS-only respellings applied to every engine before synthesis.
            "NeRF" -> "nerf" (one word), "3D" -> "three D".
"""
import re

TEXT = (
    "In 2022, a paper from NVIDIA showed that a neural network can memorize a huge image in two and a half minutes. "
    "The earlier method it compares against trained for 36.9 hours. "
    "The trick is a multiresolution hash encoding: sixteen grids, from coarse to fine, each stored in a table of fixed size. "
    "On our own test image, a hash table with two to the eighteenth slots reaches 39.2 decibels, and the small text is crisp. "
    "But the highest score goes to the version with no hashing at all. "
    "Next time, we take this table into 3D, and see how NeRF rebuilds a scene from a handful of photos."
)

SENTENCES = re.split(r"(?<=[.!?])\s+", TEXT.strip())

# Applied in order. Engine-specific extras live in each gen_*.py (EXTRA_SAY).
SAY = [
    (r"\bNeRF\b", "nerf"),
    (r"\b3D\b", "three D"),
]


def spoken(sentence: str, extra=()) -> str:
    s = sentence
    for pat, rep in list(SAY) + list(extra):
        s = re.sub(pat, rep, s)
    return s


if __name__ == "__main__":
    for i, s in enumerate(SENTENCES, 1):
        print(i, spoken(s))
