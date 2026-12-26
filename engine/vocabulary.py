"""V4 vocabulary — 4,000+ curated words with domain-mined expansions.
Force tuples: (dV, dA, dD, dU, dG) — deltas, not absolute values.
"""
from engine.forces_curated import EMOTIONAL_VOCABULARY as VOCABULARY
from engine.forces_rated import RATED

VOCABULARY.update(RATED)
