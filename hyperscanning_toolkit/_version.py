"""
Hyperscanning Toolkit

Copyright (c) 2026 Dr. Yael Hodaya Moshe.

Lead Developer:
    Dr. Yael Hodaya Moshe

Developed in collaboration with the Social Neuroscience Lab.

Scientific Supervision:
    Dr. Hila Gvirts
    Dr. Anat Dahan

This file is part of the Hyperscanning Toolkit.

---

Single source of truth for the toolkit's version.

Bump this one string for every release; pyproject.toml reads it dynamically
(see [tool.setuptools.dynamic] in pyproject.toml) so it never needs to be
updated in two places.
"""

__version__ = "2.4.1"  # v2: selectable connectivity measure (pearson / wtc / ccorr); 2.1: ccorr safeguards; 2.2: combined two-brain graph; 2.3: density threshold, Fisher z, pseudo-dyad graphs; 2.4: separate inter/intra edge rules, extended measures, ROIs
