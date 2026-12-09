"""Geometry and path metrics compatible with AI2-THOR utilities."""

from __future__ import annotations

import math
from typing import Mapping, Sequence


def vector_distance(v0: Mapping[str, float], v1: Mapping[str, float]) -> float:
    """Euclidean 3D distance between two position dicts."""
    dx = v0["x"] - v1["x"]
    dy = v0["y"] - v1["y"]
    dz = v0["z"] - v1["z"]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def path_distance(path: Sequence[Mapping[str, float]]) -> float:
    """Total Euclidean length of a sequence of position dicts."""
    return sum(vector_distance(path[i], path[i + 1]) for i in range(len(path) - 1))
