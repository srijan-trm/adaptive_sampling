"""Minimal 3-component vector helpers (float64 arrays)."""

import numpy as np


def vec3(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> np.ndarray:
    """Create a float64 3-vector."""
    return np.array([x, y, z], dtype=np.float64)


def dot(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[0] + a[1] * b[1] + a[2] * b[2])


def length_squared(v: np.ndarray) -> float:
    return dot(v, v)


def length(v: np.ndarray) -> float:
    return np.sqrt(length_squared(v))


def unit_vector(v: np.ndarray) -> np.ndarray:
    return v / length(v)
