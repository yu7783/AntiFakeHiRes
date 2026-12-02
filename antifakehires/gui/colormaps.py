"""Fast 256-entry RGBA colormaps for spectrogram rendering."""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np


_CONTROL_POINTS: Dict[str, List[Tuple[float, Tuple[int, int, int]]]] = {
    "Inferno": [
        (0.00, (0, 0, 4)),
        (0.18, (40, 11, 84)),
        (0.40, (101, 21, 110)),
        (0.60, (187, 55, 84)),
        (0.80, (249, 142, 9)),
        (1.00, (252, 255, 164)),
    ],
    "Magma": [
        (0.00, (0, 0, 4)),
        (0.20, (35, 17, 81)),
        (0.45, (114, 31, 129)),
        (0.70, (217, 71, 108)),
        (0.88, (254, 159, 109)),
        (1.00, (252, 253, 191)),
    ],
    "Viridis": [
        (0.00, (68, 1, 84)),
        (0.25, (59, 82, 139)),
        (0.50, (33, 145, 140)),
        (0.75, (94, 201, 98)),
        (1.00, (253, 231, 37)),
    ],
    "Turbo": [
        (0.00, (12, 18, 45)),
        (0.20, (48, 96, 224)),
        (0.45, (28, 200, 170)),
        (0.68, (182, 226, 48)),
        (0.85, (248, 130, 24)),
        (1.00, (180, 18, 18)),
    ],
    "Classic": [
        (0.00, (0, 0, 0)),
        (0.25, (0, 24, 130)),
        (0.50, (120, 0, 165)),
        (0.75, (235, 65, 15)),
        (0.92, (255, 220, 25)),
        (1.00, (255, 255, 255)),
    ],
}


def _build_lut(name: str) -> np.ndarray:
    pts = _CONTROL_POINTS.get(name, _CONTROL_POINTS["Inferno"])
    xp = np.array([p[0] for p in pts], dtype=np.float64)
    x = np.linspace(0.0, 1.0, 256)
    lut = np.empty((256, 4), dtype=np.uint8)
    for ch in range(3):
        fp = np.array([p[1][ch] for p in pts], dtype=np.float64)
        lut[:, ch] = np.clip(np.round(np.interp(x, xp, fp)), 0, 255).astype(np.uint8)
    lut[:, 3] = 255
    return lut


COLORMAP_LUTS: Dict[str, np.ndarray] = {
    name: _build_lut(name) for name in _CONTROL_POINTS
}

COLORMAP_NAMES: List[str] = list(_CONTROL_POINTS.keys())


def apply_colormap(norm_0_to_1: np.ndarray, name: str = "Inferno") -> np.ndarray:
    """Map a 2D array in [0, 1] to an RGBA uint8 image array (H, W, 4)."""
    lut = COLORMAP_LUTS.get(name, COLORMAP_LUTS["Inferno"])
    idx = np.clip(np.round(norm_0_to_1 * 255.0), 0, 255).astype(np.uint8)
    return lut[idx]
