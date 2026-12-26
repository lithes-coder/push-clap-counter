"""Pixel-art Harry Potter & Golden Snitch RGBA sprites and alpha-blending helpers."""

from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np

# RGBA palette (R, G, B, A)
_PALETTE: Dict[str, Tuple[int, int, int, int]] = {
    ".": (0, 0, 0, 0),          # transparent
    "H": (28, 24, 26, 255),     # dark messy hair / robe
    "S": (245, 205, 168, 255),  # skin
    "G": (245, 195, 45, 255),   # Gryffindor gold / Snitch gold
    "C": (175, 28, 36, 255),    # Gryffindor crimson
    "K": (20, 20, 26, 255),     # glasses / outline
    "L": (255, 235, 90, 255),   # lightning scar / bright gold highlight
    "B": (128, 74, 34, 255),    # broomstick handle (brown)
    "T": (195, 155, 82, 255),   # broom bristles (tan/straw)
    "W": (245, 248, 255, 255),  # Snitch wings (white)
    "Y": (235, 215, 130, 255),  # Snitch wing gold trim
}

# 16x16 pixel-art Harry Potter on Nimbus 2000 (facing right), 3x -> 48x48
_HARRY_FRAME_0 = (
    "......HHHH......",
    ".....HHHHHH.....",
    ".....HHLLHH.....",
    "....SSKSSKSS....",
    "....SSKSSKSS....",
    ".....SSSSSS.....",
    "...CCGGCCGGCC...",
    "..CC.CCCCCC.CC..",
    ".....HHHHHH.....",
    "....HHHHHHHH....",
    ".TT.BBBBBBBBBBBB",
    "TTTBBBBBBBBBBBBB",
    ".TT..HHHHHH.....",
    "....HH....HH....",
    "................",
    "................",
)

# 16x16 pixel-art Harry Potter on Nimbus 2000 (scarf fluttering, cape lifted)
_HARRY_FRAME_1 = (
    "................",
    "......HHHH......",
    ".....HHHHHH.....",
    ".....HHLLHH.....",
    "....SSKSSKSS....",
    "....SSKSSKSS....",
    "..CC.SSSSSS.....",
    ".CCGGCCCCCCGG...",
    ".....HHHHHH.....",
    "....HHHHHHHH....",
    "TTT.BBBBBBBBBBBB",
    ".TTBBBBBBBBBBBBB",
    ".....HHHHHH.....",
    "....HH....HH....",
    "................",
    "................",
)

# 16x16 pixel-art Golden Snitch, wing up, 2x -> 32x32
_SNITCH_FRAME_0 = (
    ".WWW........WWW.",
    "..WWY......YWW..",
    "...WWY....YWW...",
    "....WWY..YWW....",
    "......GGGG......",
    ".....GLLLLG.....",
    "....GLLGGGG.....",
    "....GGGGGGG.....",
    "....GGGGGGG.....",
    ".....GGGGG......",
    "......GGG.......",
    "................",
    "................",
    "................",
    "................",
    "................",
)

# 16x16 pixel-art Golden Snitch, wing down, 2x -> 32x32
_SNITCH_FRAME_1 = (
    "................",
    "................",
    "......GGGG......",
    ".....GLLLLG.....",
    "....GLLGGGG.....",
    "....GGGGGGG.....",
    "...YWWGGGGWWY...",
    "..YWW.GGGG.WWY..",
    ".WWW...GG...WWW.",
    "................",
    "................",
    "................",
    "................",
    "................",
    "................",
    "................",
)


def _grid_to_rgba(grid: Tuple[str, ...], scale: int) -> np.ndarray:
    h = len(grid)
    w = len(grid[0])
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    for y, row in enumerate(grid):
        for x, ch in enumerate(row):
            arr[y, x] = _PALETTE.get(ch, (0, 0, 0, 0))
    if scale > 1:
        arr = cv2.resize(arr, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
    return arr


HARRY_BROOM_SPRITES_RGBA: Tuple[np.ndarray, np.ndarray] = (
    _grid_to_rgba(_HARRY_FRAME_0, scale=3),  # 48x48
    _grid_to_rgba(_HARRY_FRAME_1, scale=3),  # 48x48
)

SNITCH_SPRITES_RGBA: Tuple[np.ndarray, np.ndarray] = (
    _grid_to_rgba(_SNITCH_FRAME_0, scale=2),  # 32x32
    _grid_to_rgba(_SNITCH_FRAME_1, scale=2),  # 32x32
)


def alpha_blend_rgba(
    dst_bgr: np.ndarray,
    sprite_rgba: np.ndarray,
    x: int,
    y: int,
) -> None:
    """Alpha-blend an RGBA sprite onto ``dst_bgr`` in-place at top-left ``(x, y)``."""
    dh, dw = dst_bgr.shape[:2]
    sh, sw = sprite_rgba.shape[:2]

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(dw, x + sw)
    y2 = min(dh, y + sh)
    if x2 <= x1 or y2 <= y1:
        return

    sx1 = x1 - x
    sy1 = y1 - y
    sx2 = sx1 + (x2 - x1)
    sy2 = sy1 + (y2 - y1)

    patch = sprite_rgba[sy1:sy2, sx1:sx2]
    alpha = patch[:, :, 3:4].astype(np.float32) / 255.0
    if not np.any(alpha > 0.0):
        return

    sprite_bgr = patch[:, :, :3][:, :, ::-1].astype(np.float32)
    roi = dst_bgr[y1:y2, x1:x2].astype(np.float32)
    blended = sprite_bgr * alpha + roi * (1.0 - alpha)
    dst_bgr[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
