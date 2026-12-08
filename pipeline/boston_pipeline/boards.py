"""Ballpark boards: the large plain boards (video boards, sign boards) that stand above and behind the stands.

A board is a point in a file in fixes/ (fixes/fenway/boards.geojson) carrying the project's own tags; OpenStreetMap has no tag
for it. The point is the middle of the board's foot, and the board is a plain dark panel on a steel frame, never with lettering,
a picture or a logo (a board of this kind is a screen whose picture the map cannot know):

- `ballpark:board`: `video` or `sign`; any value makes the point a board (the value is only a label).
- `direction`: where the face looks, degrees clockwise from north.
- `width`: the board's length along its face, metres (else 12).
- `height`: to the top edge, above the ground the model stands on (the field), as for every other object.
- `min_height`: to the bottom edge of the board (else 0.4 of `height`).
- `board:base`: the surface the legs stand on (the roof of the stands, say); else the ground, 0.
- `board:depth`: how far the frame stands out behind the face (else 1.2 m).
- `colour`: the face (else near black).

The frame is a steel rim round the panel, uprights behind it, a walkway along the foot on the back, and legs from the foot to the
base where the board does not stand on the ground. About 110 triangles for a board of 30 m; the legs add 24 each.
"""

from __future__ import annotations

import numpy as np

from .features import parse_length
from .furniture import _frame, _Opts, cuboid, face
from .mesh import colour_bytes

BOARD_WIDTH, BOARD_RANGE = 12.0, (3.0, 60.0)
BOARD_HEIGHT, BOARD_HEIGHT_RANGE = 12.0, (2.0, 60.0)
BOARD_DEPTH = 1.2
BOARD_FACE, BOARD_FRAME, BOARD_LEG, BOARD_WALK = "#14171a", "#5b6166", "#4c5258", "#6a7076"
RIM = 0.28  # the steel rim's width round the panel
PANEL = 0.35  # the panel's thickness
LEG_SPACING, LEG_SIZE = 8.0, 0.36
UPRIGHT_SPACING = 5.0
WALK_DEPTH = 1.1  # the walkway along the foot, on the back


def board_tags(tags: dict) -> bool:
    return bool((tags or {}).get("ballpark:board"))


def interpret(tags: dict) -> tuple | None:
    """`features._object`'s hook (see extras.py): a point tagged `ballpark:board`."""
    if board_tags(tags):
        return "ballpark_board", None, None
    return None


def _board(p, x, y, d, o: _Opts) -> None:
    tags = o.tags or {}
    width = min(max(parse_length(tags.get("width")) or BOARD_WIDTH, BOARD_RANGE[0]), BOARD_RANGE[1])
    top = o.tall(BOARD_HEIGHT, *BOARD_HEIGHT_RANGE)
    bottom = parse_length(tags.get("min_height"))
    bottom = bottom if bottom is not None and 0.0 <= bottom < top - 1.0 else top * 0.4
    base = parse_length(tags.get("board:base")) or 0.0
    base = min(max(base, 0.0), bottom - 0.2)  # the walkway's underside is as low as the legs can start
    depth = min(max(parse_length(tags.get("board:depth")) or BOARD_DEPTH, 0.5), 3.0)
    W = _frame(x, y, d)
    face_colour = colour_bytes(o.colour) if o.colour else colour_bytes(BOARD_FACE, o.shade)
    steel, leg, walk = colour_bytes(BOARD_FRAME), colour_bytes(BOARD_LEG), colour_bytes(BOARD_WALK)
    half = width / 2
    # The face: a flat panel with a thin body behind it, then the steel rim round its four edges. v runs toward the viewer.
    front = PANEL / 2
    cuboid(p, face_colour, W, -half, half, -front, front, bottom, top, faces="frlRtb")
    toward = np.array(W(0.0, 1.0, 0.0)) - np.array(W(0.0, 0.0, 0.0))
    for a, b in ((bottom, bottom + RIM), (top - RIM, top)):  # the foot and head of the rim
        face(p, steel, [W(-half, front + 0.02, a), W(half, front + 0.02, a), W(half, front + 0.02, b), W(-half, front + 0.02, b)], toward)
    for u0, u1 in ((-half, -half + RIM), (half - RIM, half)):  # its ends
        face(p, steel, [W(u0, front + 0.02, bottom), W(u1, front + 0.02, bottom), W(u1, front + 0.02, top), W(u0, front + 0.02, top)], toward)
    # The back: an upright every few metres from the foot to the head, standing out `depth` behind the panel, and a rail along the top.
    count = max(2, int(round(width / UPRIGHT_SPACING)) + 1)
    for u in np.linspace(-half + 0.3, half - 0.3, count):
        cuboid(p, steel, W, u - 0.15, u + 0.15, -front - depth, -front, bottom, top, faces="rlRt")
    cuboid(p, steel, W, -half, half, -front - depth, -front - depth + 0.3, top - 0.4, top, faces="rtbRl")
    # A walkway along the foot, behind the board.
    cuboid(p, walk, W, -half, half, -front - depth - WALK_DEPTH, -front, bottom - 0.2, bottom, faces="tbrRl")
    # Legs from the foot down to the base, a pair every LEG_SPACING metres, braced across.
    drop = bottom - 0.2 - base
    if drop > 0.05:
        n = max(2, int(round(width / LEG_SPACING)) + 1)
        for u in np.linspace(-half + 0.8, half - 0.8, n):
            for v in (-front - depth * 0.5, -front - depth - WALK_DEPTH + 0.2):
                cuboid(p, leg, W, u - LEG_SIZE / 2, u + LEG_SIZE / 2, v - LEG_SIZE / 2, v + LEG_SIZE / 2, base, bottom - 0.2, faces="frlR")


SHAPES = {"ballpark_board": _board}
