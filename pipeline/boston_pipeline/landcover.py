"""What grows on the ground between the buildings, measured from the USGS NAIP aerial survey of 7 July 2023 (public domain).

The map says where the roads, paths and parks are and nothing about the rest: back yards, front gardens, alleys and lots. The
model drew all of it as sidewalk. The survey's near-infrared band tells plants from paving: a leaf reflects near-infrared and
absorbs red, so the index (NIR - R) / (NIR + R) is well above zero over grass, shrubs and crowns and about zero over asphalt,
brick, concrete, gravel and roofs.

`boston-pipeline landcover boston` downloads the survey over an area in near-infrared, red and green at one pixel a metre
(a dozen pictures, about 60 MB, kept in data/landcover/), and writes one bit for every CELL x CELL square of ground, 1 where
most of it is green, to `measured/ground_green.npz`. The build reads that file and needs no download (see yards.py).

Known weaknesses: a crown over a paved yard reads as green, and so does an ivy-covered wall that leans over one; deep shade is
uncertain, and a cell too dark to judge counts as not green. Never edit the table by hand: run the command again.
"""

from __future__ import annotations

import io
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import audit, world

TABLE = "ground_green.npz"
SURVEY = "USGS NAIP aerial imagery, 7 July 2023"
# Bands 4, 1 and 2 of the survey (near-infrared, red, green) as the picture's red, green and blue; lossless.
URL = (
    "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/exportImage"
    "?bbox={bbox}&bboxSR=26986&imageSR=26986&size={size}&format=png24&bandIds=3,0,1&interpolation=RSP_BilinearInterpolation&f=image"
)
SHEET = 1536  # metres (and pixels) along one side of a downloaded picture
CELL = 2.0  # metres: one bit of the table
GREEN_INDEX = 0.09  # an index above this is a plant (lawn in the parks is 0.2 to 0.5, asphalt and roofs -0.2 to 0.02)
TOO_DARK = 36  # near-infrared plus red, of 510: shade too deep to tell


def _sheets(bounds) -> list[tuple[float, float]]:
    x0, y0, x1, y1 = bounds
    return [(x0 + i * SHEET, y0 + j * SHEET) for j in range(math.ceil((y1 - y0) / SHEET)) for i in range(math.ceil((x1 - x0) / SHEET))]


def _picture(corner: tuple[float, float], folder: Path, force: bool) -> np.ndarray:
    from PIL import Image

    x, y = corner
    cache = folder / f"cir_{x:.0f}_{y:.0f}.png"
    if force or not cache.exists():
        bounds = (x, y, x + SHEET, y + SHEET)
        source = audit.PhotoSource(name="naip-cir", url=URL, attribution=SURVEY)
        data = audit.download(audit.photo_url(bounds, SHEET, source), magic=b"\x89PNG")
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(data)
    return np.asarray(Image.open(io.BytesIO(cache.read_bytes())).convert("RGB"))


def green_pixels(picture: np.ndarray) -> np.ndarray:
    """Whether each pixel of a (near-infrared, red, green) picture is a plant."""
    near, red = picture[..., 0].astype(np.float32), picture[..., 1].astype(np.float32)
    total = near + red
    return ((near - red) > GREEN_INDEX * np.maximum(total, 1.0)) & (total > TOO_DARK)


def cells(green: np.ndarray, size: int = int(CELL)) -> np.ndarray:
    """One value per size x size block of pixels: whether at least half of it is green."""
    rows, cols = green.shape[0] // size, green.shape[1] // size
    return green[: rows * size, : cols * size].reshape(rows, size, cols, size).mean(axis=(1, 3)) >= 0.5


def measure(bounds, folder: Path, force: bool = False) -> np.ndarray:
    """The table of an area: rows from south to north, columns from west to east, CELL metres each."""
    x0, y0, x1, y1 = bounds
    corners = _sheets(bounds)
    with ThreadPoolExecutor(4) as pool:
        pictures = list(pool.map(lambda corner: _picture(corner, folder, force), corners))
    side = int(SHEET / CELL)
    out = np.zeros((math.ceil((y1 - y0) / SHEET) * side, math.ceil((x1 - x0) / SHEET) * side), dtype=bool)
    for (x, y), picture in zip(corners, pictures):
        column, row = int((x - x0) / CELL), int((y - y0) / CELL)
        out[row : row + side, column : column + side] = cells(green_pixels(picture))[::-1]  # a picture's first row is its north edge
    return out[: int((y1 - y0) / CELL), : int((x1 - x0) / CELL)]


def write(path: Path, table: np.ndarray, bounds) -> None:
    np.savez_compressed(
        path, bits=np.packbits(table, axis=1), columns=table.shape[1], origin=np.array(bounds[:2], dtype=np.float64), cell=CELL
    )


class Green:
    """The table as the build reads it: where the ground is green."""

    def __init__(self, table: np.ndarray, origin, cell: float = CELL) -> None:
        self.table, self.origin, self.cell = table, (float(origin[0]), float(origin[1])), float(cell)

    @classmethod
    def read(cls, path: Path) -> "Green | None":
        if not path.exists():
            return None
        with np.load(path) as data:
            table = np.unpackbits(data["bits"], axis=1, count=int(data["columns"])).astype(bool)
            return cls(table, data["origin"], float(data["cell"]))

    def block(self, bounds) -> tuple[np.ndarray, float, float]:
        """The cells that cover a box (outside the table nothing is green), and the world position of the first one's corner."""
        x0, y0, x1, y1 = bounds
        ox, oy = self.origin
        c0, r0 = math.floor((x0 - ox) / self.cell), math.floor((y0 - oy) / self.cell)
        c1, r1 = math.ceil((x1 - ox) / self.cell), math.ceil((y1 - oy) / self.cell)
        out = np.zeros((r1 - r0, c1 - c0), dtype=bool)
        rows, cols = self.table.shape
        rr0, rr1, cc0, cc1 = max(r0, 0), min(r1, rows), max(c0, 0), min(c1, cols)
        if rr0 < rr1 and cc0 < cc1:
            out[rr0 - r0 : rr1 - r0, cc0 - c0 : cc1 - c0] = self.table[rr0:rr1, cc0:cc1]
        return out, ox + c0 * self.cell, oy + r0 * self.cell


def area_bounds(tiles: list[tuple[int, int]]) -> tuple[float, float, float, float]:
    size = world.TILE_SIZE
    xs, ys = [t[0] for t in tiles], [t[1] for t in tiles]
    return min(xs) * size, min(ys) * size, (max(xs) + 1) * size, (max(ys) + 1) * size
