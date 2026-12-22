"""Sample Boston Common and Beacon Hill. Run python -m boston_pipeline.relief from the repo root.

Source: City of Boston Planning Department 2011 terrain mesh (PDDL), metres
in the city's vertical datum. Keep the measured surface separate from the
viewer's transition into the surrounding flat city.
"""
import json
from pathlib import Path

import numpy as np

from .city3d import load_terrain


def sample(terrain):
    # Roughly the native vertex spacing of the terrain survey.
    step = 20
    x, south = np.meshgrid(np.arange(-760, 421, step), np.arange(-480, 901, step))
    heights = terrain.at(x.ravel(), -south.ravel()).reshape(x.shape)
    if not np.isfinite(heights).all():
        raise ValueError("City terrain does not cover Boston Common and Beacon Hill")
    return dict(west=int(x.min()), north=int(south.min()), step=step, heights=heights.round(2).tolist())


if __name__ == "__main__":
    data = sample(load_terrain(Path("data/city3d/pilot.npz")))
    Path("measured/relief.json").write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
