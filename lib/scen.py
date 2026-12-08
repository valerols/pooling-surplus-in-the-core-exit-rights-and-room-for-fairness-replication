"""The community builder of the calibration: hourly net positions for a drawn community (shared library, v0.3).

Moved here from paper1a/code/scen.py (the author's decision of that day), so that 1A and a companion paper draw the
same communities from the same code. Nothing is read when the module is imported: the caller loads the data with
load(), giving the folder that holds them, and passes them on. The folders, the scenarios and the prices stay with the
paper that runs them. 1A's paper1a/code/scen.py holds its data locations and constants and calls this module.

    data = load(folder)                         # demand_2025.npz and pv_2025_hourly.csv in folder (pv_folder if given)
    ix = draw(n, rng, len(data.ids))            # rng = numpy.random.default_rng([20261006, n, k]) in 1A's calibration
    Z = positions(data, ix, kwp=3.0)            # n x 8,760 net positions, kWh: kwp * pv - demand

The code of draw and positions is unchanged from scen.py. Only the data are passed in instead of read at import.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class CommunityData:
    """The data a community is built from: the homes (ids, needs weights), their hourly demand (n_homes x hours) and
    month-hour demand, the solar profile per kWp by orientation, the local times of the hours, and the solar table."""
    ids: np.ndarray
    weights: np.ndarray
    demand: np.ndarray
    demand_mh: np.ndarray
    pv: dict
    local: object
    pv_table: object


def load(folder, pv_folder=None, demand_file="demand_2025.npz", pv_file="pv_2025_hourly.csv",
         timezone="Europe/Bucharest") -> CommunityData:
    """Read the prepared demand (an npz with ids, weights, demand, demand_mh) from folder and the solar profile (a csv
    with columns utc, pv_tilt30_kw_per_kwp, pv_horizontal_kw_per_kwp) from pv_folder, or from folder if not given.
    Raises FileNotFoundError naming the missing file."""
    import pandas as pd
    folder = Path(folder)
    pv_folder = folder if pv_folder is None else Path(pv_folder)
    for f in (folder / demand_file, pv_folder / pv_file):
        if not f.exists():
            raise FileNotFoundError(f"lib.scen.load: {f} is missing")
    d = np.load(folder / demand_file)
    tab = pd.read_csv(pv_folder / pv_file)
    pv = {"tilt30": tab["pv_tilt30_kw_per_kwp"].values, "horizontal": tab["pv_horizontal_kw_per_kwp"].values}
    local = pd.to_datetime(tab["utc"], utc=True).dt.tz_convert(timezone)
    return CommunityData(ids=d["ids"], weights=d["weights"], demand=d["demand"], demand_mh=d["demand_mh"], pv=pv,
                         local=local, pv_table=tab)


def draw(n, rng, n_homes):
    """The homes of one community: n of the n_homes indices, without replacement, sorted."""
    return np.sort(rng.choice(n_homes, size=n, replace=False))


def positions(data: CommunityData, ix, kwp=3.0, pv="tilt30", demand="hourly", prosumer=None):
    """Net hourly positions (kWh): kwp * pv - demand; prosumer mask selects homes with panels."""
    D = data.demand[ix] if demand == "hourly" else data.demand_mh[ix]
    k = np.full(len(ix), float(kwp)) if prosumer is None else np.where(prosumer, float(kwp), 0.0)
    return k[:, None] * data.pv[pv][None, :] - D
