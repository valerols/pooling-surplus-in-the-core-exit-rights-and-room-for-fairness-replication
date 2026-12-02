"""Tests of lib/scen.py (version 0.3) on a small synthetic data folder: no IDEAL file is needed.
Run from the repository root:  python lib/test_scen.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lib.scen as scen  # noqa: E402   (importing reads no file)

rng0 = np.random.default_rng(3)
H, NH = 48, 12
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    demand = rng0.uniform(0.1, 2.0, (NH, H))
    np.savez(tmp / "demand_2025.npz", ids=np.arange(100, 100 + NH), weights=rng0.integers(1, 4, NH),
             demand=demand, demand_mh=demand * 0.9)
    utc = pd.date_range("2025-06-01", periods=H, freq="h", tz="UTC")
    tilt = np.clip(np.sin((np.arange(H) % 24 - 6) / 12 * np.pi), 0, None)
    pd.DataFrame(dict(utc=utc.strftime("%Y-%m-%dT%H:%M:%SZ"), pv_tilt30_kw_per_kwp=tilt,
                      pv_horizontal_kw_per_kwp=0.8 * tilt)).to_csv(tmp / "pv_2025_hourly.csv", index=False)
    data = scen.load(tmp)
    assert data.demand.shape == (NH, H) and len(data.ids) == NH and str(data.local.dt.tz) == "Europe/Bucharest"
    for n, k in [(5, 0), (5, 1), (10, 3), (12, 0)]:
        ix = scen.draw(n, np.random.default_rng([20261006, n, k]), NH)
        ref = np.sort(np.random.default_rng([20261006, n, k]).choice(NH, size=n, replace=False))
        assert np.array_equal(ix, ref) and len(set(ix.tolist())) == n and np.all(np.diff(ix) > 0)
    ix = scen.draw(6, np.random.default_rng([20261006, 6, 0]), NH)
    assert np.allclose(scen.positions(data, ix), 3.0 * tilt[None, :] - demand[ix])
    assert np.allclose(scen.positions(data, ix, kwp=1.5, pv="horizontal"), 1.5 * 0.8 * tilt[None, :] - demand[ix])
    assert np.allclose(scen.positions(data, ix, demand="mh"), 3.0 * tilt[None, :] - 0.9 * demand[ix])
    pros = np.array([True, False] * 3)
    Zp = scen.positions(data, ix, prosumer=pros)
    assert np.allclose(Zp[~pros], -demand[ix][~pros]) and np.allclose(Zp[pros], 3.0 * tilt[None, :] - demand[ix][pros])
    sub = tmp / "pv"; sub.mkdir(); (tmp / "pv_2025_hourly.csv").rename(sub / "pv_2025_hourly.csv")
    assert np.allclose(scen.load(tmp, pv_folder=sub).pv["tilt30"], tilt)
    try:
        scen.load(tmp)
        raise AssertionError("no error for a missing file")
    except FileNotFoundError as e:
        assert "pv_2025_hourly.csv" in str(e)
print("test_scen: all checks passed")
