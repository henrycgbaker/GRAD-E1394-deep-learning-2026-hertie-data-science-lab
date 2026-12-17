"""Fake scikit-learn dataset fetchers that download (offline harness only).

Currently: `sklearn.datasets.fetch_california_housing`. The real function
downloads an archive from figshare on first call. The fake returns a small
synthetic table with the real column names, realistic feature scales (so
that "raw vs standardised" comparisons still exercise the same code paths)
and the real return types (Bunch, or (X, y) with `return_X_y=True`,
DataFrames with `as_frame=True`).

Added for labs/labs-workshop-proposed/02_from-ml-to-dl.ipynb and
labs/lab-02_feedforward-networks.ipynb.
"""
from __future__ import annotations

from . import log

_CAL_FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
                 "Population", "AveOccup", "Latitude", "Longitude"]
_CAL_N = 2000


def _california(return_X_y=False, as_frame=False, **_ignored):
    import numpy as np
    from sklearn.utils import Bunch

    import os
    r = np.random.default_rng(20640)
    n = int(os.environ.get("DLW_OFFLINE_N_CAL", _CAL_N))   # e.g. 20640 to time the real size
    med_inc = r.gamma(4.0, 1.0, n).clip(0.5, 15.0)
    house_age = r.integers(1, 53, n).astype(float)
    ave_rooms = r.normal(5.4, 1.2, n).clip(1.0, 15.0)
    ave_bedrms = r.normal(1.1, 0.15, n).clip(0.5, 3.0)
    population = r.gamma(2.0, 700.0, n).clip(3.0, 35000.0)
    ave_occup = r.normal(3.0, 0.8, n).clip(1.0, 10.0)
    lat = r.uniform(32.5, 42.0, n)
    lon = -124.3 + (42.0 - lat) * 0.9 + r.normal(0, 0.8, n)
    coast = np.exp(-np.abs(lon + 124.3 - (42.0 - lat) * 0.9) / 1.5)
    y = (0.45 * med_inc + 0.8 * coast + 0.004 * house_age
         + r.normal(0, 0.35, n)).clip(0.15, 5.00001)
    X = np.column_stack([med_inc, house_age, ave_rooms, ave_bedrms,
                         population, ave_occup, lat, lon])
    log(f"faked sklearn.datasets.fetch_california_housing ({n} synthetic rows)")

    frame = None
    data, target = X, y
    if as_frame:
        import pandas as pd
        data = pd.DataFrame(X, columns=_CAL_FEATURES)
        target = pd.Series(y, name="MedHouseVal")
        frame = pd.concat([data, target], axis=1)
    if return_X_y:
        return data, target
    return Bunch(data=data, target=target, frame=frame, target_names=["MedHouseVal"],
                 feature_names=list(_CAL_FEATURES),
                 DESCR="Synthetic stand-in for the California housing data (DLW_OFFLINE).")


def patch_sklearn_datasets(mod) -> None:
    def fetch_california_housing(*, data_home=None, download_if_missing=True,
                                 return_X_y=False, as_frame=False, **kw):
        return _california(return_X_y=return_X_y, as_frame=as_frame)

    mod.fetch_california_housing = fetch_california_housing
    try:
        import sklearn.datasets._california_housing as _cal
        _cal.fetch_california_housing = fetch_california_housing
    except Exception:  # private module layout may change; the public name is what matters
        pass
