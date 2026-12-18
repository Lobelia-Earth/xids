"""IDS procedures for indicators that cannot be delta-scaled directly.

Most indicators follow the standard IDS workflow (`IndicatorDeltaScaling.compute_indicator`):
compute the indicator, take the model delta, scale the reference indicator.

For a few indicators, the methodology defines a specific procedure. They are listed in
`IDS_PROCEDURES`, which maps an indicator function to:

* 'scaled_quantity': the function whose output is delta-scaled in place of the indicator.
* 'after_scaling':   the post-scaling adjustment that turns the scaled quantity into the final
                     indicator (applied to the reference and to the adjusted future indicator).

`compute_indicator` looks up the indicator function in this table; any indicator not listed
follows the standard workflow. To add a specific procedure, write its building blocks here and
add an entry to the table (or, from your own code: `procedures.IDS_PROCEDURES[my_func] = {...}`).
"""

from typing import Any, List, Union

import numpy as np
import xarray as xr
import xclim
from lmoments3.distr import gev

from xids import indicators


# --------------------------------------------------------------------------------------------
# Return levels for several return periods
#
# Scaling return levels directly (one delta per return period) can give non-monotonic adjusted
# return levels. Following a procedure similar to Willems and Vrac (2011):
#   1) extract the extremes of the reference and of the historical and future model runs,
#   2) rank each series,                                                  -> rank_extremes
#   3) compute rank-specific deltas on the model data,                    -> standard IDS delta
#   4) apply them to the ranked reference extremes,                       -> standard IDS scaling
#   5) fit the extreme value distribution to the scaled series.           -> fit_return_levels
# Rank-specific deltas require historical and future periods with the same number of years.
# --------------------------------------------------------------------------------------------

def rank_extremes(data: xr.DataArray, mode: str = 'max', freq: str = 'YS') -> xr.DataArray:
    """Extremes per resampling period (e.g. annual maxima), sorted in ascending order along a new
    'rank' dimension (1 = smallest)."""
    extremes = xclim.indices.generic.select_resample_op(data, op=mode, freq=freq).chunk({'time': -1})
    ranked = xr.apply_ufunc(
        np.sort, extremes,
        input_core_dims=[['time']], output_core_dims=[['rank']],
        kwargs={'axis': -1}, dask='parallelized', output_dtypes=[extremes.dtype],
        dask_gufunc_kwargs={'output_sizes': {'rank': extremes.sizes['time']}},
    )
    ranked = ranked.assign_coords(rank=np.arange(1, extremes.sizes['time'] + 1))
    ranked.attrs = extremes.attrs
    return ranked


def fit_return_levels(ranked: xr.DataArray, t: Union[int, List[int]], dist: Any = gev,
                      method: str = 'PWM', mode: str = 'max') -> xr.DataArray:
    """Fit an extreme value distribution to a series of extremes along 'rank' and return the
    return levels for the return periods `t`, along a 'return_period' dimension."""
    params = xclim.indices.stats.fit(ranked.chunk({'rank': -1}), dist=dist, method=method, dim='rank')
    t = np.atleast_1d(t)
    q = 1 - 1 / t if mode == 'max' else 1 / t
    return_levels = xclim.indices.stats.parametric_quantile(params, q=q, dist=dist)
    return return_levels.rename({'quantile': 'return_period'}).assign_coords(return_period=t)


# --------------------------------------------------------------------------------------------
# Indicators with a specific IDS procedure
# --------------------------------------------------------------------------------------------

IDS_PROCEDURES = {
    # Return levels for several return periods: rank-wise deltas, then EVA fit
    # -> monotonic return levels.
    indicators.get_return_levels: {
        'scaled_quantity': rank_extremes,
        'after_scaling': fit_return_levels,
    },
}
