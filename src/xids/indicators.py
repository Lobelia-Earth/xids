"""Ready-to-use climate indicators for IDS that are not available (or not in this form) in xclim.

Any function can be used as an indicator in `IndicatorDeltaScaling.compute_indicator`, so this module
only collects indicators that are generally useful. To add one, write a function that:

* takes the input variable(s) as positional arguments (in the order passed as `reference_data` and
  `model_data`), plus a `freq` keyword with the resampling frequency (e.g. 'YS');
* returns a DataArray with one value per resampling period along 'time' (averaged within each IDS
  period by `compute_indicator`), or one value per period if used with `aggregation=None`;
* only computes the indicator: no IDS logic here.

Most indicators follow the standard IDS workflow. If the methodology defines a specific procedure for
an indicator (e.g. `get_return_levels`), add it to `IDS_PROCEDURES` in procedures.py
(`xids.procedures`); the indicator function itself stays here.
"""

import numpy as np
import xarray as xr
import xclim
import xclim.indices.stats
from lmoments3.distr import gev
from typing import Callable, Union, List, Tuple, Dict, Any
from xids import utils


def get_windpowerdensity(sfcWind: xr.DataArray, freq: str = 'YS') -> xr.DataArray:
    power = 3
    wpd = 0.5*1.225*(sfcWind**power).resample(time=freq).mean()
    return wpd


def get_percentile_value(data: xr.DataArray, quantile: float = 0.9, freq: str = 'YS') -> xr.DataArray:
    data_resampled = data.resample(time=freq)
    percentile_value = data_resampled.quantile(q=quantile)
    return percentile_value

def get_drought_sev(spi: xr.DataArray, threshold: float = -1, freq: str = 'YS') -> xr.DataArray:
    # Check xclim.indices.generic.spell_mask to later compute severity mean, max or sum
    spi_drought = xr.where(spi < threshold, spi, 0).resample(time=freq).sum()
    return spi_drought

def get_drought_dur(spi: xr.DataArray, threshold: float = -1, freq: str = 'YS') -> xr.DataArray:
    # Check xclim.indices.generic.spell_length_statistics instead
    spi_drought = xr.where(spi < threshold, 1, 0).resample(time=freq).sum()
    return spi_drought

def get_return_levels(data: xr.DataArray, t: Union[int, List[int]], dist: Any = gev,
                      method: str = 'PWM', mode: str = 'max', freq: str = 'YS') -> xr.DataArray:
    """Return levels for the return periods `t`, from an extreme value fit to the extremes of each
    resampling period (e.g. annual maxima with mode='max', freq='YS'). By default, a GEV distribution
    fitted with L-moments (method='PWM', lmoments3 distribution), robust for short samples and fast.

    Within IDS, several return periods follow a specific procedure that keeps the adjusted return
    levels monotonic (see xids.procedures). Prefer it to xclim.indices.stats.frequency_analysis when
    computing more than one return period.
    """
    return xclim.indices.stats.frequency_analysis(data, mode=mode, t=t, dist=dist, method=method, freq=freq)


def get_dtrx(tasmax: xr.DataArray, tasmin: xr.DataArray, freq: str = '1YS') -> xr.DataArray:
    dtr = tasmax - tasmin
    return dtr.resample(time=freq).max()


def get_cooldd(tasmin: xr.DataArray, tas: xr.DataArray, tasmax: xr.DataArray, thresh: Union[float, List[float], List[xr.DataArray]], freq = '1YS') -> xr.DataArray:
    # Spinoni et al. 2018
    if isinstance(thresh, list):  # Check if thresholds is a list
        thresh_tasmin, thresh_tas, thresh_tasmax = thresh
    else:
        thresh_tasmin = thresh
        thresh_tas = thresh
        thresh_tasmax = thresh
    cdd_data1 = 0*tas
    cdd_data2 = (tasmax - thresh_tasmax) / 4
    cdd_data3 = ((tasmax - thresh_tasmax) / 2) - ((thresh_tasmin-tasmin) / 4)
    cdd_data4 = (tas - thresh_tas)

    cdd_data = cdd_data1
    cdd_data = xr.where((tas <= thresh_tas) & (thresh_tasmax < tasmax), cdd_data2, cdd_data)
    cdd_data = xr.where((tasmin < thresh_tasmin) & (thresh_tas < tas), cdd_data3, cdd_data)
    cdd_data = xr.where((tasmin >= thresh_tasmin), cdd_data4, cdd_data)

    return cdd_data.resample(time=freq).sum()
