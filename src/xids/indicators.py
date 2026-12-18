import numpy as np
import xarray as xr
import xclim
import xclim.indices.generic
import xclim.indices.stats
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

def get_ranked_extremes(data: xr.DataArray, mode: str = 'max', freq: str = 'YS') -> xr.DataArray:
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


def fit_return_levels(ranked: xr.DataArray, t: Union[int, List[int]], dist: str = 'gumbel_r',
                      method: str = 'ML', mode: str = 'max') -> xr.DataArray:
    """Fit an extreme value distribution to a series of extremes along 'rank' and return the
    return levels for the return periods `t`, along a 'return_period' dimension."""
    params = xclim.indices.stats.fit(ranked.chunk({'rank': -1}), dist=dist, method=method, dim='rank')
    t = np.atleast_1d(t)
    q = 1 - 1 / t if mode == 'max' else 1 / t
    return_levels = xclim.indices.stats.parametric_quantile(params, q=q, dist=dist)
    return return_levels.rename({'quantile': 'return_period'}).assign_coords(return_period=t)


def get_return_levels(data: xr.DataArray, t: Union[int, List[int]], dist: str = 'gumbel_r',
                      method: str = 'ML', mode: str = 'max', freq: str = 'YS') -> xr.DataArray:
    """Return levels for the return periods `t`, from an extreme value fit to the extremes of each
    resampling period (e.g. annual maxima with mode='max', freq='YS').

    Called directly, it returns the return levels. Within IDS (`compute_indicator`), it follows the
    specific procedure for return levels (similar to Willems and Vrac, 2011), which keeps the adjusted
    return levels monotonic across return periods:
      1) extract the extremes of the reference and of the historical and future model runs,
      2) rank each series,
      3) compute rank-specific deltas on the model data,
      4) apply them to the ranked reference extremes,
      5) fit the extreme value distribution to the scaled series.
    Steps 1-4 use `get_ranked_extremes` as the scaled quantity, step 5 `fit_return_levels`.
    Rank-specific deltas require historical and future periods with the same number of years.
    """
    ranked = get_ranked_extremes(data, mode=mode, freq=freq)
    return fit_return_levels(ranked, t=t, dist=dist, method=method, mode=mode)


# IDS procedure for return levels (read by IndicatorDeltaScaling.compute_indicator):
get_return_levels.ids_scaled_quantity = get_ranked_extremes   # deltas are computed and applied on this
get_return_levels.ids_after_scaling = fit_return_levels       # post-scaling adjustment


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
