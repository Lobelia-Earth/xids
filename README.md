# xids

**xids** is a small, [xarray](https://xarray.dev)-based Python package for the
**Indicator Delta Scaling (IDS)** method. IDS bias-corrects climate indicators
computed from climate model projections, such as CMIP6.

The method is described in
[Peña-Izquierdo et al. (2026)](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-5966/).

## Goal

Raw climate model outputs are biased compared with observations. The usual fix is
to bias-adjust the input variables (temperature, precipitation, wind, …) and then
compute indicators from the adjusted variables. That approach is expensive and
it might introduce artificial noise and distortions to both the observational 
reference and the climate model projected signals.

IDS works on the **indicator** instead of the input variables:

1. Compute the indicator from an observational reference (for example ERA5) for
   a historical period. The result is the "truth" baseline.
2. Compute the same indicator from the raw model for the historical period and
   for one or more future periods.
3. Take the **climate change signal** (the *delta*) from the model only, as the
   difference or ratio between the future and historical model indicators.
4. Apply that delta to the observed baseline.

Some indicators need an adjustment to give valid results from biased model data,
for example a fixed threshold such as 30 ºC, or values that must stay within a
physical range. IDS applies these
[**indicator-specific adjustments**](#method) to the
indicator computation itself, only where needed, instead of to the input data.

The result keeps the observed climatology and adds the change projected by the
model. The package works with any indicator function: an `xclim` index, an
`xclim` indicator, or your own function.

## Quick example: TX30

The number of days per year with maximum temperature above 30 ºC, from ERA5 as the
observational reference and a CMIP6 ensemble as the model (the
[tutorial data](#examples)):

```python
import xarray as xr
import xclim
from xids import IndicatorDeltaScaling

# Observations (ERA5) for the historical period, raw model (CMIP6) for the historical + future periods
tasmax_ref = xr.open_zarr('data/tasmax_ref.zarr')['tasmax']
tasmax_model = xr.concat([xr.open_zarr('data/tasmax_hist.zarr')['tasmax'],
                          xr.open_zarr('data/tasmax_fut.zarr')['tasmax']], dim='time')

ids = IndicatorDeltaScaling(hist_period=['1951', '1970'],
                            fut_period=[['1971', '1990'], ['1991', '2010']])

tx30_ref, tx30_hist, tx30_fut, tx30_delta = ids.compute_indicator(
    indicator_func=xclim.indices.tx_days_above,   # any xclim index or your own function
    reference_data=tasmax_ref,
    model_data=tasmax_model,
    thresh='30 degC',
    correct_threshold=True,   # adapt the 30 ºC threshold to each model's climate
    freq='YS',                # annual counts, averaged within each period
    delta_mode='+',           # additive change: TX30_ref + (TX30_model,fut - TX30_model,hist)
    bounds=(0, 360),          # a number of days per year (360-day calendar)
)

tx30_fut.plot(col='realization', row='period')    # bias-adjusted TX30 per model and future period
```

* `tx30_ref`: observed TX30 for the historical period (the baseline).
* `tx30_delta`: change projected by each model for each future period.
* `tx30_fut`: bias-adjusted future TX30, `tx30_ref + tx30_delta`, with dimensions
  `(period, realization, lat, lon)`: the observed climatology plus each model's change.

Two indicator-specific adjustments matter for TX30:

* **Threshold correction** (`correct_threshold=True`). Because the model is biased, a
  fixed 30 ºC does not mean the same in the model as in the observations: a model that
  runs 3 ºC too cold rarely exceeds 30 ºC where the observed climate often does, and
  its change signal is underestimated. The model threshold is replaced, at every grid
  point and for every model, by the model value at the **same quantile** that 30 ºC
  has in the observations over the historical period. The observed indicator still
  uses 30 ºC. To see the corrected thresholds, call `xids.utils.correct_threshold`
  directly.
* **Physical bounds** (`bounds=(0, 360)`). An additive delta could push a number of
  days below 0 or above the days in the year; the adjusted indicator is clipped to
  that range.

The other options are explained in [Method](#method).

## Method

![Indicator Delta Scaling workflow](docs/ids_workflow.png)

The workflow is summarized below. Some indicators also need their own
**indicator-specific adjustments**, shown in the bottom row of the figure and in the
last column of the table.

| Step | What happens | Indicator-specific adjustments |
|------|--------------|----------------------------|
| **0. Input variables** | Observational reference data (`reference_data`), plus raw model data covering both the historical and future periods (`model_data`). | Single variable or a list/tuple of variables |
| **1. Compute indicator** | The indicator function runs on each period, resampled at `freq`. By default the result is averaged over time. This gives `IND_ref` (observations, historical period), `IND_hist` (model, historical period) and `IND_fut` (model, each future period). | **Threshold adjustment** (`correct_threshold=True`) |
| **2. Compute delta** | The climate change signal from the model: additive, `DELTA = IND_fut − IND_hist`, or multiplicative, `DELTA = IND_fut / IND_hist`. | **Delta type** (`delta_mode='+'` or `'*'`); cap of the multiplicative factor (`delta_factor_limit`) |
| **3. Scale observations** | Additive scaling, `IND_fut,adj = IND_ref + DELTA`, or multiplicative scaling, `IND_fut,adj = IND_ref × DELTA`. | |
| **4. Post-scaling adjustments** | Only for the indicators that need them, applied to the adjusted indicator. | **Return levels**: extreme value fit on rank-wise scaled extremes (`indicators.get_return_levels`); **physical bounds** (`bounds=(lower, upper)`) |
| **5. Final output** | The historical reference `IND_ref` and the adjusted future indicator `IND_fut,adj` for each future period. | |

As a rule, use additive deltas (`'+'`) for unbounded quantities such as
temperature, FWI or day counts. Use multiplicative deltas (`'*'`) for positive,
ratio-like quantities such as precipitation amounts or wind power density.

### Post-scaling adjustments

Two adjustments can follow the delta scaling:

* **Return levels.** Scaling return levels directly, with one delta per return
  period, can give non-monotonic adjusted return levels. This happens when models
  project larger deltas for short return periods than for long ones, combined with
  a rather flat observed return level curve. `indicators.get_return_levels`
  follows its own IDS procedure (defined in `xids.procedures`), similar to Willems
  and Vrac (2011): (1) extract
  the annual extremes of the observations and of the historical and future model
  runs, (2) rank them, (3) compute rank-specific deltas on the model, (4) apply
  them to the ranked observed extremes, and (5) fit the extreme value distribution
  to the scaled series. The result is always monotonic. Rank-wise deltas need
  historical and future periods with the same number of years; otherwise
  `compute_indicator` raises an error.
* **Physical bounds.** With `bounds=(lower, upper)`, the adjusted indicator is
  clipped to a physical range, for example `(0, 360)` for a number of days per year
  in a 360-day calendar. Use `None` for an open side.

When an adjustment applies, the returned delta is recomputed from the final
indicators, so it matches the returned values.

## Functionality

### `IndicatorDeltaScaling`

```python
from xids import IndicatorDeltaScaling

ids = IndicatorDeltaScaling(
    hist_period=['1951', '1970'],                        # reference / historical period
    fut_period=[['1971', '1990'], ['1991', '2010']],     # one or several future periods
)
```

#### `ids.compute_indicator(indicator_func, reference_data, model_data, *args, **kwargs)`

Runs the full IDS workflow and returns four `xarray.DataArray`s:

| Output | Description |
|--------|-------------|
| `ind_ref` | Indicator from the observational reference over `hist_period`. |
| `ind_hist` | The same reference indicator, broadcast to the model dimensions (for example `realization`). |
| `ind_fut` | Bias-adjusted future indicator, with a `period` dimension that has one entry per future period. |
| `delta` | Model climate change signal for each future period. For multiplicative mode it is expressed in % by default. |

Main arguments:

| Argument | Default | Description |
|----------|---------|-------------|
| `indicator_func` | — | Any callable that accepts the input variable(s) positionally plus a `freq` keyword, for example `xclim.indices.tx_max` or `xids.indicators.get_dtrx`. |
| `reference_data` / `model_data` | — | A `DataArray`, or a list/tuple of `DataArray`s for multi-variable indicators, passed to `indicator_func` in that order. Both need a `time` dimension. `model_data` must cover the historical and future periods. |
| `delta_mode` | `'+'` | `'+'` for additive, `'*'` for multiplicative delta scaling. |
| `freq` | `'YS'` | Resampling frequency passed to the indicator function. |
| `aggregation` | `'mean'` | `'mean'` averages the indicator over time within each period. Use `None` when the indicator already returns one value per period. |
| `correct_threshold` | `False` | Adjusts the model threshold to the quantile that the threshold has in the reference data. This matters for threshold indicators such as TX30 or CDD. |
| `delta_factor_limit` | `None` | Upper limit on the multiplicative delta factor. It prevents unrealistic values where the historical indicator is close to zero. |
| `bounds` | `None` | `(lower, upper)` physical bounds of the adjusted indicator, for example `(0, 360)` for a number of days. Use `None` for an open side. |
| `delta_factor_percentage` | `True` | Report multiplicative deltas as % change instead of a factor. |
| `short_name`, `long_name`, `units` | `None` | Metadata attached to the outputs. |
| `compute` | `True` | Load the results into memory. Set it to `False` to keep dask arrays lazy. |
| `**kwargs` | | Passed to `indicator_func`, for example `thresh='30 degC'` or `quantile=0.9`. |

### `xids.indicators`

Ready-to-use indicator functions not available (or not in this form) in `xclim`:

| Function | Indicator |
|----------|-----------|
| `get_windpowerdensity(sfcWind)` | Wind power density, ½·ρ·v³ |
| `get_percentile_value(data, quantile)` | Percentile of a variable within each resampling period, for example FWI 90th percentile |
| `get_drought_sev(spi, threshold)` | Drought severity: sum of SPI below the threshold |
| `get_drought_dur(spi, threshold)` | Drought duration: number of time steps with SPI below the threshold |
| `get_dtrx(tasmax, tasmin)` | Maximum daily temperature range |
| `get_cooldd(tasmin, tas, tasmax, thresh)` | Cooling degree days (Spinoni et al., 2018) |
| `get_return_levels(data, t, dist, method, mode)` | Return levels for the return periods `t` from an extreme value fit to the annual extremes (by default GEV fitted with L-moments). Under IDS it uses the rank-wise procedure described above. |

### `xids.procedures`

IDS procedures for the few indicators that cannot be delta-scaled directly. The table
`IDS_PROCEDURES` lists them; any indicator not listed follows the standard workflow.
For each listed indicator it gives:

| Key | Description |
|-----|-------------|
| `'scaled_quantity'` | Function whose output is delta-scaled in place of the indicator (for return levels: `rank_extremes`, the ranked annual extremes). |
| `'after_scaling'` | Post-scaling adjustment that turns the scaled quantity into the final indicator (for return levels: `fit_return_levels`, the extreme value fit). |

### `xids.utils`

Helper functions used by the core class: `slice_data`, `unchunk_time`,
`correct_threshold`, `get_quantile_of_value`, `apply_delta_scaling`, `get_delta`
and `apply_bounds`.

### Adding indicators

* **Most indicators** need nothing special: pass any function with the input
  variable(s) as positional arguments and a `freq` keyword to `compute_indicator`,
  for example an `xclim` index or your own function. Generally useful ones can be
  added to `xids/indicators.py`.
* **Indicators that the methodology treats differently** (like return levels for
  several return periods) also need an entry in `IDS_PROCEDURES`. Write the
  building blocks in `xids/procedures.py` and add the entry there. From your own
  code, without changing the package:

  ```python
  from xids import procedures

  procedures.IDS_PROCEDURES[my_indicator] = {
      'scaled_quantity': my_scaled_quantity,   # delta-scaled in place of the indicator
      'after_scaling': my_final_step,          # applied to the reference and the adjusted future
  }
  ```

## Installation

Clone the repository first:

```bash
git clone <repo-url> xids && cd xids
```

### With conda (recommended)

[`environment.yml`](environment.yml) installs `xids` together with everything the
tutorial notebook needs (`xclim`, `jupyter`, `matplotlib`, …):

```bash
conda env create -f environment.yml   # create the "xids" environment (only once)
conda activate xids                    # activate it (in every new terminal)
jupyter lab                            # open notebooks/demonstration_different_indicators.ipynb
```

`xids` is installed in editable mode, so changes to the code in `src/` are picked up
without reinstalling. If `environment.yml` changes (for example after a `git pull`),
update the environment with `conda env update -f environment.yml`. `mamba` works with
the same commands.

### With pip

Inside an existing environment:

```bash
pip install -e .                # core: xarray, dask, zarr, numpy
pip install -e ".[indicators]"  # also xclim and lmoments3, needed for xids.indicators
```

### With pixi (development)

[pixi](https://pixi.sh) installs the exact package versions recorded in `pixi.lock`,
the environment used to develop and test the package:

```bash
pixi install          # create the environment
pixi shell            # activate it (or use direnv with the provided .envrc)
```

## Examples

These examples come from
[`notebooks/demonstration_different_indicators.ipynb`](notebooks/demonstration_different_indicators.ipynb).
They use ERA5 as the observational reference and a CMIP6 ensemble of 6 models
as the model. The notebook covers more indicators: DTRx, RX1day,
RX1day return levels, CDD, PRCPTOT, CoolDD, WPD and SPI12
spells/severity.

The notebook reads its input from `data/` (not included in the repository): for
each variable (`tas`, `tasmax`, `tasmin`, `pr`, `wind`, `hurs`),
`{var}_ref.zarr` (ERA5, 1951–1970), `{var}_hist.zarr` (raw CMIP6, 1951–1970) and
`{var}_fut.zarr` (raw CMIP6, 1971–2010). To use your own data, provide files with
the same layout or change the paths in the notebook.

> **Note:** the "future" period (1971–2010) is a *pseudo-future*: an observed period
> treated as future, as in the evaluation set-up of the IDS paper, so the adjusted
> indicators can be checked against observations. The method is applied the same
> way to real future scenarios.

### TXx (annual maximum of daily maximum temperature)

```python
import xarray as xr
import xclim
from xids import IndicatorDeltaScaling

# --- 0. Input variables --------------------------------------------------
# Observational reference (ERA5) for the historical period, dims: (time, lat, lon)
tasmax_ref = xr.open_zarr('data/tasmax_ref.zarr')['tasmax']

# Raw model data (CMIP6), historical + future joined along time,
# dims: (time, lat, lon, realization)
tasmax_model = xr.concat(
    [xr.open_zarr('data/tasmax_hist.zarr')['tasmax'],
     xr.open_zarr('data/tasmax_fut.zarr')['tasmax']],
    dim='time',
)

# --- Configure periods ---------------------------------------------------
ids = IndicatorDeltaScaling(
    hist_period=['1951', '1970'],
    fut_period=[['1971', '1990'], ['1991', '2010']],
)

# --- Steps 1-4: indicator, delta, scaling, output ------------------------
txx_ref, txx_hist, txx_fut, txx_delta = ids.compute_indicator(
    indicator_func=xclim.indices.tx_max,   # any xclim index / custom function
    reference_data=tasmax_ref,
    model_data=tasmax_model,
    freq='YS',                             # annual TXx, then averaged per period
    delta_mode='+',                        # additive change for temperature
    compute=True,
    short_name='txx',
    long_name='Maximum daily maximum temperature',
    units='ºC',
)
```

Inspect the results:

```python
txx_ref.plot()                                    # observed TXx climatology (1951-1970)
txx_delta.plot(col='realization', row='period')   # model change signal per member & period
txx_fut.plot(col='realization', row='period')     # bias-adjusted future TXx = txx_ref + delta
```

`txx_fut` has dimensions `(period, realization, lat, lon)`. Its spatial pattern
comes from the observations and its change signal from each ensemble member.

### FWI90p: IDS on a derived variable

FWI90p is the annual 90th percentile of the daily Canadian Fire Weather Index (FWI).
The FWI is not a model output: it is first computed day by day from `tas`, `pr`,
`wind` and `hurs`, separately for the observations and for the model. IDS is then
applied to its annual 90th percentile (`xids.indicators.get_percentile_value`). FWI
has no natural zero for ratios, so the delta is additive.

```python
import xarray as xr
import xclim
from xids import IndicatorDeltaScaling, indicators

def load_inputs(variable):
    ref = xr.open_zarr(f'data/{variable}_ref.zarr')[variable]
    model = xr.concat([xr.open_zarr(f'data/{variable}_hist.zarr')[variable],
                       xr.open_zarr(f'data/{variable}_fut.zarr')[variable]], dim='time')
    return ref, model.chunk({'time': -1})   # FWI needs the whole time series in one chunk

tas_ref, tas_model = load_inputs('tas')
pr_ref, pr_model = load_inputs('pr')
wind_ref, wind_model = load_inputs('wind')
hurs_ref, hurs_model = load_inputs('hurs')

# Daily FWI from the observations and from the raw model (the FWI is the last output)
fwi_ref = xclim.indices.fire.cffwis_indices(tas_ref, pr_ref, wind_ref, hurs_ref, lat=tas_ref.lat)[-1]
fwi_model = xclim.indices.fire.cffwis_indices(tas_model, pr_model, wind_model, hurs_model, lat=tas_model.lat)[-1]

ids = IndicatorDeltaScaling(hist_period=['1951', '1970'],
                            fut_period=[['1971', '1990'], ['1991', '2010']])

fwi90p_ref, fwi90p_hist, fwi90p_fut, fwi90p_delta = ids.compute_indicator(
    indicator_func=indicators.get_percentile_value,
    reference_data=fwi_ref,
    model_data=fwi_model,
    quantile=0.9,             # passed on to get_percentile_value
    freq='YS',
    delta_mode='+',
    short_name='FWI90p',
    long_name='Annual 90th percentile of the Fire Weather Index',
)

fwi90p_ref.squeeze().plot()                       # observed FWI90p (1951-1970)
fwi90p_fut.plot(col='realization', row='period')  # bias-adjusted FWI90p per model and future period
```

### Other variations shown in the notebook

```python
# Multi-variable indicator: pass lists in the order the function expects
ids.compute_indicator(indicators.get_dtrx,
                      reference_data=[tasmax_ref, tasmin_ref],
                      model_data=[tasmax_model, tasmin_model], delta_mode='+')

# Multiplicative delta for precipitation, reported as % change
ids.compute_indicator(xclim.indices.max_1day_precipitation_amount,
                      reference_data=pr_ref, model_data=pr_model,
                      delta_mode='*', delta_factor_percentage=True)

# Return level for a single return period: xclim function, one value per period (no time averaging).
# GEV fitted with L-moments (method='PWM'), robust for short samples and fast
from lmoments3.distr import gev
ids.compute_indicator(xclim.indices.stats.frequency_analysis,
                      reference_data=pr_ref, model_data=pr_model,
                      mode='max', t=20, dist=gev, method='PWM',
                      aggregation=None, delta_mode='*')

# Return levels for several return periods: use get_return_levels, which keeps them monotonic
# (frequency_analysis with several return periods does not guarantee monotonic return levels)
ids.compute_indicator(indicators.get_return_levels,
                      reference_data=pr_ref, model_data=pr_model,
                      t=[2, 5, 10, 20, 50, 100], mode='max', dist=gev, method='PWM',
                      delta_mode='*')

# Cap unrealistic multiplicative factors
ids.compute_indicator(indicators.get_windpowerdensity,
                      reference_data=wind_ref, model_data=wind_model,
                      delta_mode='*', delta_factor_limit=5)

# Several thresholds, one per input variable, each corrected to the model climate (CoolDD)
ids.compute_indicator(indicators.get_cooldd,
                      reference_data=[tasmin_ref, tas_ref, tasmax_ref],
                      model_data=[tasmin_model, tas_model, tasmax_model],
                      thresh=[22.5, 22.5, 22.5], correct_threshold=True,
                      delta_mode='+', bounds=(0, None))
```

## Authors

- Suso Peña ([@susopeiz](mailto:susopeiz@gmail.com))
- Sascha Hofmann ([@saschahofmann](mailto:sascha.kelevra@gmail.com))
