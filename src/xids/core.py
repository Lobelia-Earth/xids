

import numpy as np
import xarray as xr
import pandas as pd
from datetime import datetime, timedelta
from dask.diagnostics.progress import ProgressBar
from typing import Callable, Union, List, Tuple, Dict, Any
import inspect
import sys
from xids import utils


class IndicatorDeltaScaling:
    def __init__(
        self,
        hist_period: Union[List[str], Tuple[str, str]],
        fut_period: Union[List[List[str]], List[Tuple[str, str]]]
    ):
        self.hist_period = hist_period
        self.fut_period = [fut_period] if isinstance(fut_period[0], str) else fut_period



    def _eval_indicator(
        self,
        func: Callable,
        data: Union[xr.DataArray, List[xr.DataArray], Tuple[xr.DataArray]],
        *args: tuple,
        freq: str = 'YS',
        aggregation: str = 'mean',
        dim_aggr: str = 'time',
        **kwargs: dict,
    ) -> xr.DataArray:

        # 1. Single DataArray -> pass as 1st positional argument
        if isinstance(data, xr.DataArray):
            result = func(data, *args, freq = freq, **kwargs)
        # 2. List or Tuple -> unpack positionally (*sliced_data)
        elif isinstance(data, (list, tuple)):
            result = func(*data, *args,freq = freq, **kwargs)
        else:
            raise ValueError("Unsupported input data format.")

        if aggregation == 'mean':
            return result.mean(dim_aggr)
        elif aggregation is None:
            return result
        else:
            raise ValueError("aggregation must be 'mean' or None.")

    def _add_attributes(self, data: xr.DataArray, short_name: str = None, long_name: str = None, units: str = None, delta_mode: str = None, delta_factor_percentage: bool = True) -> xr.DataArray:
        """Adds attributes to a DataArray."""
        if delta_mode == '+':
            delta_extra = 'Absolute change in '
        elif delta_mode == '*':
            delta_extra = 'Relative change in '
            if delta_factor_percentage:
                units = '%'
            else:
                units = '1'  # Dimensionless for relative change
        else:
            delta_extra = ''
        if short_name:
            data.name = f'{delta_extra} {short_name}'
        if long_name:
            data.attrs['long_name'] = f'{delta_extra} {long_name}'
        if units:
            data.attrs['units'] = units
        return data
    

    @staticmethod
    def _get_procedure(indicator_func: Callable) -> dict:
        """Specific IDS procedure of an indicator (xids.procedures.IDS_PROCEDURES), or {} for the
        standard workflow."""
        # The procedures belong to xids.indicators (which needs xclim): if it has not been imported,
        # the indicator cannot have a specific procedure. This keeps xclim optional for the core.
        if 'xids.indicators' not in sys.modules:
            return {}
        from xids import procedures
        return procedures.IDS_PROCEDURES.get(indicator_func, {})

    @staticmethod
    def _select_kwargs(func: Callable, kwargs: dict) -> dict:
        """Keep only the keyword arguments accepted by func."""
        params = inspect.signature(func).parameters
        if any(p.kind == p.VAR_KEYWORD for p in params.values()):
            return kwargs
        return {k: v for k, v in kwargs.items() if k in params}

    def _check_matching_sizes(self, ind_ref: xr.DataArray, ind_hist0: xr.DataArray, ind_fut0: xr.DataArray,
                              fut_period: List[str]) -> None:
        """Deltas are computed element-wise: reference, historical and future indicators must have the same
        size along every dimension of the reference indicator (xarray would otherwise silently drop values)."""
        for dim in ind_ref.dims:
            sizes = {'reference': ind_ref.sizes[dim], 'model historical': ind_hist0.sizes.get(dim),
                     'model future': ind_fut0.sizes.get(dim)}
            if len(set(sizes.values())) > 1:
                raise ValueError(
                    f"The indicator dimension '{dim}' has different sizes {sizes} for the historical period "
                    f"{'-'.join(self.hist_period)} and the future period {'-'.join(fut_period)}. Indicators that "
                    f"keep one value per year, such as the ranked annual extremes used for return levels "
                    f"(indicators.get_return_levels), require historical and future periods with the same "
                    f"number of years."
                )

    def compute_indicator(
        self,
        indicator_func: Callable,
        reference_data: Union[xr.DataArray, List[xr.DataArray], Tuple[xr.DataArray]],
        model_data: Union[xr.DataArray, List[xr.DataArray], Tuple[xr.DataArray]],
        *args,
        delta_mode: str = '+',
        freq: str = 'YS',
        correct_threshold: bool = False,
        aggregation: str = 'mean',
        bounds: Tuple[float, float] = None,
        short_name: str = None,
        long_name: str = None,
        units: str = None,
        compute: bool = True,
        delta_factor_limit: float = None,
        delta_factor_percentage: bool = True,
        **kwargs
    ) -> Tuple[xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray]:
        """Computes bias-corrected indicators supporting positional tuple/list input variables.

        Workflow:
          1. Indicator for the reference (historical period) and the model (historical and future periods).
          2. Model delta (future vs historical).
          3. Delta scaling of the reference indicator.
          4. Post-scaling adjustments, only for the indicators that need them:
             a) Indicators with a specific IDS procedure, listed in xids.procedures.IDS_PROCEDURES.
                E.g. return levels (indicators.get_return_levels): steps 1-3 are applied to the ranked
                extremes ('scaled_quantity') and the extreme value fit ('after_scaling') follows,
                which keeps return levels monotonic across return periods.
             b) Physical bounds: if `bounds=(lower, upper)` is given, the adjusted indicator is clipped
                to them (e.g. (0, 360) for a number of days per year in a 360-day calendar).
             When any adjustment applies, the returned delta is recomputed from the final indicators.
        """

        # Indicators with a specific IDS procedure (see xids.procedures.IDS_PROCEDURES), e.g. return levels:
        # the procedure defines what is delta-scaled and the adjustment that follows scaling
        procedure = self._get_procedure(indicator_func)
        scaled_func = procedure.get('scaled_quantity', indicator_func)
        after_scaling = procedure.get('after_scaling')
        if after_scaling is not None:
            if correct_threshold:
                raise ValueError("correct_threshold is not supported for return-level indicators.")
            aggregation = None  # the scaled quantity is a series of ranked extremes: no time averaging
            kwargs_after = self._select_kwargs(after_scaling, kwargs)
            kwargs = self._select_kwargs(scaled_func, kwargs)

        # Ensure data has the time dimension unchunked
        model_data = utils.unchunk_time(model_data)
        reference_data = utils.unchunk_time(reference_data)

        with ProgressBar():
            # Slice the input data into the historical and future periods
            ref_hist = utils.slice_data(reference_data, self.hist_period)
            model_hist = utils.slice_data(model_data, self.hist_period)
            model_fut = [utils.slice_data(model_data, f_pi) for f_pi in self.fut_period]

            if correct_threshold:
                thresh = kwargs.get('thresh')
                if thresh is None:
                    raise ValueError("correct_threshold=True requires a 'thresh' keyword argument.")
                if isinstance(thresh, list):
                    # One threshold per input variable, matched by position
                    if not isinstance(model_hist, (list, tuple)) or len(thresh) != len(model_hist):
                        raise ValueError("A list of thresholds requires a list of input variables of the same length.")
                    thresh_corrected = [
                        utils.correct_threshold(m, r, thresh=thi, delta_mode=delta_mode)
                        for m, r, thi in zip(model_hist, ref_hist, thresh)
                    ]
                else:
                    thresh_corrected = utils.correct_threshold(model_hist, ref_hist, thresh=thresh, delta_mode=delta_mode)
                # Keep the rest of the kwargs, only replace the threshold
                kwargs_model = {**kwargs, 'thresh': thresh_corrected}
            else:
                kwargs_model = kwargs
            kwargs_ref = kwargs
            
            # 1. Historical computations
            ind_ref = self._eval_indicator(
                scaled_func, ref_hist, *args, freq=freq, aggregation=aggregation, **kwargs_ref,
            )
            ind_hist0 = self._eval_indicator(
                scaled_func, model_hist, *args, freq=freq, aggregation=aggregation, **kwargs_model,
            )
            ind_hist = ind_ref.broadcast_like(ind_hist0)

            if compute:
                ind_ref = ind_ref.compute()
                ind_hist0 = ind_hist0.compute()
                ind_hist = ind_hist.compute()

            # 4a. Return levels: extreme value fit of the (unscaled) ranked reference extremes
            ind_ref_final = after_scaling(ind_ref, **kwargs_after) if after_scaling is not None else ind_ref

            # 2-3. Future delta-scaling computations
            fut_list = []
            delta_list = []
            for f_pi, model_fut_i in zip(self.fut_period, model_fut):
                ind_fut0 = self._eval_indicator(
                    scaled_func, model_fut_i, *args, **kwargs_model, freq=freq, aggregation=aggregation
                )
                if compute:
                    ind_fut0 = ind_fut0.compute()

                self._check_matching_sizes(ind_ref, ind_hist0, ind_fut0, f_pi)
                ind_fut, delta = utils.apply_delta_scaling(ind_hist, ind_hist0, ind_fut0, delta_mode=delta_mode, delta_factor_limit=delta_factor_limit, delta_factor_percentage=delta_factor_percentage, compute=compute)

                # 4. Post-scaling adjustments
                if after_scaling is not None:  # 4a. Return levels: extreme value fit on the scaled ranked extremes
                    ind_fut = after_scaling(ind_fut, **kwargs_after)
                if bounds is not None:         # 4b. Physical bounds
                    if compute:
                        ind_fut = ind_fut.compute()
                    ind_fut = utils.apply_bounds(ind_fut, bounds, compute=compute)
                if after_scaling is not None or bounds is not None:
                    delta = utils.get_delta(ind_ref_final, ind_fut, delta_mode=delta_mode, delta_factor_percentage=delta_factor_percentage)

                f_pi_str = f"{f_pi[0]}-{f_pi[1]}"
                
                ind_fut = ind_fut.assign_coords(period=f_pi_str).expand_dims('period')
                fut_list.append(ind_fut)

                delta_fut = delta.assign_coords(period=f_pi_str).expand_dims('period')
                delta_list.append(delta_fut)

            ind_fut_combined = xr.concat(fut_list, dim='period') if len(fut_list) > 1 else fut_list[0]
            delta_combined = xr.concat(delta_list, dim='period') if len(delta_list) > 1 else delta_list[0]

            if after_scaling is not None:
                # Return the final (fitted) reference indicator, broadcast to the model dimensions
                ind_ref = ind_ref_final
                ind_hist = ind_ref.broadcast_like(ind_fut_combined.isel(period=0, drop=True))

            # Add period coordinate to historical indicators
            h_pi_str = f"{self.hist_period[0]}-{self.hist_period[1]}"
            ind_ref = ind_ref.assign_coords(period=h_pi_str).expand_dims('period')
            ind_hist = ind_hist.assign_coords(period=h_pi_str).expand_dims('period')

            if compute:
                ind_ref = ind_ref.compute()
                ind_hist = ind_hist.compute()
                delta_combined = delta_combined.compute()
                ind_fut_combined = ind_fut_combined.compute()

            if (short_name is not None) | (long_name is not None) | (units is not None):
                ind_ref = self._add_attributes(ind_ref, short_name=short_name, long_name=long_name, units=units)
                ind_hist = self._add_attributes(ind_hist, short_name=short_name, long_name=long_name, units=units)
                ind_fut_combined = self._add_attributes(ind_fut_combined, short_name=short_name, long_name=long_name, units=units)
                delta_combined = self._add_attributes(delta_combined, short_name=short_name, long_name=long_name, units=units, delta_mode = delta_mode, delta_factor_percentage = delta_factor_percentage)

            return ind_ref, ind_hist, ind_fut_combined, delta_combined