"""MoveApps adapter for state-dependent transition kernels from kernelcma."""

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from geopandas import GeoDataFrame
from movingpandas import TrajectoryCollection
from kernelcma import StateKernelFactory
from kernelcma.factory import pure_brw_grouped, pure_cor_grouped

from app.artifacts import artifact_path, export_kernels
from app.settings import Settings
from sdk.moveapps_spec import hook_impl


class App:
    def __init__(self, moveapps_io):
        self.moveapps_io = moveapps_io

    @hook_impl
    def execute(self, data: TrajectoryCollection, config: dict) -> TrajectoryCollection:
        settings = Settings.from_config(config)
        points = _prepare_points(data, settings.state_col)
        factory = StateKernelFactory(points, id_col="trajectory_id", time_col="timestamp")
        trajectories, native_dt_minutes, state_values = factory.build_trajectories()
        if not state_values:
            raise ValueError("No annotated states found. Missing and negative state values are unmodelled.")
        native_dt_s = float(native_dt_minutes) * 60.0
        if not np.isfinite(native_dt_s) or native_dt_s <= 0:
            raise ValueError("Could not infer a positive sampling interval; kernelcma requires minute-scale fixes.")

        kernels_by_mode = {}
        for mode in settings.modes:
            kernel_config = settings.kernel_config(mode)
            options = kernel_config.factory_kwargs(native_dt_s)
            dt_model_s = options["dt_model_s"]
            fit = pure_cor_grouped if mode == "correlated" else pure_brw_grouped
            logging.info("Fitting %s kernels for %d states at dt=%g s", mode, len(state_values), dt_model_s)
            # The public factory fits both modes with one model time. The separate
            # fit functions let the heading-independent time factor apply alone.
            existing_figures = set(plt.get_fignums())
            try:
                infos = fit(
                    native_dt_minutes, animal_trajectories=trajectories,
                    state_values=state_values, **options,
                )
                for number in sorted(set(plt.get_fignums()) - existing_figures):
                    figure = plt.figure(number)
                    figure.suptitle(f"{mode.replace('_', ' ')} state kernels | dt={dt_model_s:g} s")
                    figure.savefig(
                        artifact_path(self.moveapps_io, f"{mode}_overview.png"),
                        dpi=150, bbox_inches="tight",
                    )
                kernels_by_mode[mode] = (infos, dt_model_s, kernel_config.to_dict())
            finally:
                for number in set(plt.get_fignums()) - existing_figures:
                    plt.close(number)

        export_kernels(
            self.moveapps_io, state_values, kernels_by_mode,
            state_col=settings.state_col, native_dt_s=native_dt_s,
        )
        return data


def _prepare_points(data, state_col):
    if not isinstance(data, TrajectoryCollection) or not data.trajectories:
        raise ValueError("Input must be a non-empty MovingPandas TrajectoryCollection.")
    for trajectory in data.trajectories:
        if state_col not in trajectory.df.columns:
            raise ValueError(f"Missing annotation column {state_col!r} in trajectory {trajectory.id!r}.")
    points = data.to_point_gdf()
    if points.empty:
        raise ValueError("The trajectory collection contains no points.")
    if not isinstance(points.index, pd.DatetimeIndex) or points.index.hasnans:
        raise ValueError("Trajectory timestamps must be a valid DatetimeIndex.")
    if points.geometry.isna().any() or points.geometry.is_empty.any():
        raise ValueError("Trajectory locations must be non-empty points.")
    # Use the collection's authoritative timestamps, even if a separate timestamp
    # column exists. A fresh frame avoids index/column name ambiguity and keeps
    # user-selected annotation names from colliding with factory column names.
    prepared = GeoDataFrame(
        {
            "trajectory_id": points[data.get_traj_id_col()],
            "timestamp": points.index,
            # kernelcma drops missing states. Keep those fixes as unmodelled so
            # dropping a row cannot introduce a displacement across a missing fix.
            "state": points[state_col].astype(object).where(points[state_col].notna(), -1),
        },
        geometry=points.geometry, crs=points.crs,
    )
    if {"utm_x", "utm_y"}.issubset(points.columns):
        for column in ("utm_x", "utm_y", "utm_crs"):
            if column in points:
                prepared[column] = points[column]
    return prepared.reset_index(drop=True)
