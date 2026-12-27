"""Parse and validate the compact MoveApps settings."""

from dataclasses import dataclass, fields
import math

from kernelcma import KernelBuilder


@dataclass(frozen=True)
class Settings:
    state_col: str = "state"
    kernel_mode: str = "both"
    time_factor: float = 1.0
    dt_tolerance: float = 0.1
    resolution: int = 201
    mass_percentile: float = 0.99
    n_components: int = 3
    covariance_type: str = "tied"
    reg_covar: float = 2.0
    min_steps: int = 3
    random_state: int = 22

    @classmethod
    def from_config(cls, config):
        defaults = cls()
        values = {field.name: config.get(field.name, getattr(defaults, field.name)) for field in fields(cls)}
        if not isinstance(values["state_col"], str) or not values["state_col"].strip():
            raise ValueError("state_col must name the annotation column (default: 'state').")
        if values["kernel_mode"] not in ("heading_independent", "correlated", "both"):
            raise ValueError("kernel_mode must be 'heading_independent', 'correlated', or 'both'.")
        if values["covariance_type"] not in ("tied", "full", "diag", "spherical"):
            raise ValueError("covariance_type must be 'tied', 'full', 'diag', or 'spherical'.")
        for name in ("time_factor", "dt_tolerance", "mass_percentile", "reg_covar"):
            values[name] = _number(name, values[name])
        for name in ("resolution", "n_components", "min_steps", "random_state"):
            number = _number(name, values[name])
            if not number.is_integer():
                raise ValueError(f"{name} must be an integer.")
            values[name] = int(number)
        if values["time_factor"] < 1:
            raise ValueError("time_factor must be >= 1 (model timestep = native interval / factor).")
        if values["dt_tolerance"] < 0:
            raise ValueError("dt_tolerance must be non-negative.")
        if values["resolution"] < 3 or values["resolution"] % 2 != 1:
            raise ValueError("resolution must be an odd integer >= 3.")
        if not 0 < values["mass_percentile"] < 1:
            raise ValueError("mass_percentile must be strictly between 0 and 1.")
        if values["n_components"] < 1 or values["min_steps"] < 3:
            raise ValueError("n_components must be >= 1 and min_steps must be >= 3.")
        if values["reg_covar"] <= 0 or values["random_state"] < 0:
            raise ValueError("reg_covar must be positive and random_state must be non-negative.")
        return cls(**values)

    @property
    def modes(self):
        return ("correlated", "heading_independent") if self.kernel_mode == "both" else (self.kernel_mode,)

    def kernel_config(self, mode):
        builder = KernelBuilder()
        if mode == "correlated":
            builder.correlated()
        else:
            # 'brownian' is the backend's historical name for this fit path.
            builder.brownian(time_factor=self.time_factor)
        return (
            builder.sampling(dt_tolerance=self.dt_tolerance)
            .grid(resolution=self.resolution, mass_percentile=self.mass_percentile)
            .sum_of_gaussians(
                components=self.n_components, covariance_type=self.covariance_type,
                reg_covar=self.reg_covar, min_steps=self.min_steps, random_state=self.random_state,
            ).build()
        )


def _number(name, value):
    try:
        if isinstance(value, bool):
            raise ValueError
        number = float(value)
        if not math.isfinite(number):
            raise ValueError
        return number
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number.") from exc
