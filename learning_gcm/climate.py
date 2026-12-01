"""One coupled atmosphere/land/ice/ocean model, with an explicit clock and restart."""

from dataclasses import dataclass, fields
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .physics import column_physics
from .primitive import PrimitiveCore
from .solar import ModelClock, insolation
from .surface import SurfaceState, initialize_surface, step_surface, surface_temperature


@dataclass
class ClimateState:
    atmosphere: np.ndarray
    previous: np.ndarray | None
    surface: SurfaceState
    steps: int = 0
    experiment: dict | None = None


class ClimateModel:
    def __init__(self, truncation=5, levels=3, dt=1800, start="2000-01-01",
                 co2=280.0, calendar="gregorian", daily_mean=False,
                 scheme="split", land_fraction=None, sea_surface_temperature=None,
                 surface_geopotential=0.0):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive")
        if scheme not in {"split", "leapfrog"}:
            raise ValueError("scheme must be split or leapfrog")
        self.core = PrimitiveCore(truncation=truncation, levels=levels,
                                  surface_geopotential=surface_geopotential)
        self.grid = self.core.grid
        self.dt = float(dt)
        self.clock = ModelClock(start, calendar)
        self.scheme = scheme
        self.land_fraction = land_fraction
        self.sea_surface_temperature = sea_surface_temperature
        self.daily_mean = bool(daily_mean)
        self.co2 = float(co2)
        if not np.isfinite(self.co2) or self.co2 <= 0:
            raise ValueError("CO2 must be positive, in ppm")

    def initial(self):
        land = None
        if self.land_fraction is not None:
            fraction = np.asarray(self.land_fraction)
            if (fraction.shape != self.core.grid_shape or not np.isfinite(fraction).all()
                    or fraction.min() < 0 or fraction.max() > 1):
                raise ValueError("land fraction must be in [0,1] on the model grid")
            land = fraction >= 0.5
        surface = initialize_surface(self.grid, land_mask=land,
                                     sea_surface_temperature=self.sea_surface_temperature)
        sigma = self.core.sigma[:, None, None]
        skin = surface_temperature(surface)
        temperature = 215 + (skin - 215) * sigma**0.78
        humidity = 0.011 * sigma**3 * (0.3 + 0.7*np.cos(self.grid.latitude[:, None])**2)
        ps = 100000 * np.exp(-self.core.surface_geopotential / (287 * skin))
        atmosphere = self.core.from_fields(0, 0, temperature, humidity, ps)
        return ClimateState(atmosphere, None, surface)

    def _column(self, atmosphere, surface, solar, ppm):
        f = self.core.fields(atmosphere)
        return column_physics(f["temperature"], f["humidity"], f["u"], f["v"],
                              f["surface_pressure"], self.core.interfaces, surface, solar, ppm, self.dt)

    def advance(self, state, *, co2=None, grid_precipitation=False):
        """Advance one step; optionally expose the interval's surface rain flux on the grid."""
        ppm = self.co2 if co2 is None else float(co2)
        mid = self.clock.date((state.steps + 0.5) * self.dt)
        solar = insolation(self.grid.latitude, self.grid.longitude, mid, daily_mean=self.daily_mean)
        history = state.previous if self.scheme == "leapfrog" else None
        dry, filtered = self.core.step(state.atmosphere, history, self.dt)
        column = self._column(dry, state.surface, solar, ppm)
        atmosphere = self.core.apply_physics(dry, self._increments(column))
        previous = None
        if self.scheme == "leapfrog":
            # Both leapfrog levels carry the same single-step water/heat input.
            # Adding a 2*dt atmospheric source would disagree with the surface budget.
            previous = self.core.add_resolved_increment(filtered, atmosphere - dry)
        surface = step_surface(self.grid, state.surface, column.fluxes, self.dt)
        new = ClimateState(atmosphere, previous, surface, state.steps + 1, state.experiment)
        if not np.isfinite(atmosphere).all() or not np.isfinite(surface_temperature(surface)).all():
            raise FloatingPointError(f"non-finite state after step {new.steps}")
        diagnostics = {
            "co2_ppm": ppm, "surface_temperature_K": self.grid.area_mean(surface_temperature(surface)),
            "toa_net_W_m2": self.grid.area_mean(column.fluxes.toa_net),
            "precipitation_mm_day": 86400 * self.grid.area_mean(column.fluxes.precipitation),
            "evaporation_mm_day": 86400 * self.grid.area_mean(column.fluxes.evaporation),
        }
        if grid_precipitation:
            diagnostics["precipitation_kg_m2_s"] = column.fluxes.precipitation
        return new, diagnostics

    @staticmethod
    def _increments(column):
        return dict(u=column.east_wind, v=column.north_wind,
                    temperature=column.temperature, humidity=column.humidity)

    def parameters(self):
        return dict(truncation=self.grid.truncation, levels=self.core.levels, dt=self.dt,
                    start=self.clock.start, calendar=self.clock.calendar, daily_mean=self.daily_mean,
                    scheme=self.scheme, co2=self.co2)

    def save(self, path, state):
        """Store all prognostic arrays, integrator history, clock and terrain."""
        meta = dict(version=1, parameters=self.parameters(), steps=state.steps,
                    has_previous=state.previous is not None, experiment=state.experiment)
        arrays = {f"surface_{field.name}": getattr(state.surface, field.name)
                  for field in fields(state.surface)}
        if state.previous is not None:
            arrays["previous"] = state.previous
        destination = Path(path)
        with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                np.savez_compressed(stream, metadata=json.dumps(meta), atmosphere=state.atmosphere,
                                    terrain=self.core.surface_geopotential, **arrays)
            except BaseException:
                stream.close()
                temporary.unlink(missing_ok=True)
                raise
        try:
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        with Path(path).open("rb") as stream, np.load(stream, allow_pickle=False) as archive:
            meta = json.loads(archive["metadata"].item())
            if meta["version"] != 1 or not isinstance(meta["steps"], int) or meta["steps"] < 0:
                raise ValueError("unsupported coupled restart metadata")
            model = cls(**meta["parameters"], surface_geopotential=archive["terrain"])
            atmosphere = archive["atmosphere"]
            previous = archive["previous"] if meta["has_previous"] else None
            for value in [atmosphere] + ([] if previous is None else [previous]):
                if value.shape != model.core.state_shape or not np.isfinite(value).all():
                    raise ValueError("invalid atmosphere in restart")
            surface = SurfaceState(**{f.name: archive["surface_" + f.name] for f in fields(SurfaceState)})
            for name, value in vars(surface).items():
                shape = model.core.grid_shape
                if name in {"ocean_temperature", "salinity", "east_current", "north_current"}:
                    shape = (3, *shape)
                if value.shape != shape or not np.isfinite(value).all():
                    raise ValueError(f"incompatible surface field {name}")
            if surface.land_mask.dtype != np.bool_:
                raise ValueError("invalid land mask")
        return model, ClimateState(atmosphere, previous, surface, meta["steps"], meta.get("experiment"))
