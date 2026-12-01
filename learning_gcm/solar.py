"""Model calendars and Keplerian top-of-atmosphere solar forcing (SI units)."""

import calendar as gregorian
from dataclasses import dataclass
from datetime import datetime, timedelta
import math

import numpy as np


@dataclass(frozen=True)
class ModelDate:
    year: int
    month: int
    day: int
    seconds_of_day: float
    day_of_year: int
    days_in_year: int

    def isoformat(self):
        hour, remainder = divmod(int(self.seconds_of_day), 3600)
        minute, second = divmod(remainder, 60)
        return f"{self.year:04}-{self.month:02}-{self.day:02}T{hour:02}:{minute:02}:{second:02}"


class ModelClock:
    """Elapsed model seconds from an explicit origin; no wall-clock dependence."""

    def __init__(self, start="2000-01-01", calendar="gregorian"):
        if calendar not in {"gregorian", "360_day"}:
            raise ValueError("calendar must be gregorian or 360_day")
        self.calendar = calendar
        # A 360-day date may include February 30.
        date_part, _, time_part = start.partition("T")
        y, m, d = map(int, date_part.split("-"))
        time = datetime.fromisoformat("2000-01-01T" + (time_part or "00:00:00"))
        if time.tzinfo is not None:
            raise ValueError("use model UTC without a time-zone suffix")
        self.start = start
        self.seconds = time.hour * 3600 + time.minute * 60 + time.second + time.microsecond / 1e6
        if calendar == "gregorian":
            self.epoch = datetime(y, m, d) + timedelta(seconds=self.seconds)
        else:
            if y < 1 or not 1 <= m <= 12 or not 1 <= d <= 30:
                raise ValueError("invalid 360_day date")
            self.serial_day = (y - 1) * 360 + (m - 1) * 30 + d - 1

    def date(self, elapsed):
        if not math.isfinite(elapsed):
            raise ValueError("model time must be finite")
        if self.calendar == "gregorian":
            dt = self.epoch + timedelta(seconds=elapsed)
            return ModelDate(dt.year, dt.month, dt.day,
                             dt.hour * 3600 + dt.minute * 60 + dt.second + dt.microsecond / 1e6,
                             dt.timetuple().tm_yday, 365 + int(gregorian.isleap(dt.year)))
        days, sec = divmod(self.seconds + elapsed, 86400)
        year, doy = divmod(self.serial_day + int(days), 360)
        month, day = divmod(doy, 30)
        return ModelDate(year + 1, month + 1, day + 1, sec, doy + 1, 360)


def orbital_geometry(date, eccentricity=0.0167, obliquity_deg=23.439,
                     perihelion_longitude_deg=282.94):
    """Solar declination (rad), distance / semi-major axis; fixed modern elements."""
    if not 0 <= eccentricity < 1:
        raise ValueError("eccentricity must be in [0,1)")
    year_phase = (date.day_of_year - 1 + date.seconds_of_day / 86400) / date.days_in_year
    mean_anomaly = 2 * np.pi * (year_phase - 2.0 / 365.2422)  # perihelion around Jan 3
    anomaly = mean_anomaly if eccentricity < 0.8 else math.pi
    for _ in range(32):
        step = (anomaly - eccentricity * math.sin(anomaly) - mean_anomaly) / (
            1 - eccentricity * math.cos(anomaly))
        anomaly -= step
        if abs(step) < 1e-13:
            break
    else:
        raise ValueError("Kepler solve did not converge")
    true_anomaly = math.atan2(math.sqrt(1 - eccentricity**2) * math.sin(anomaly),
                              math.cos(anomaly) - eccentricity)
    longitude = true_anomaly + math.radians(perihelion_longitude_deg)
    declination = math.asin(math.sin(math.radians(obliquity_deg)) * math.sin(longitude))
    return declination, 1 - eccentricity * math.cos(anomaly)


def insolation(latitude, longitude, date, *, daily_mean=False, solar_constant=1361.0):
    """TOA downwelling shortwave (W/m²) on 1-D coordinates in radians."""
    latitude = np.asarray(latitude)[:, None]
    longitude = np.asarray(longitude)[None, :]
    declination, distance = orbital_geometry(date)
    a = np.sin(latitude) * np.sin(declination)
    b = np.cos(latitude) * np.cos(declination)
    if daily_mean:
        sunset = np.arccos(np.clip(-np.tan(latitude) * np.tan(declination), -1, 1))
        cosine = (sunset * a + b * np.sin(sunset)) / np.pi + np.zeros_like(longitude)
    else:
        hour_angle = 2 * np.pi * (date.seconds_of_day / 86400 - 0.5) + longitude
        cosine = a + b * np.cos(hour_angle)
    return solar_constant / distance**2 * np.maximum(cosine, 0)
