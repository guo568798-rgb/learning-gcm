import unittest
import numpy as np
from learning_gcm.dynamics import SpectralGrid
from learning_gcm.solar import ModelClock, insolation, orbital_geometry


class SolarTests(unittest.TestCase):
    def test_calendars_and_epoch_shift(self):
        for year, day in [(1900, "03-01"), (2000, "02-29"), (2100, "03-01")]:
            clock = ModelClock(f"{year}-02-28T18:00:00")
            self.assertEqual(clock.date(21600).isoformat(), f"{year}-{day}T00:00:00")
        clock = ModelClock("2001-02-30T12:00:00", "360_day")
        self.assertEqual(clock.date(43200).isoformat(), "2001-03-01T00:00:00")
        self.assertEqual(ModelClock("2000-12-30", "360_day").date(86400).day_of_year, 1)

    def test_orbit_poles_and_global_energy(self):
        grid = SpectralGrid(21)
        summer = ModelClock("2000-06-21T12:00:00").date(0)
        dec, distance = orbital_geometry(summer)
        self.assertAlmostEqual(np.rad2deg(dec), 23.44, delta=0.2)
        poles = insolation(np.deg2rad([-89, 89]), [0], summer, daily_mean=True)
        self.assertEqual(poles[0, 0], 0)
        self.assertGreater(poles[1, 0], 400)
        solar = insolation(grid.latitude, grid.longitude, summer, daily_mean=True)
        self.assertAlmostEqual(grid.area_mean(solar), 1361 / (4 * distance**2), delta=0.05)
        day_night = insolation([0], [0, np.pi], summer)
        self.assertGreater(day_night[0, 0], 1000)
        self.assertEqual(day_night[0, 1], 0)
