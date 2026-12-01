import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from learning_gcm.__main__ import initialize, main, read_restart
from learning_gcm.dynamics import SpectralGrid


class DynamicsTests(unittest.TestCase):
    def setUp(self):
        self.grid = SpectralGrid()

    def test_grid_weights_and_spectral_roundtrip(self):
        grid = self.grid
        self.assertEqual((grid.nlat, grid.nlon), (32, 64))
        self.assertAlmostEqual(grid.weights.sum(), 2.0)
        rng = np.random.default_rng(1201)
        shape = grid.shape
        spectral = np.triu(rng.normal(size=shape) + 1j * rng.normal(size=shape))
        spectral[0] = spectral[0].real
        np.testing.assert_allclose(grid.analyze(grid.synthesize(spectral)), spectral, atol=2e-12)

    def test_solid_body_rotation_gives_an_east_wind_and_no_tendency(self):
        grid = self.grid
        omega = 1e-5  # Relative angular velocity; zeta = 2 omega sin(phi).
        zeta = 2 * omega * np.broadcast_to(grid.mu[:, None], (grid.nlat, grid.nlon))
        coefficients = grid.analyze(zeta)
        east, north = grid.winds(coefficients)
        expected = omega * grid.radius * np.cos(grid.latitude[:, None]) * np.ones(grid.nlon)
        np.testing.assert_allclose(east, expected, atol=2e-11)
        np.testing.assert_allclose(north, 0.0, atol=1e-12)
        np.testing.assert_allclose(grid.tendency(coefficients), 0.0, atol=1e-20)

    def test_one_day_rossby_wave_against_independent_fourier_phase(self):
        grid = self.grid
        first = initialize(grid, "rossby")
        final = first.copy()
        for _ in range(96):
            final = grid.step(final, 900)
        westward_speed = -2 * grid.rotation / (4 * 5)
        measured_shift_deg = -np.rad2deg(np.angle(final[3, 4] / first[3, 4])) / 3
        self.assertAlmostEqual(measured_shift_deg, np.rad2deg(westward_speed * 86400), places=6)
        reference = grid.synthesize(first * np.exp(-1j * 3 * westward_speed * 86400))
        actual = grid.synthesize(final)
        error = np.sqrt(grid.area_mean((actual - reference)**2) / grid.area_mean(reference**2))
        self.assertLess(error, 1e-8)

    def test_nonlinear_transfer_and_inviscid_invariants(self):
        grid = self.grid
        initial = initialize(grid, "interacting")
        rate = grid.tendency(initial)
        self.assertEqual(initial[5, 7], 0)
        self.assertGreater(abs(rate[5, 7]), 1e-14)
        zeta = grid.synthesize(initial)
        dzeta = grid.synthesize(rate)
        psi = grid.synthesize(grid.streamfunction(initial))
        q = zeta + 2 * grid.rotation * grid.mu[:, None]
        # Continuous identities: dE/dt = -<psi dzeta/dt>, dZ/dt = <q dzeta/dt>.
        for field in (psi, q):
            self.assertLess(abs(grid.area_mean(field * dzeta)), 1e-12 * grid.area_mean(abs(field * dzeta)))


class RunnerTests(unittest.TestCase):
    def run_case(self, *args):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(list(map(str, args))), 0)

    def test_restart_matches_continuous_run_and_exports_grid(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            half, split, full = (base / name for name in ("half", "split", "full"))
            self.run_case("--case", "interacting", "--steps", 5, "--out", half)
            self.run_case("--restart", half / "restart.npz", "--steps", 7, "--out", split)
            self.run_case("--case", "interacting", "--steps", 12, "--out", full)
            _, _, final_time, divided = read_restart(split / "restart.npz")
            _, _, _, continuous = read_restart(full / "restart.npz")
            self.assertEqual(final_time, 12 * 900)
            np.testing.assert_array_equal(divided, continuous)
            data = json.loads((split / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(data["time_seconds"], final_time)
            with np.load(full / "fields.npz", allow_pickle=False) as fields:
                self.assertEqual(fields["final_vorticity_s_inv"].shape, (32, 64))
            self.assertEqual(len((full / "diagnostics.csv").read_text().splitlines()), 14)

    def test_existing_run_is_preserved(self):
        with TemporaryDirectory() as directory:
            destination = Path(directory) / "used"
            self.run_case("--out", destination, "--steps", 1)
            before = (destination / "restart.npz").read_bytes()
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                main(["--out", str(destination), "--steps", "2"])
            self.assertEqual((destination / "restart.npz").read_bytes(), before)

    def test_truncated_restart_leaves_no_output(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "damaged.npz"
            path.write_bytes(b"PK\x03\x04" + b"\x00" * 15)
            destination = path.parent / "new"
            message = io.StringIO()
            with self.assertRaises(SystemExit) as failure, contextlib.redirect_stderr(message):
                main(["--restart", str(path), "--out", str(destination)])
            self.assertEqual(failure.exception.code, 1)
            self.assertIn("Run failed", message.getvalue())
            self.assertFalse(destination.exists())


if __name__ == "__main__":
    unittest.main()
