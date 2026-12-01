import unittest

import numpy as np
from numpy.polynomial import Legendre

from learning_gcm.dynamics import SpectralGrid
from learning_gcm.primitive import PrimitiveCore


class MathematicsTests(unittest.TestCase):
    def test_cayley_solve_and_actual_core_residual(self):
        generator = np.array([[0, -1], [1, 0]])
        factor = 0.5
        lhs = np.eye(2) - factor*generator
        rhs = (np.eye(2) + factor*generator) @ [1, 0]
        answer = np.linalg.solve(lhs, rhs)
        np.testing.assert_allclose(answer, [0.6, 0.8])
        self.assertAlmostEqual(np.linalg.norm(answer), 1)
        core = PrimitiveCore()
        previous = core.initial_state()
        core.step(previous, None, 900)
        inverse = core._solve_cache[900]
        lhs = np.eye(core.state_shape[0]) - 450*core._implicit
        eye = np.broadcast_to(np.eye(core.state_shape[0]), lhs.shape)
        np.testing.assert_allclose(lhs @ inverse, eye, atol=5e-10)

    def test_vector_harmonic_potentials(self):
        core = PrimitiveCore(levels=1)
        radius = core.grid.radius
        lat = core.grid.latitude[:, None]
        lon = core.grid.longitude
        # Velocity potential A cos(lat) cos(lon) plus streamfunction B sin(lat).
        a, b = radius*4, radius*1.5
        chi = a*np.cos(lat)*np.cos(lon)
        psi = b*np.sin(lat) * np.ones_like(lon)
        u = -a/radius*np.sin(lon) - b/radius*np.cos(lat)
        v = -a/radius*np.sin(lat)*np.cos(lon)
        state = core.from_fields(u, v, 270, 0, 1e5)
        np.testing.assert_allclose(core._synthesize(state[core.d])[0], -2*chi/radius**2, atol=1e-18)
        np.testing.assert_allclose(core._synthesize(state[core.z])[0], -2*psi/radius**2, atol=1e-18)
        east, north = core._wind(state)
        np.testing.assert_allclose(east[0], u, atol=1e-12)
        np.testing.assert_allclose(north[0], v, atol=1e-12)

    def test_gaussian_quadrature_and_root_weights(self):
        grid = SpectralGrid(5)
        polynomial = Legendre.basis(grid.nlat)
        np.testing.assert_allclose(polynomial(grid.mu), 0, atol=2e-14)
        weights = 2 / ((1-grid.mu**2)*polynomial.deriv()(grid.mu)**2)
        np.testing.assert_allclose(weights, grid.weights, atol=2e-14)
        for power in range(2*grid.nlat):
            exact = (1 + (-1)**power) / (power+1)
            self.assertAlmostEqual(np.dot(grid.weights, grid.mu**power), exact, places=13)

    def test_legendre_orthonormality_and_derivatives(self):
        grid = SpectralGrid(7)
        for m in range(8):
            functions = grid._basis[m, :, m:]
            np.testing.assert_allclose(functions.T @ (grid.weights[:, None]*functions),
                                       np.eye(8-m), atol=2e-14)
        expected = np.sqrt(5/2)*3*grid.mu
        np.testing.assert_allclose(grid._basis_dmu[0, :, 2], expected, atol=1e-14)
        self.assertAlmostEqual(grid.area_mean(np.ones((grid.nlat, grid.nlon))), 1)


if __name__ == "__main__":
    unittest.main()
