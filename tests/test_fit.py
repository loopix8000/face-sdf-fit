"""외부 파일 없이 검증하는 회귀 검사."""

import unittest

import numpy as np

from face_sdf_fit import Analysis, CHECK, TRAIN, fit, project
from face_sdf_fit.core import midpoint
from face_sdf_fit.demo import fixture
from face_sdf_fit.geometry import landmarks, register


class FitTests(unittest.TestCase):
    def test_holdout_and_recovery(self):
        ref, renderer, base, triangles = fixture(96)
        saved = base.copy()
        calls = []

        def record(angle):
            calls.append(abs(angle))
            return ref(angle)

        best, report = fit(record, renderer, base, triangles, steps=3)
        first_check = next(i for i, x in enumerate(calls) if x in CHECK)
        self.assertFalse(set(TRAIN) & set(CHECK))
        self.assertFalse(set(calls[first_check:]) & set(TRAIN[1:]))
        self.assertEqual(len(report["after"]["angles"]), 28)
        for a, b in zip(report["before"]["validation_pp"], report["after"]["validation_pp"]):
            self.assertLess(b, a/2)
        np.testing.assert_array_equal(base, saved)
        np.testing.assert_array_equal(best[..., 2], saved[..., 2])

    def test_registration(self):
        ref, _, _, _ = fixture()
        mask = ref(0)[..., 3] > 0
        points, _ = landmarks(mask)
        shifted, _ = landmarks(np.roll(mask, 3, axis=1))
        x, y = register(points, shifted, mask.shape)
        v, u = np.indices(mask.shape)
        np.testing.assert_allclose(x, u+3, atol=.001)
        np.testing.assert_allclose(y, v, atol=.001)

    def test_identical(self):
        ref, _, _, _ = fixture(96)
        scores, delta = Analysis(ref, ref).measure()
        self.assertLess(max(scores["train_pp"]), .001)
        np.testing.assert_allclose(delta, 0, atol=1e-5)

    def test_projection(self):
        _, _, base, tri = fixture(32)
        change = np.ones_like(base)
        result = project(base, change, tri)
        np.testing.assert_allclose(result[..., :2], base[..., :2]+1)
        np.testing.assert_array_equal(result[..., 2], base[..., 2])
        np.testing.assert_array_equal(result[..., 3], 1)
        with self.assertRaises(ValueError):
            project(base, change, tri*0)

    def test_interpolation(self):
        cube = np.array([0., 1., 5., 6., 6., 6.])[:, None, None]
        angle, strength = midpoint(cube)
        self.assertAlmostEqual(angle.item(), 6.)
        self.assertAlmostEqual(strength.item(), 6.)

    def test_bad_mask(self):
        with self.assertRaises(ValueError):
            landmarks(np.ones((96, 96), dtype=bool))


if __name__ == "__main__":
    unittest.main()
