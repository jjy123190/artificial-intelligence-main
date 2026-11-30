"""Population moments in the scientific probe, independent of its archived priors and dataset."""
import unittest

import numpy as np

from experiments.lab04.measure_feature_shift import pooled_moments


class FeatureShiftTests(unittest.TestCase):
    def test_unequal_class_sizes_match_individual_observations(self):
        groups = [np.array([[1., 2.], [4., 8.]]), np.array([[9., 0.]])]
        mu, var = pooled_moments(np.stack([g.mean(0) for g in groups]),
                                 np.stack([g.var(0) for g in groups]), [len(g) for g in groups])
        x = np.concatenate(groups)
        np.testing.assert_allclose(mu, x.mean(0))
        np.testing.assert_allclose(var, x.var(0))

    def test_within_class_zero_variance_does_not_hide_between_class_shift(self):
        mu, var = pooled_moments(np.array([[-2., 1.], [2., 1.]]), np.zeros((2, 2)), [600, 600])
        np.testing.assert_allclose(mu, [0., 1.]); np.testing.assert_allclose(var, [4., 0.])


if __name__ == '__main__':
    unittest.main()
