import unittest
from portion_estimation.portion_estimator import estimate_mass_g, nutrition_for_mass

class PortionEstimatorTests(unittest.TestCase):
    def test_mass(self):
        self.assertAlmostEqual(estimate_mass_g(300, 0.75), 225)

    def test_nutrition(self):
        self.assertEqual(nutrition_for_mass((130, 2.7, 28, 0.3), 200), (260.0, 5.4, 56.0, 0.6))

if __name__ == "__main__":
    unittest.main()
