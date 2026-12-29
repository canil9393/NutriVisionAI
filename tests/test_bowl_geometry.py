import unittest
from portion_estimation.bowl_geometry import estimate_volume_ml

class BowlGeometryTests(unittest.TestCase):
    def test_cylinder_volume_approximately(self):
        profile = {"max_height_cm": 5, "radius_profile_cm": [
            {"height_cm": 0, "radius_cm": 2}, {"height_cm": 5, "radius_cm": 2}]}
        got = estimate_volume_ml(profile, 5, step_cm=0.05)
        expected = 3.141592653589793 * 2 * 2 * 5
        self.assertAlmostEqual(got, expected, delta=0.5)

    def test_reject_height_over_profile(self):
        profile = {"max_height_cm": 2, "radius_profile_cm": [
            {"height_cm": 0, "radius_cm": 1}, {"height_cm": 2, "radius_cm": 2}]}
        with self.assertRaises(ValueError):
            estimate_volume_ml(profile, 3)

if __name__ == "__main__":
    unittest.main()
